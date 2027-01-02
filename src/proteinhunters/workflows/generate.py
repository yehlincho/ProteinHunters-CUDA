"""Native structure generation and MPNN cycling; scientific acceptance is explicit."""

import argparse
import contextlib
import copy
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from proteinhunters.antibody import SCHEMES as ANTIBODY_SCHEMES
from proteinhunters.antibody import detect_cdr_positions
from proteinhunters.constraints import Contact, Motif, Pocket, Requirements
from proteinhunters.framework_msa import framework_alignment, refresh_query
from proteinhunters.framework_template import (
    FRAMEWORK_TEMPLATE_MODELS,
    framework_template,
)
from proteinhunters.gradients import GRADIENT_MODELS
from proteinhunters.hallucination import (
    ResidentHallucinationPool,
    default_recipe,
    hallucinate,
    validate_ligand_masking,
)
from proteinhunters.hallucination_recipes import (
    GENERATION_DEFAULTS,
    HALLUCINATION_RECIPES,
    configure_recipe,
)
from proteinhunters.initialization import (
    DESIGN_INITIALIZATION_MODES,
    antibody_mask,
    cdr_positions,
    design_distribution,
    gumbel_soft,
    percent_x,
)
from proteinhunters.job_spec import binder_only_job, binder_strands
from proteinhunters.job_spec import build as build_job
from proteinhunters.layout import (
    apply_defaults,
    unresolved_message,
)
from proteinhunters.layout import (
    root as checkout_root,
)
from proteinhunters.metrics import (
    binder_apo_holo_rmsd,
    binder_rg,
    choose_compact_candidate,
    post_mpnn_passes,
)
from proteinhunters.model_catalog import COMPANIONS, SOFT_MODELS
from proteinhunters.mpnn import MpnnSession
from proteinhunters.mpnn_native import (
    MpnnNativeSession,
    native_startup_blob,
    resolve_native_weights,
)
from proteinhunters.msa import env_truthy
from proteinhunters.native import NativeSession
from proteinhunters.nucleic_redesign import redesign_nucleic, reverse_complement
from proteinhunters.objectives import TargetPlan, score_contexts
from proteinhunters.redesign import CHECKPOINTS, interface_residues, redesign
from proteinhunters.workers import started_workers
from proteinhunters.workflows.predict import publish_fold

DEFAULT_CF_MPNN = str(
    (
        Path(
            os.environ.get(
                "PROTEINHUNTERS_NATIVE_ROOT",
                (checkout_root() or Path.cwd()) / "native/colabfold-cuda",
            )
        )
        / "cf-mpnn"
    ).absolute()
)

MAIN_COLUMNS = (
    "id",
    "run_id",
    "cycle",
    "seed",
    "mpnn_sample_idx",
    "binder_seq",
    "binder_length",
    "target_seq",
    "target_type",
    "ligand_smiles",
    "ligand_ccd",
    "nucleic_seq",
    "nucleic_type",
    "structure_path",
    "yaml_path",
    "relaxed_structure_path",
    "iptm",
    "ipsae",
    "ipsae_min",
    "ipsae_max",
    "ipsae_mean",
    "binder_plddt",
    "complex_plddt",
    "apo_plddt",
    "ptm",
    "mpnn_temperature",
    "mpnn_aa_bias",
    "mpnn_model_type",
    "alanine_count",
    "alanine_percentage",
    "selection_metric",
    "ranking_score",
    "ipae",
    "apo_rmsd",
)


def clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    return str(value) if isinstance(value, Path) else value


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(data), indent=2, allow_nan=False) + "\n")


def write_csv(path, records, columns=None):
    "Write `records` as CSV."
    fieldnames = (
        list(columns)
        if columns is not None
        else sorted({k for r in records for k in r})
    )
    path = Path(path)
    with path.open("w") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, restval="", extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(clean(records))


def self_msa(sequence):
    """A one-row alignment of a sequence against itself."""
    return ">query\n" + sequence + "\n"


def binder_self_msa_rows(protein):
    """Rows in the binder's unpaired MSA, or 0 if it has none."""
    return (protein.get("unpairedMsa") or "").count(">")


def binder_entity(job):
    """The binder's entity and its kind. The binder is chain A, protein or nucleic."""
    entry = job["sequences"][0]
    kind = next(iter(entry))
    return entry[kind], kind


def export_designs(
    output, template, accepted, target_hash, model, *, design_spec=None, antibody=None
):
    """One directory per accepted design, in the shape workflows.predict reads.

    predict.check_design wants prediction_input.json, generated.fasta and a
    configuration.json carrying the originating model and the target hash, all in
    one directory. Nothing else writes that layout.
    """
    exported = []
    for index, row in enumerate(accepted):
        sequence = row["binder_seq"]
        design = Path(output) / "exports" / f"design-{index:03d}"
        design.mkdir(parents=True, exist_ok=True)
        write(design / "prediction_input.json", clean(binder_job(template, sequence)))
        (design / "generated.fasta").write_text(">binder\n" + sequence + "\n")
        scoring_model = row.get("scoring_model")
        row_involved = row.get("involved_models")
        if isinstance(row_involved, str):
            row_involved = [row_involved]
        involved = list(
            dict.fromkeys(m for m in (model, *(row_involved or ()), scoring_model) if m)
        )
        write(
            design / "configuration.json",
            {
                "model": model,
                **({"scoring_model": scoring_model} if scoring_model else {}),
                "involved_models": involved,
                "target_components_unchanged_sha256": target_hash,
                "run_id": row.get("run_id"),
                "cycle": row.get("cycle"),
                "binder_seq": sequence,
                "binder_length": row.get("binder_length"),
                "cyclic": bool(
                    template["sequences"][0].get("protein", {}).get("cyclic")
                    or template.get("bondedAtomPairs")
                ),
                "selected_by_public_threshold": True,
                **({"design_spec": design_spec} if design_spec else {}),
                **(
                    {"binder_type": "antibody", "antibody": antibody}
                    if antibody
                    else {}
                ),
            },
        )
        exported.append(str(design))
        if row.get("context_scores"):
            write(design / "context_results.json", row["context_scores"])
    return exported


def parse_binder_length(value):
    """Parse --binder-length as a single integer N or inclusive range MIN-MAX."""
    if value is None:
        return None, None
    if isinstance(value, int):
        if value < 1:
            raise ValueError("--binder-length must be a positive integer")
        return value, value
    text = str(value).strip()
    if not text:
        raise ValueError("--binder-length must be a positive integer or MIN-MAX range")
    if "-" in text:
        parts = text.split("-")
        if len(parts) != 2 or not all(p.strip().isdigit() for p in parts):
            raise ValueError(
                f"Invalid --binder-length range {value!r}: expected MIN-MAX (e.g. 8-18)"
            )
        low, high = int(parts[0].strip()), int(parts[1].strip())
        if low < 1 or high < low:
            raise ValueError(
                f"Invalid --binder-length range {value!r}: require 1 <= MIN <= MAX"
            )
        return low, high
    if not text.isdigit():
        raise ValueError(
            f"Invalid --binder-length {value!r}: expected positive integer or MIN-MAX"
        )
    length = int(text)
    if length < 1:
        raise ValueError("--binder-length must be a positive integer")
    return length, length


def resize_binder(template, *, length=None, sequence=None):
    """Set the binder's length or sequence on a job read from --input.

    The binder is the first entity (binder_strands). A duplex binder is refused: its
    partner strand would have to be re-paired, which belongs with the nucleic path.
    """
    strands = binder_strands(template)
    if len(strands) > 1:
        raise ValueError(
            "--binder-length and --binder-seq do not support a duplex binder"
        )
    binder = strands[0]
    current = binder.get("sequence", "")
    if sequence:
        binder["sequence"] = sequence
        return
    if length < 1:
        raise ValueError("--binder-length must be positive")
    if not current:
        raise ValueError("The binder entity has no sequence to resize")

    old_len = len(current)
    binder["sequence"] = (current * (length // len(current) + 1))[:length]
    if template.get("bondedAtomPairs"):
        for pair in template["bondedAtomPairs"]:
            if (
                len(pair) == 2
                and pair[0] == ["A", 1, "N"]
                and pair[1] == ["A", old_len, "C"]
            ):
                pair[1] = ["A", length, "C"]


def binder_job(template, sequence):
    job = copy.deepcopy(template)
    binder, *partner = binder_strands(job)
    previous = binder["sequence"]
    binder["sequence"] = sequence

    for strand in partner:
        strand["sequence"] = reverse_complement(sequence)

    if binder_self_msa_rows(binder) > 1:
        binder["unpairedMsa"] = refresh_query(binder["unpairedMsa"], previous, sequence)
    elif binder_self_msa_rows(binder):
        binder["unpairedMsa"] = self_msa(sequence)
    return job


def score_fold(
    worker,
    template,
    sequence,
    output,
    *,
    recycles,
    seed=1,
    soft_input=None,
    partial_diffusion=None,
    retention="standard",
    cache=None,
):
    """Fold one binder sequence; with `cache`, fold each distinct request once.

    Prediction is deterministic in (sequence, template, seed, budget). Soft inputs
    and partial diffusion carry per-call state and are never cached.
    """
    job = binder_job(template, sequence)
    key = None
    if cache is not None and soft_input is None and partial_diffusion is None:
        input_hash = hashlib.sha256(
            json.dumps(clean(job), sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        key = (getattr(worker, "model", None), input_hash, seed, recycles)
        hit = cache.get(key)
        if hit is not None:
            return {**hit, "seconds": 0.0, "reused_fold": hit["cif"]}
    output.mkdir(parents=True)
    raw = (json.dumps(clean(job), indent=2, allow_nan=False) + "\n").encode()
    if retention == "debug":
        (output / "prediction_input.json").write_bytes(raw)
    predict_kwargs = {}
    if partial_diffusion is not None:
        predict_kwargs["partial_diffusion"] = partial_diffusion
    result = worker.predict(
        raw,
        output / "native",
        seed=seed,
        recycles=recycles,
        steps=200,
        samples=1,
        soft_input=soft_input,
        **predict_kwargs,
    )
    structure, metrics = publish_fold(result, output, "holo", retention=retention)
    candidate = {
        "seq": sequence,
        "cif": str(structure),
        "seconds": result["provenance"]["client_seconds"],
        **metrics,
    }
    if key is not None:
        cache[key] = dict(candidate)
    return candidate


def with_binder_template(job, cif_path, binder_chain="A"):
    "The job, with `cif_path`'s binder chain attached as a template for that chain."
    try:
        import gemmi

        structure = gemmi.read_structure(str(cif_path))
        structure.setup_entities()
        model = structure[0]
        for name in [c.name for c in model]:
            if name != binder_chain:
                model.remove_chain(name)
        if not len(model) or not len(model[0]):
            return job
        residues = len(model[binder_chain])
        document = structure.make_mmcif_document()
        text = document.as_string()
    except Exception:
        return job
    out = copy.deepcopy(job)
    for entity in out["sequences"]:
        kind = next(iter(entity))
        if entity[kind].get("id") != binder_chain or kind != "protein":
            continue
        span = min(residues, len(entity[kind]["sequence"]))
        entity[kind]["templates"] = [
            {
                "mmcif": text,
                "queryIndices": list(range(span)),
                "templateIndices": list(range(span)),
            }
        ]
        return out
    return job


def fold_candidates(
    worker,
    template,
    sequences,
    directory,
    *,
    recycles,
    retention,
    cache,
    workers,
    scorer=None,
):
    """Fold one cycle's MPNN samples, one candidate record per sample.

    Distinct sequences are folded once each and submitted concurrently, so client
    start-up and featurisation overlap the server's GPU work. The server serialises
    the folds, so results do not depend on `workers`.
    """
    first = {}
    for sample, sequence in enumerate(sequences):
        first.setdefault(sequence, sample)

    def fold(item):
        sequence, sample = item
        return sequence, (scorer or score_fold)(
            worker,
            template,
            sequence,
            directory / f"candidate-{sample:03d}",
            recycles=recycles,
            retention=retention,
            cache=cache,
        )

    if workers > 1 and len(first) > 1:
        with ThreadPoolExecutor(min(workers, len(first))) as pool:
            folds = dict(pool.map(fold, first.items()))
    else:
        folds = dict(fold(item) for item in first.items())
    return [
        dict(folds[s])
        if first[s] == i
        else {**folds[s], "seconds": 0.0, "reused_fold": folds[s]["cif"]}
        for i, s in enumerate(sequences)
    ]


def mpnn_model_type(targets, binder_type, requested="auto"):
    "Process and validate the requested data."
    if binder_type in ("dna", "rna"):
        return "na_mpnn"
    if requested != "auto":
        return requested
    if any(kind in entity for entity in targets for kind in ("ligand", "dna", "rna")):
        return "ligand_mpnn"
    return "abmpnn" if binder_type == "antibody" else "soluble_mpnn"


def validate_input(job, allow_bonded=False):
    """Check the job's shape and return the binder length.

    `allow_bonded` admits a job carrying `bondedAtomPairs`, such as a cyclic
    binder. It is off by default because a bond that the chosen model does not
    read would be dropped silently; the caller turns it on only for a model and
    workflow measured to condition on the bond.

    The binder is chain A, protein or nucleic, and a DNA binder takes chain B as well
    for its second strand; a nucleic binder carries no MSA, profile or template
    conditioning, so only the protein branch checks for those.
    """
    binder, *rest = job["sequences"]
    kind = next(iter(binder), None)
    if (
        kind not in ("protein", "dna", "rna")
        or binder[kind].get("id") != "A"
        or not rest
    ):
        raise ValueError(
            "Expected a protein, DNA or RNA binder A followed by target components"
        )
    if kind in ("dna", "rna"):
        if job.get("bondedAtomPairs"):
            raise ValueError("Native cyclic/bonded generation qualification is pending")
        strands = binder_strands(job)
        if kind == "dna" and len(strands) != 2:
            raise ValueError(
                "A DNA binder is a duplex: chain A and a chain B dna partner strand"
            )
        if len(job["sequences"]) <= len(strands):
            raise ValueError(
                "A design needs at least one target component after the binder"
            )
        if len(strands) == 2 and len(strands[1]["sequence"]) != len(
            binder["dna"]["sequence"]
        ):
            raise ValueError("The duplex strands differ in length")
        return len(binder[kind]["sequence"])
    protein = binder["protein"]
    if any(protein.get(k) for k in ("pairedMsa", "templates", "modifications")):
        raise ValueError(
            "Binder conditioning updates during sequence design are not yet implemented"
        )

    rows = binder_self_msa_rows(protein)
    if rows > 1:
        raise ValueError(
            f"Binder MSA updates during sequence design are not yet implemented; "
            f"the binder carries {rows} alignment rows, and only a one-row self-MSA "
            "can be refreshed"
        )
    if job.get("bondedAtomPairs") and not allow_bonded:
        raise ValueError(
            "A bonded (cyclic) job runs only under --workflow hallucination with a "
            "model measured to condition on the bond (BONDED_FEATURE in "
            "gradients.py); every other combination would fold it as a linear chain"
        )
    # A modified residue on a TARGET reaches the fold binary, which rejects the job
    # with its own exit status part way through a design. Name it here instead.
    for entry in rest:
        if "protein" in entry and entry["protein"].get("modifications"):
            raise ValueError("Modified-residue design integration pending")
    return len(protein["sequence"])


def with_target_template(job, cif_path, chain=None):
    """The job, with `cif_path` attached as a template for the TARGET chain(s).

    The featuriser has always read these (`cpp/featurise/job.h`, `EntityTemplate`); only
    the flag was missing, so a target template had to be hand-written into the input JSON.

    Unlike `with_binder_template`, this does NOT degrade silently. That one runs
    automatically every cycle, where a missing structure should fall back to the plain
    search; this one is requested explicitly, so a template that cannot be read is an
    error rather than a quietly ignored argument.
    """
    import gemmi

    structure = gemmi.read_structure(str(cif_path))
    structure.setup_entities()
    model = structure[0]
    available = [c.name for c in model]
    if not available:
        raise ValueError(f"{cif_path} holds no chains")

    binder = binder_strands(job)
    binder_ids = {entry.get("id") for entry in binder}
    targets = [
        entity
        for entity in job["sequences"]
        if next(iter(entity)) == "protein"
        and entity["protein"].get("id") not in binder_ids
    ]
    if chain is not None:
        targets = [e for e in targets if e["protein"].get("id") == chain]
        if not targets:
            raise ValueError(f"No target protein chain {chain!r} in the job")
    if not targets:
        raise ValueError("The job has no target protein chain to template")

    out = copy.deepcopy(job)
    out_targets = [
        entity
        for entity in out["sequences"]
        if next(iter(entity)) == "protein"
        and entity["protein"].get("id") not in binder_ids
        and (chain is None or entity["protein"].get("id") == chain)
    ]
    for entity in out_targets:
        protein = entity["protein"]
        if protein["id"] not in available and len(available) != 1:
            raise ValueError(
                f"Target chain {protein['id']!r} is absent from the multichain template"
            )
        name = protein["id"] if protein["id"] in available else available[0]
        # Entity templates read the first source chain. Isolate the selected
        # target so a complex file cannot accidentally supply its binder instead.
        selected = gemmi.Structure()
        selected.name = "target_template"
        selected_model = gemmi.Model("1")
        selected_chain = gemmi.Chain(name)
        for residue in model[name]:
            if not gemmi.find_tabulated_residue(residue.name).is_amino_acid():
                continue
            copied = residue.clone()
            copied.seqid = gemmi.SeqId(len(selected_chain) + 1, " ")
            copied.label_seq = len(selected_chain) + 1
            selected_chain.add_residue(copied)
        selected_model.add_chain(selected_chain)
        selected.add_model(selected_model)
        selected.setup_entities()
        for ent in selected.entities:
            if ent.entity_type == gemmi.EntityType.Polymer and not ent.full_sequence:
                ent.full_sequence = [r.name for r in selected_chain]
        residues = len(selected_chain)
        if not residues:
            raise ValueError(f"{cif_path} chain {name} holds no residues")
        span = min(residues, len(protein["sequence"]))
        protein["templates"] = [
            {
                "mmcif": selected.make_mmcif_document().as_string(),
                "queryIndices": list(range(span)),
                "templateIndices": list(range(span)),
            }
        ]
    return out


def redesign_seed(mpnn_seed, binder_type, design_seed, index):
    "The MPNN seed for one design, which on the antibody route must carry the variation."
    if binder_type != "antibody":
        return mpnn_seed
    return mpnn_seed + index + 1000 * design_seed


def cycle_model(args, cycle):
    "Which model folds and scores this cycle."
    rotation = getattr(args, "cycle_models", None)
    if not rotation:
        return args.model
    return rotation[cycle % len(rotation)]


def one_design(args, template, index, folders, mpnn, native_mpnn=None):
    prediction_seed_base = getattr(args, "generation_prediction_seed", None)
    prediction_seed = (
        1 if prediction_seed_base is None else prediction_seed_base + index * 1000
    )
    run = args.output / "campaign/0_design" / f"run_{index}"
    run.mkdir(parents=True)
    retention = getattr(args, "retention", "standard")
    holo_folds, apo_folds = {}, {}
    binder, binder_kind = binder_entity(template)
    length = len(binder["sequence"])
    spec = getattr(args, "design_spec", None)
    requirements = (
        Requirements.from_snapshot(spec["requirements"]) if spec else Requirements()
    )
    plan = TargetPlan.from_snapshot(spec["targets"], template) if spec else TargetPlan()
    scorer = (
        partial(score_contexts, score_fold, plan=plan, requirements=requirements)
        if spec
        else score_fold
    )
    scorer = partial(scorer, seed=prediction_seed)
    ranking = "objective_score" if spec else "iptm"

    given = getattr(args, "binder_seq", None)
    sequence = percent_x(
        minimum=length,
        maximum=length,
        percent=args.percent_x,
        seed=args.seed,
        design_index=index,
        alphabet=binder_kind,
        sequence=binder["sequence"] if given else None,
    )
    fixed = {}
    if getattr(args, "binder_type", "protein") == "antibody":
        sequence, fixed = antibody_mask(
            binder["sequence"], args.cdr_positions, percent=args.cdr_percent_x
        )
    for position, identity in requirements.fixed.items():
        if position in fixed and fixed[position] != identity:
            raise ValueError(
                "Motif identity conflicts with the fixed antibody framework"
            )
        fixed[position] = identity
    if fixed:
        letters = list(sequence)
        for position, identity in fixed.items():
            letters[position] = identity
        sequence = "".join(letters)
    soft_input = None
    hallucination_record = None
    preset = getattr(args, "hallucination_recipe_settings", None)
    matched_assessment = bool(preset and preset.get("assessment") == "post_mpnn")
    if getattr(args, "workflow", "percent_x") == "hallucination":
        preparation_sequence = (
            "".join(fixed.get(position, "A") for position in range(length))
            if matched_assessment
            or getattr(args, "binder_type", "protein") in ("dna", "rna")
            else sequence
        )
        design_job = binder_job(template, preparation_sequence)
        cdr_design_positions = (
            sorted(i for i in range(length) if i not in fixed)
            if getattr(args, "binder_type", "protein") == "antibody"
            and getattr(args, "cdr_positions", None)
            else None
        )
        sequence, hallucination_record = hallucinate(
            json.dumps(design_job).encode(),
            run / "hallucination",
            featurizer=args.featurizer,
            gradient_binary=args.gradient_binary,
            weights_root=args.weights_root,
            model=args.model,
            seed=args.seed + index * 1000,
            **(
                {"design_positions": cdr_design_positions}
                if cdr_design_positions is not None
                else {}
            ),
            **(
                {"preparation_seed": args.hallucination_preparation_seed}
                if getattr(args, "hallucination_preparation_seed", None) is not None
                else {}
            ),
            steps=args.hallucination_steps,
            learning_rate=args.hallucination_lr,
            **(
                {"soft_start_lr": args.hallucination_soft_start_lr}
                if getattr(args, "hallucination_soft_start_lr", None) is not None
                else {}
            ),
            initialization=args.hallucination_initialization,
            scale=args.gumbel_scale,
            optimizer=args.hallucination_optimizer,
            retention=retention,
            refresh_features_every=getattr(
                args, "hallucination_refresh_features_every", None
            ),
            loss_weights={
                **(preset["contact_options"] if preset else {}),
                **{
                    k: v
                    for k, v in (
                        ("topk_intra", getattr(args, "hallucination_contacts", None)),
                        ("w_intra", getattr(args, "hallucination_w_intra", None)),
                        ("w_inter", getattr(args, "hallucination_w_inter", None)),
                        ("w_helix", getattr(args, "hallucination_w_helix", None)),
                    )
                    if v is not None
                },
            },
            w_apo=getattr(args, "hallucination_w_apo", None) or 0.0,
            ligand_masked_steps=getattr(args, "hallucination_ligand_masked_steps", 0),
            activation_cache_mb=getattr(
                args, "hallucination_activation_cache_mb", "auto"
            ),
            **(
                {"resident_pool": args._resident_hallucination_pool}
                if getattr(args, "_resident_hallucination_pool", None) is not None
                else {}
            ),
            recipe={
                **default_recipe(
                    args.model,
                    job=design_job,
                    msa_mode=getattr(args, "hallucination_msa_mode", None),
                    profile_mode=getattr(args, "hallucination_profile_mode", None),
                ),
                **({"schedule": preset["schedule"]} if preset else {}),
                "recycles": getattr(args, "hallucination_recycles", 0),
                "detach_recycle_state": bool(
                    getattr(args, "hallucination_detach_recycle_state", False)
                ),
                **(
                    {"msa_rows": args.hallucination_msa_rows}
                    if getattr(args, "hallucination_msa_rows", None)
                    else {}
                ),
                **(
                    {
                        "tf32": args.hallucination_precision == "tf32",
                        "bf16": args.hallucination_precision == "bf16",
                    }
                    if getattr(args, "hallucination_precision", None)
                    else {}
                ),
            },
            environment=mpnn.environment,
            fixed_positions=fixed,
            **({"requirements": requirements, "target_plan": plan} if spec else {}),
        )
    if getattr(args, "workflow", "percent_x") == "gumbel":
        scale = args.gumbel_scale
        if scale is None:
            scale = 2.0 if len(template["sequences"]) > 1 else 1.0
        design_mask = [i not in fixed for i in range(length)]
        init_seed = args.seed + index * 1000 + 1
        if getattr(args, "cycling_init", None) == "gaussian":
            probabilities = design_distribution(
                design_mask,
                scale=scale,
                seed=init_seed,
                omit="C",
                mode="gaussian_softmax",
            )
            init_mode = "gaussian_softmax"
        else:
            probabilities = gumbel_soft(
                design_mask, scale=scale, seed=init_seed, omit="C"
            )
            init_mode = "gumbel_softmax"
        soft_input = {"probabilities": probabilities.tolist(), "mask": design_mask}
        write(
            run / "gumbel_initialization.json",
            {
                "mode": init_mode,
                "scale": scale,
                "seed": init_seed,
                "alphabet": "ARNDCQEGHILKMFPSTWYV",
                "profile_mode": "soft",
                "msa_mode": "legacy",
                **soft_input,
            },
        )
    if fixed:
        write(
            run / "sequence_constraints.json",
            {
                "binder_type": getattr(args, "binder_type", "protein"),
                "cdr_positions": getattr(args, "cdr_positions", None),
                "fixed_identities": fixed,
            },
        )

    if not isinstance(folders, dict):
        folders = {args.model: folders}
    folder = folders[args.model]
    partial_structure = getattr(args, "partial_diffusion_structure", None)
    partial_t = getattr(args, "partial_diffusion_t", None)
    partial_diffusion = (
        {
            "structure": str(partial_structure),
            "t": 0.5 if partial_t is None else float(partial_t),
        }
        if partial_structure is not None
        else None
    )
    initial_kwargs = (
        {"partial_diffusion": partial_diffusion}
        if partial_diffusion is not None
        else {}
    )
    initial = scorer(
        folder,
        template,
        sequence,
        run / "initial",
        recycles=args.generation_recycles,
        soft_input=soft_input,
        **initial_kwargs,
        retention=retention,
    )
    if retention == "debug":
        shutil.copyfile(initial["cif"], run / f"benchmark_r{index}_c0.cif")
    current = initial
    record = {
        "run_id": str(index),
        "model": args.model,
        "backend": "cuda",
        "prediction_seed": prediction_seed,
        "assessment": "post_mpnn" if matched_assessment else "public",
        "cycle_0_sequence": sequence,
        "cycle_0_iptm": initial["iptm"],
        "cycle_0_ipsae": initial["ipsae"],
        "cycle_0_plddt": initial["plddt"],
    }
    if hallucination_record is not None:
        record["hallucination_seconds"] = hallucination_record["seconds"]
        record["hallucination_steps"] = args.hallucination_steps
    cycles, accepted = [], []
    lineage_models = [args.model]
    best_score, best_sequence, best_cycle, best_preferred = -math.inf, None, -1, False

    strands = binder_strands(template)
    targets = template["sequences"][len(strands) :]

    binder_chains = ",".join(s["id"] for s in strands)
    has_protein_target = any("protein" in e for e in targets)
    has_ligand = any("ligand" in e for e in targets)
    model_type = mpnn_model_type(
        targets,
        getattr(args, "binder_type", "protein"),
        getattr(args, "mpnn_model", "auto"),
    )
    draws = getattr(args, "mpnn_draws", None)
    if draws is None and getattr(args, "binder_type", "protein") not in ("dna", "rna"):
        if (
            getattr(args, "workflow", "") == "hallucination"
            and getattr(args, "binder_type", "protein") == "protein"
            and targets
            and all("protein" in target for target in targets)
        ):
            draws = max(16, args.mpnn_samples)
        else:
            draws = max(8, args.mpnn_samples)

    temperature = getattr(args, "mpnn_temperature", 0.1)
    mpnn_seed = redesign_seed(
        getattr(args, "mpnn_seed", 111),
        getattr(args, "binder_type", "protein"),
        getattr(args, "seed", 0),
        index,
    )
    if preset:
        mpnn_seed += args.seed + index * 1000
    omit_aa = getattr(args, "omit_aa", "C")
    exclude_p = getattr(args, "exclude_p", True)
    alanine_bias = getattr(args, "alanine_bias", "auto")
    bias_start = getattr(args, "alanine_bias_start", -0.5)
    bias_end = getattr(args, "alanine_bias_end", -0.1)
    max_alanine = getattr(args, "max_alanine_percentage", 0.2)
    high_iptm = getattr(args, "high_iptm_threshold", 0.8)
    high_plddt = getattr(args, "high_plddt_threshold", 0.8)

    rg_threshold = getattr(args, "binder_rg_threshold", None)
    rg_threshold = 20.0 if rg_threshold is None else rg_threshold
    rg_preferred = getattr(args, "binder_rg_preferred", None)
    rg_preferred = 18.5 if rg_preferred is None else rg_preferred
    apo_rmsd_threshold = getattr(args, "apo_rmsd_threshold", 2.5)
    apo_plddt_threshold = getattr(args, "apo_plddt_threshold", 0.8)
    homo_repeat_filter = not getattr(args, "no_homo_repeat_filter", False)
    for cycle in range(args.cycles):
        started = time.perf_counter()
        directory = run / f"cycle-{cycle + 1:03d}"
        directory.mkdir()

        scoring_model = cycle_model(args, cycle)
        cycle_involved = list(dict.fromkeys([*lineage_models, scoring_model]))
        folder = folders[scoring_model]

        bias = ""
        if alanine_bias == "on" or (
            alanine_bias == "auto" and has_ligand and not has_protein_target
        ):
            fraction = cycle / (args.cycles - 1) if args.cycles > 1 else 0
            bias = f"A:{bias_start - fraction * (bias_start - bias_end)}"
        omit = ",".join(
            [p for p in (omit_aa, "P" if cycle == 0 and exclude_p else "") if p]
        )
        if model_type == "na_mpnn":
            sequences, mpnn_record = redesign_nucleic(
                current["cif"],
                directory / "mpnn",
                python=args.mpnn_python,
                entrypoint=args.nampnn_entrypoint,
                kind=args.binder_type,
                seed=mpnn_seed,
                samples=args.mpnn_samples,
                temperature=temperature,
                environment=mpnn.environment,
                retention=retention,
                chains=binder_chains,
                worker=mpnn,
                native=native_mpnn,
            )
        else:
            cycle_fixed = dict(fixed)
            if (
                getattr(args, "fix_interface", True)
                and getattr(args, "workflow", "") == "hallucination"
                and not getattr(args, "cdr_positions", None)
            ):
                cycle_fixed.update(
                    interface_residues(
                        current["cif"], cutoff=getattr(args, "interface_cutoff", 4.0)
                    )
                )
            sequences, mpnn_record = redesign(
                current["cif"],
                directory / "mpnn",
                python=args.mpnn_python,
                entrypoint=args.mpnn_entrypoint,
                model_type=model_type,
                seed=mpnn_seed,
                samples=args.mpnn_samples,
                omit=omit,
                temperature=temperature,
                bias=bias,
                worker=mpnn,
                environment=mpnn.environment,
                retention=retention,
                fixed=cycle_fixed,
                native_worker=native_mpnn,
                **({"candidate_draws": draws} if draws is not None else {}),
            )

        search_job = template
        if getattr(args, "cycle_template", False) and current and current.get("cif"):
            search_job = with_binder_template(template, current["cif"])
        folded = fold_candidates(
            folder,
            search_job,
            sequences,
            directory,
            recycles=args.generation_recycles,
            retention=retention,
            cache=holo_folds,
            workers=getattr(args, "fold_workers", 2),
            scorer=scorer,
        )
        candidates = []
        for sample, sequence in enumerate(sequences):
            candidate_dir = directory / f"candidate-{sample:03d}"
            candidate = folded[sample]

            candidate["homo_repeat"] = homo_repeat_filter and bool(
                re.search(r"(.)\1{5}", sequence)
            )

            candidate["ala"] = (
                sequence.count("A") / len(sequence) if binder_kind == "protein" else 0.0
            )

            candidate["binder_rg"] = (
                binder_rg(candidate["cif"], sequence)["rg_angstrom"]
                if binder_kind == "protein"
                else float("nan")
            )
            if candidate.get("context_scores") and binder_kind == "protein":
                candidate["binder_rg"] = max(
                    binder_rg(value["cif"], sequence)["rg_angstrom"]
                    for value in candidate["context_scores"].values()
                )

            # A nucleic binder has no CA atoms, so Rg is NaN and the gate does
            # not apply; the reference has no design-time Rg gate either.
            rg_ok = (
                math.isnan(candidate["binder_rg"])
                or candidate["binder_rg"] <= rg_threshold
            )
            candidate["public_quality_passed"] = (
                rg_ok
                and candidate["ala"] <= max_alanine
                and candidate["plddt"] > high_plddt
                and candidate["iptm"] > high_iptm
                and candidate.get("requirements_passed", True)
            )
            if matched_assessment:
                candidate["public_quality_passed"] = (
                    math.isfinite(candidate["binder_rg"])
                    and candidate["binder_rg"] < rg_threshold
                    and candidate["ala"] <= max_alanine
                    and candidate["plddt"] >= high_plddt
                    and candidate["iptm"] >= high_iptm
                    and candidate.get("requirements_passed", True)
                )
                candidate["assessment_model"] = scoring_model
            candidate["apo_checked"] = False

            apo_wanted = (
                matched_assessment
                or candidate["public_quality_passed"]
                or getattr(args, "apo_select", False)
            )
            if apo_wanted and args.apo_check and binder_kind == "protein":
                apo_job = binder_only_job(template)
                apo = score_fold(
                    folder,
                    apo_job,
                    sequence,
                    candidate_dir / "apo",
                    recycles=args.generation_recycles,
                    seed=prediction_seed,
                    retention=retention,
                    cache=apo_folds,
                )
                holo_paths = (
                    [value["cif"] for value in candidate["context_scores"].values()]
                    if candidate.get("context_scores")
                    else [candidate["cif"]]
                )
                rmsd = max(
                    binder_apo_holo_rmsd(path, apo["cif"]) for path in holo_paths
                )
                candidate.update(
                    apo_checked=True, apo_rmsd=rmsd, apo_plddt=apo["plddt"]
                )

                if matched_assessment:
                    candidate["apo_plddt"] = apo.get("binder_plddt", apo["plddt"])
                    candidate["apo_rg"] = binder_rg(apo["cif"], sequence)["rg_angstrom"]
                    candidate["public_quality_passed"] = candidate[
                        "public_quality_passed"
                    ] and post_mpnn_passes(
                        candidate["iptm"],
                        candidate["apo_plddt"],
                        rmsd,
                        candidate["binder_rg"],
                        candidate["apo_rg"],
                        min_iptm=high_iptm,
                        min_apo_plddt=apo_plddt_threshold,
                        max_rmsd=apo_rmsd_threshold,
                        max_rg=rg_threshold,
                    )
                else:
                    candidate["public_quality_passed"] = (
                        candidate["public_quality_passed"]
                        and rmsd < apo_rmsd_threshold
                        and apo["plddt"] > apo_plddt_threshold
                    )
            elif matched_assessment:
                candidate["public_quality_passed"] = False
            write(candidate_dir / "metrics.json", candidate)
            if retention == "debug":
                shutil.copyfile(
                    candidate["cif"],
                    run / f"benchmark_r{index}_c{cycle + 1}_s{sample}.cif",
                )
            if candidate["public_quality_passed"]:
                accepted.append(
                    {
                        "run_id": str(index),
                        "cycle": cycle + 1,
                        "mpnn_sample_idx": sample,
                        "binder_seq": sequence,
                        "binder_length": length,
                        "structure_path": candidate["cif"],
                        "iptm": candidate["iptm"],
                        "ipsae": candidate["ipsae"],
                        "ipsae_max": candidate.get("ipsae_max"),
                        "ipsae_mean": candidate.get("ipsae_mean"),
                        "binder_plddt": candidate.get(
                            "binder_plddt", candidate["plddt"]
                        ),
                        "complex_plddt": candidate["plddt"],
                        "apo_plddt": candidate.get("apo_plddt"),
                        "apo_rmsd": candidate.get("apo_rmsd"),
                        "ptm": candidate.get("ptm"),
                        "ranking_score": candidate.get("ranking_score"),
                        "mpnn_temperature": temperature,
                        "mpnn_aa_bias": "" if model_type == "na_mpnn" else bias,
                        "mpnn_model_type": model_type,
                        "alanine_percentage": candidate["ala"],
                        "selection_metric": ranking,
                        "scoring_model": scoring_model,
                        "involved_models": list(cycle_involved),
                        "apo_checked": candidate["apo_checked"],
                        **(
                            {
                                "objective_score": candidate["objective_score"],
                                "context_scores": candidate["context_scores"],
                                "requirements_passed": candidate["requirements_passed"],
                            }
                            if spec
                            else {}
                        ),
                    }
                )
            candidates.append(candidate)
        eligible = [
            c
            for c in candidates
            if binder_kind != "protein" or c["binder_rg"] <= rg_threshold
        ]
        low_ala = [c for c in eligible if c["ala"] <= max_alanine]
        pool = low_ala or eligible

        selected = None
        if matched_assessment and pool:
            _, selected = min(
                enumerate(pool),
                key=lambda pair: (
                    not pair[1]["public_quality_passed"],
                    -pair[1]["iptm"],
                    -pair[1].get("apo_plddt", 0.0),
                    pair[1].get("apo_rmsd", math.inf),
                    pair[0],
                ),
            )
        elif getattr(args, "apo_select", False):
            stable = [
                c for c in pool if c["apo_checked"] and c["public_quality_passed"]
            ]
            if stable:
                selected = max(stable, key=lambda c: c["apo_plddt"])
        if selected is None:
            selected = choose_compact_candidate(
                pool,
                ranking,
                high_iptm,
                require_rg=binder_kind == "protein",
                rg_threshold=rg_threshold,
                rg_preferred=rg_preferred,
            )
        if selected is not None:
            current = selected
            if scoring_model not in lineage_models:
                lineage_models.append(scoring_model)
            for key in ("iptm", "ipsae", "plddt"):
                record[f"cycle_{cycle + 1}_{key}"] = selected[key]
            record[f"cycle_{cycle + 1}_sequence"] = selected["seq"]
            preferred = selected["binder_rg"] < rg_preferred
            improve = (preferred and not best_preferred) or (
                preferred == best_preferred and selected[ranking] > best_score
            )
            if (
                selected["ala"] <= max_alanine
                and (
                    selected["public_quality_passed"]
                    if matched_assessment
                    else selected["iptm"] > high_iptm
                )
                and improve
                and selected.get("requirements_passed", True)
            ):
                best_score, best_sequence, best_cycle = (
                    selected[ranking],
                    selected["seq"],
                    cycle + 1,
                )
                best_preferred = preferred
        cycles.append(
            {
                "cycle": cycle + 1,
                "scoring_model": scoring_model,
                "seconds": time.perf_counter() - started,
                "mpnn_seconds": mpnn_record["seconds"],
                **(
                    {"mpnn_candidate_draws": mpnn_record["candidate_draws"]}
                    if "candidate_draws" in mpnn_record
                    else {}
                ),
                "candidates": candidates,
                "rg_rejected": len(candidates) - len(eligible),
                "selected_sequence": None if selected is None else selected["seq"],
            }
        )
        write(directory / "cycle.json", cycles[-1])
    if args.cycles == 0:
        best_score, best_sequence, best_cycle = initial[ranking], sequence, 0
    record.update(
        best_score=best_score if best_sequence else None,
        best_sequence=best_sequence,
        best_cycle=best_cycle,
        selection_metric=ranking,
        complete=True,
    )
    return record, cycles, accepted


WORKFLOW_ALIASES = {"percent_x": "cycling"}
WORKFLOW_CHOICES = ("cycling", "gumbel", "hallucination")


def normalize_workflow(value):
    return WORKFLOW_ALIASES.get(value, value)


def validate_antibody_template_default(args):
    """Require the requested antibody default unless conditioning is explicit."""
    if args.no_framework_template and args.framework_template:
        raise ValueError("--no-framework-template conflicts with --framework-template")
    if args.binder_type != "antibody" or normalize_workflow(args.workflow) != "cycling":
        if args.no_framework_template and (
            args.binder_type != "antibody"
            or normalize_workflow(args.workflow) != "gumbel"
        ):
            raise ValueError("--no-framework-template requires antibody cycling design")
        return
    if args.framework_template or not (
        args.no_framework_template or args.framework_msa
    ):
        unsupported = (
            set([args.model] + (args.cycle_models or [])) - FRAMEWORK_TEMPLATE_MODELS
        )
        if unsupported:
            raise ValueError(
                "Framework templates are unsupported for: "
                + ", ".join(sorted(unsupported))
                + ". Use --no-framework-template for explicit single-sequence antibody design."
            )
        if not args.framework_template:
            raise ValueError(
                "Antibody cycling defaults to single-sequence input with a masked framework template. "
                "Supply --framework-template parent.pdb (and --framework-template-chain when needed), "
                "or explicitly opt out with --no-framework-template."
            )


# The options most runs set. `--help` shows only these and `--help-all` shows every option.
# Hiding an option changes its help text only; it still parses and keeps its default.
COMMON_OPTIONS = frozenset(
    {
        "-h",
        "--help",
        "--help-all",
        "--workflow",
        "--model",
        "--cycle-models",
        "--input",
        "--target-seq",
        "--ligand-ccd",
        "--ligand-smiles",
        "--nucleic-seq",
        "--nucleic-type",
        "--binder-length",
        "--binder-seq",
        "--binder-type",
        "--cyclic",
        "--cdr-positions",
        "--framework-template",
        "--framework-template-chain",
        "--partial-diffusion-structure",
        "--partial-diffusion-t",
        "--designs",
        "--cycles",
        "--cycling-init",
        "--mpnn-model",
        "--mpnn-draws",
        "--mpnn-samples",
        "--hallucination-steps",
        "--hallucination-lr",
        "--hallucination-recipe",
        "--no-fix-interface",
        "--msa-mode",
        "--offline",
        "--exact",
        "--seed",
        "--gpu",
        "--output",
    }
)


def ignored_search_options(parser, args, argv):
    """Hallucination-only options typed on the command line although the workflow does not use them.

    The tokens are resolved the way argparse resolved them, so an alias, an abbreviation, an
    explicit zero and a value equal to the default are all reported.
    """
    if args.workflow == "hallucination":
        return []
    typed = set()
    for token in argv:
        if token == "--":
            break
        if token.startswith("--"):
            resolved = parser._parse_optional(token.split("=", 1)[0])
            if isinstance(resolved, list):
                resolved = resolved[0] if len(resolved) == 1 else None
            if resolved is not None and resolved[0] is not None:
                typed.add(resolved[0].dest)
    return [
        action.option_strings[0]
        for action in parser._actions
        if action.dest in typed
        and action.dest.startswith("hallucination_")
        and action.dest != "hallucination_recipe"
    ]


def hide_advanced_options(parser):
    for action in parser._actions:
        if action.option_strings and not COMMON_OPTIONS.intersection(
            action.option_strings
        ):
            action.help = argparse.SUPPRESS
    # A section whose options are all hidden would still print its header and description.
    for group in parser._action_groups:
        if group._group_actions and all(
            action.help == argparse.SUPPRESS for action in group._group_actions
        ):
            group.description = None


class HiddenGroupHelpFormatter(argparse.HelpFormatter):
    """Format usage without mutually exclusive groups whose options are all hidden.

    argparse raises an AssertionError while formatting the usage of such a group (seen on
    Python 3.9). The groups stay registered on the parser, which enforces the conflicts
    from them at parse time; only the usage text leaves them out.
    """

    def add_usage(self, usage, actions, groups, prefix=None):
        visible_groups = [
            group
            for group in groups
            if any(action.help != argparse.SUPPRESS for action in group._group_actions)
        ]
        super().add_usage(usage, actions, visible_groups, prefix)


# Friendlier names for existing options. Each new name is an alias: it sets the same
# value as the old one, and no old name is renamed, removed or reordered.
OPTION_ALIASES = {
    "--designs": ("--num-designs",),
    "--cycles": ("--redesign-cycles",),
    "--mpnn-samples": ("--candidates-per-cycle",),
    "--mpnn-draws": ("--candidate-draws",),
    "--percent-x": ("--initial-mask-percent",),
    "--cdr-percent-x": ("--cdr-initial-mask-percent",),
    "--exact": ("--full-precision",),
    "--gumbel-scale": ("--initialization-scale",),
    "--generation-recycles": ("--refold-recycles",),
    "--generation-prediction-seed": ("--refold-seed",),
    "--hallucination-steps": ("--optimization-steps",),
    "--hallucination-lr": ("--learning-rate",),
    "--hallucination-optimizer": ("--optimizer",),
    "--hallucination-initialization": ("--initialization-mode",),
    "--hallucination-w-inter": ("--target-contact-weight",),
    "--hallucination-w-intra": ("--binder-contact-weight",),
    "--hallucination-w-apo": ("--unbound-fold-weight",),
    "--hallucination-w-helix": ("--helix-weight",),
    "--hallucination-msa-mode": ("--binder-msa-conditioning",),
    "--hallucination-profile-mode": ("--binder-profile-conditioning",),
    "--hallucination-recipe": ("--recipe",),
    "--interface-cutoff": ("--fixed-interface-cutoff",),
    "--interface-distance": ("--target-interface-distance",),
}


def add_option_aliases(parser):
    """Register every OPTION_ALIASES name on the action of its old name."""
    for old, aliases in OPTION_ALIASES.items():
        action = parser._option_string_actions[old]
        for alias in aliases:
            if alias in parser._option_string_actions:
                raise ValueError(f"{alias} is already an option")
            action.option_strings.append(alias)
            parser._option_string_actions[alias] = action


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=HiddenGroupHelpFormatter
    )
    parser.add_argument(
        "--help-all",
        action="store_true",
        help="show every option, including advanced and diagnostic ones",
    )

    run = parser.add_argument_group(
        "run and output",
        "Choose the design method, designer model, count and destination",
    )
    run.add_argument(
        "--workflow",
        type=normalize_workflow,
        choices=WORKFLOW_CHOICES,
        default="cycling",
        help="design search to run: cycling (Protein-Hunter X-masking cycle, "
        "default; alias percent_x), gumbel (cycling with Gumbel-softmax "
        "initialization), or hallucination (BoltzDesign1). --model stays "
        "explicit: the eleven models differ in what they support, so picking "
        "one is a choice about the experiment rather than boilerplate.",
    )
    run.add_argument(
        "--model",
        required=True,
        help="structure prediction model acting as the designer (see proteinhunters-doctor --list-models)",
    )
    run.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new output directory for campaign results and exports",
    )
    run.add_argument(
        "--designs",
        type=int,
        default=2,
        help="number of independent designs to run in this campaign (default 2)",
    )
    run.add_argument(
        "--seed",
        type=int,
        default=0,
        help="base random seed for design initialization (default 0)",
    )
    run.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="physical GPU index from nvidia-smi (default 0)",
    )
    run.add_argument(
        "--exact",
        action="store_true",
        help="score every fold in fp32; both predictors otherwise default to "
        "FAST mixed precision (af3.cu:96, ef2.cu:443), so the cycle "
        "scores that drive acceptance are mixed-precision by default",
    )
    run.add_argument(
        "--retention",
        choices=("standard", "debug"),
        default="standard",
        help="Standard skips redundant artifacts; debug retains diagnostic copies",
    )
    run.add_argument(
        "--backend",
        choices=("cuda",),
        default="cuda",
        help="native execution backend. Only cuda exists, so this option has no effect",
    )
    run.add_argument(
        "--worker-startup",
        choices=("serial", "parallel"),
        default="parallel",
        help="start prediction and MPNN workers in parallel (default) or serially",
    )
    run.add_argument(
        "--fold-workers",
        type=int,
        default=2,
        help="Concurrent fold submissions per cycle; does not change results",
    )

    source = parser.add_argument_group(
        "target and binder",
        "Either a prepared job file, or the target and binder spelled out on the command line",
    )
    source.add_argument(
        "--input",
        type=Path,
        help="prepared AF3-format JSON job file instead of spelling out the target on the CLI",
    )
    source.add_argument(
        "--target-seq",
        "--protein_seqs",
        action="append",
        default=[],
        metavar="SEQ[:SEQ]",
        help="protein target chain; repeatable",
    )
    source.add_argument(
        "--ligand-smiles",
        "--ligand_smiles",
        action="append",
        default=[],
        metavar="SMILES",
        help="ligand target by SMILES; repeatable",
    )
    source.add_argument(
        "--ligand-ccd",
        "--ligand_ccd",
        action="append",
        default=[],
        metavar="CCD",
        help="ligand target by CCD code; repeatable",
    )
    source.add_argument(
        "--nucleic-seq",
        "--nucleic_seq",
        action="append",
        default=[],
        metavar="SEQ",
        help="DNA/RNA target chain; repeatable",
    )
    source.add_argument(
        "--nucleic-type",
        "--nucleic_type",
        choices=("dna", "rna"),
        default="dna",
        help="nucleic acid polymer type for --nucleic-seq (default dna)",
    )
    source.add_argument(
        "--binder-length",
        "--binder_length",
        type=str,
        metavar="N|MIN-MAX",
        help="length of the X-masked binder (integer N or inclusive range MIN-MAX, e.g. 8-18, sampled per design) when no --binder-seq is given",
    )
    source.add_argument("--binder-seq", "--binder_seq", help="starting binder sequence")
    source.add_argument(
        "--binder-type",
        "--binder_type",
        choices=("protein", "antibody", "dna", "rna"),
        default="protein",
        help="binder molecule class (default protein)",
    )
    source.add_argument(
        "--cyclic",
        action="store_true",
        help=(
            "design a cyclic binder: its relative positional encoding wraps, so "
            "residue 1 sits one step from residue L. Conditions the whole chain as "
            "a closed polymer rather than tying two atoms together"
        ),
    )

    alignment = parser.add_argument_group("target MSAs")
    alignment.add_argument(
        "--msa-mode",
        choices=("auto", "cache-only", "search", "single"),
        default="auto",
        help="auto (default) uses cached MSAs and queries the configured provider "
        "(default ColabFold) on cache misses unless --offline is set; "
        "cache-only requires cached or inline target MSAs; "
        "search replaces target unpaired MSAs; single skips searching",
    )
    alignment.add_argument(
        "--offline",
        action="store_true",
        default=env_truthy("PROTEINHUNTERS_OFFLINE"),
        help="forbid remote MSA uploads on cache misses (also enabled by PROTEINHUNTERS_OFFLINE=1)",
    )
    alignment.add_argument(
        "--msa-search-binary",
        default=os.environ.get("PROTEINHUNTERS_MSA_BINARY"),
        help="path to msa-search executable (default: checkout layout or PROTEINHUNTERS_MSA_BINARY)",
    )
    alignment.add_argument(
        "--msa-server",
        default=os.environ.get(
            "PROTEINHUNTERS_MSA_SERVER", "https://api.colabfold.com"
        ),
        help="MSA search API server URL (default: https://api.colabfold.com)",
    )
    alignment.add_argument(
        "--msa-database-id",
        default="colabfold-current",
        help="database identity included in the cache key; cached alignments stay frozen until refresh",
    )
    alignment.add_argument(
        "--msa-cache",
        type=Path,
        default=Path(
            os.environ.get(
                "PROTEINHUNTERS_MSA_CACHE", Path.home() / ".cache/proteinhunters/msa"
            )
        ),
        help="directory for cached target MSAs (default: ~/.cache/proteinhunters/msa)",
    )
    alignment.add_argument(
        "--no-msa-cache",
        dest="msa_cache",
        action="store_const",
        const=None,
        help="disable reading and writing the shared MSA cache",
    )
    alignment.add_argument(
        "--msa-refresh",
        action="store_true",
        help="re-query the MSA server even when a cached alignment exists",
    )
    alignment.add_argument(
        "--msa-timeout",
        type=float,
        default=1200,
        help="timeout in seconds for each MSA search request (default 1200)",
    )

    cycling = parser.add_argument_group(
        "cycling (Protein-Hunter)",
        "Redesign cycle count, sampling budget and scoring options",
    )
    cycling.add_argument(
        "--cycles",
        type=int,
        default=GENERATION_DEFAULTS["cycles"],
        help="number of MPNN-and-refold cycles per design (default 8)",
    )
    cycling.add_argument(
        "--mpnn-samples",
        type=int,
        default=GENERATION_DEFAULTS["mpnn_samples"],
        help="MPNN sequences to refold per cycle after ranking draws by MPNN score (default 2)",
    )
    cycling.add_argument(
        "--mpnn-draws",
        type=int,
        help="MPNN sequences to draw and rank by MPNN score before refolding. "
        "Protein binders draw at least 8 by default in cycling workflows and "
        "at least 16 for protein-on-protein hallucination. Set equal to "
        "--mpnn-samples to refold every draw.",
    )
    cycling.add_argument(
        "--cycling-init",
        choices=("percent_x", "gumbel", "gaussian"),
        default=None,
        help="initialization method for --workflow cycling: percent_x (default, masked X), "
        "gumbel (Gumbel-softmax profile; alias: --workflow gumbel), or gaussian "
        "(Gaussian-softmax profile)",
    )
    cycling.add_argument(
        "--percent-x",
        type=int,
        default=70,
        help="percentage of binder positions initialized as X in cycling workflow (default 70)",
    )
    cycling.add_argument(
        "--gumbel-scale",
        type=float,
        help="override the initialization scale for Gumbel or hallucination",
    )
    cycling.add_argument(
        "--generation-recycles",
        type=int,
        default=GENERATION_DEFAULTS["generation_recycles"],
        help="structure-prediction recycles during generation scoring (default 3)",
    )
    cycling.add_argument(
        "--generation-prediction-seed",
        type=int,
        default=None,
        help="base seed for scaffold and post-MPNN holo/apo predictions; "
        "adds 1000 per design. Defaults to a fixed prediction seed of 1. "
        "Use the same value as --seed to match each design's initialization seed",
    )
    cycling.add_argument(
        "--cycle-models",
        "--cycle_models",
        default=None,
        help="rotate the SCORING model across redesign cycles, e.g. "
        '"esmfold2,esmfold2_fast". The search model (--model) is '
        "unchanged. Each distinct model holds its own resident "
        "weights, so a long rotation costs GPU memory",
    )
    cycling.add_argument(
        "--cycle-template",
        action="store_true",
        help="feed each cycle's selected structure back as a template for "
        "the binder chain in the next cycle's folds. A search aid "
        "only; assessor conditioning is configured separately.",
    )
    cycling.add_argument(
        "--partial-diffusion-structure",
        "--partial_diffusion_structure",
        type=Path,
        help="PDB/mmCIF seed structure for Cycle-0 partial diffusion "
        "(starts denoising at noise fraction --partial-diffusion-t instead of pure noise)",
    )
    cycling.add_argument(
        "--partial-diffusion-t",
        "--partial_diffusion_t",
        type=float,
        default=None,
        help="noise fraction in (0, 1] for partial diffusion (default 0.5 when "
        "--partial-diffusion-structure is given; smaller stays closer to the seed scaffold, "
        "1.0 is full de novo diffusion)",
    )
    cycling.add_argument(
        "--apo-select",
        "--apo_select",
        action="store_true",
        default=False,
        help="fold EVERY candidate apo and prefer the apo-stable one when "
        "choosing a cycle winner, instead of ranking on ipTM alone and "
        "applying the apo gate last",
    )

    halluc = parser.add_argument_group(
        "hallucination (BoltzDesign1)",
        "Gradient-based sequence optimization settings (--workflow hallucination)",
    )
    halluc.add_argument(
        "--hallucination-recipe",
        choices=HALLUCINATION_RECIPES,
        help="use the versioned per-model protein or small-molecule search settings",
    )
    halluc.add_argument(
        "--hallucination-steps",
        type=int,
        default=GENERATION_DEFAULTS["hallucination_steps"],
        help=f"total gradient optimization steps for hallucination (default {GENERATION_DEFAULTS['hallucination_steps']})",
    )
    halluc.add_argument(
        "--hallucination-lr",
        type=float,
        default=GENERATION_DEFAULTS["hallucination_lr"],
        help="learning rate for hallucination sequence optimization (default 0.2)",
    )
    halluc.add_argument(
        "--hallucination-soft-start-lr",
        type=float,
        help="interpolate the learning rate from this value to --hallucination-lr "
        "during the soft stage",
    )
    halluc.add_argument(
        "--hallucination-optimizer",
        choices=("sgd", "adam"),
        default=GENERATION_DEFAULTS["hallucination_optimizer"],
        help="optimizer for hallucination updates (default sgd)",
    )
    halluc.add_argument(
        "--hallucination-initialization",
        choices=DESIGN_INITIALIZATION_MODES,
        default=GENERATION_DEFAULTS["hallucination_initialization"],
        help="sequence initialization for hallucination "
        "(default: Gaussian logits with standard deviation 0.01)",
    )
    halluc.add_argument(
        "--hallucination-contacts",
        type=int,
        help="override the number of intrabinder contacts used by the design objective",
    )
    halluc.add_argument(
        "--hallucination-w-intra",
        type=float,
        default=None,
        help="weight on LONG-RANGE intra-binder contacts (default 0.5 against "
        "the interface term 1.0); raises pressure toward a binder that "
        "folds on its own, which apo pLDDT measures",
    )
    halluc.add_argument(
        "--hallucination-w-inter",
        type=float,
        default=None,
        help="weight on binder-target contacts (default 1.0)",
    )
    halluc.add_argument(
        "--hallucination-w-apo",
        type=float,
        default=None,
        help="weight on a SECOND forward pass over the binder WITHOUT its "
        "target, so the objective sees whether it folds alone. 0 (the "
        "default) is the behaviour of every run before 2026-11-19; the "
        "intra-binder contact proxy saturates well below the apo gate",
    )
    halluc.add_argument(
        "--hallucination-w-helix",
        type=float,
        default=None,
        help="helix term (default -0.15)",
    )
    halluc.add_argument(
        "--hallucination-ligand-masked-steps",
        type=int,
        default=0,
        help="opt-in binder-only updates before exposing ligand targets (GPU qualification pending)",
    )
    halluc.add_argument(
        "--hallucination-msa-mode",
        choices=(
            "legacy",
            "detached",
            "integer_query",
            "boltzdesign",
            "query_only",
            "query_grad",
        ),
        default=None,
        help="binder sequence conditioning in the design-search MSA. integer_query "
        "truncates amino-acid values to integers in the binder query row. "
        "boltzdesign is a compatibility alias for integer_query. query_only "
        "and query_grad update the binder query row and retain the target alignment",
    )
    halluc.add_argument(
        "--hallucination-profile-mode",
        type=lambda mode: "position" if mode == "detached_position" else mode,
        choices=(
            "frozen",
            "position",
            "position_grad",
            "mean",
            "zero",
            "argmax",
            "argmax_grad",
        ),
        default=None,
        help="binder profile conditioning. position_grad differentiates through "
        "the per-position profile. detached_position is an alias for position. "
        "mean averages the integer-converted binder representation across positions "
        "and requires the integer_query MSA mode. argmax uses the top amino acid "
        "at each position; argmax_grad adds a straight-through profile gradient",
    )
    halluc.add_argument(
        "--hallucination-msa-rows",
        type=int,
        default=None,
        help="MSA rows the design search reads (recipe default 1024). "
        "Prediction caps at 1024, so the scorer never sees more.",
    )
    halluc.add_argument(
        "--hallucination-recycles",
        type=int,
        default=GENERATION_DEFAULTS["hallucination_recycles"],
        help="extra trunk passes in the design search (default 0)",
    )
    halluc.add_argument(
        "--hallucination-detach-recycle-state",
        action="store_true",
        default=False,
        help="detach recycled state before the final hallucination pass "
        "(BoltzDesign1/BindCraft-style stop-gradient on prior recycles; "
        "applies when --hallucination-recycles > 0)",
    )
    halluc.add_argument(
        "--hallucination-precision",
        choices=("fp32", "tf32", "bf16"),
        default=None,
        help="design-search gradient precision; default bf16",
    )

    def _parse_activation_cache_mb(value):
        if str(value).strip().lower() == "auto":
            return "auto"
        try:
            parsed = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                "must be 'auto' or a nonnegative integer (MiB)"
            ) from exc
        if parsed < 0:
            raise argparse.ArgumentTypeError(
                "must be 'auto' or a nonnegative integer (MiB)"
            )
        return parsed

    halluc.add_argument(
        "--hallucination-activation-cache-mb",
        type=_parse_activation_cache_mb,
        default="auto",
        help="GPU memory budget in MiB (or 'auto', default) to reuse forward "
        "activations during backward for zero-recycle all-atom models. "
        "'auto' uses up to min(48 GiB, 60%% of free VRAM) while leaving at "
        "least 12 GiB free; pass 0 to disable caching.",
    )
    halluc.add_argument(
        "--hallucination-preparation-seed",
        type=int,
        default=None,
        help="fix design feature preparation independently of sequence "
        "initialization; defaults to each design seed. Native feature RNG uses "
        "this value plus one",
    )
    halluc.add_argument(
        "--hallucination-refresh-features-every",
        type=int,
        default=None,
        help="interval for rebuilding native input features. Zero freezes input "
        "features. By default ESMFold2 and ESMFold2 Fast refresh the ESMC "
        "embeddings from the current binder sequence before every update.",
    )
    halluc.add_argument(
        "--no-fix-interface",
        dest="fix_interface",
        action="store_false",
        help="let MPNN redesign the binder interface too; by default a "
        "hallucination run holds the contact residues at the fold's "
        "identities (cycling and gumbel are unaffected)",
    )
    halluc.add_argument(
        "--interface-cutoff",
        type=float,
        default=4.0,
        help="angstroms, any-atom, for the fixed interface (BoltzDesign uses 4)",
    )

    antibody = parser.add_argument_group(
        "antibody and CDRs",
        "Framework-held antibody/VHH CDR design options (--binder-type antibody)",
    )
    antibody.add_argument(
        "--cdr-positions",
        "--cdr_positions",
        help="1-based inclusive CDR residue ranges (e.g. 27-34,52-59,98-118); omit for ANARCI detection",
    )
    antibody.add_argument(
        "--cdr-definition",
        "--cdr_definition",
        "--cdr-scheme",
        "--cdr_scheme",
        dest="cdr_definition",
        default="imgt",
        choices=ANTIBODY_SCHEMES,
        help="which CDR definition ANARCI auto-detection applies when "
        "--cdr-positions is omitted (default imgt). Definitions disagree about "
        "where a loop ends: on the same chain imgt gives an eight-residue CDR1, "
        "kabat a five-residue one with a seventeen-residue CDR2, and north "
        "wider loops drawn from structural contacts. This picks which residues "
        "are redesigned, so it is a design choice. --cdr-scheme is accepted as "
        "the former name",
    )
    antibody.add_argument(
        "--cdr-percent-x",
        "--cdr_percent_X",
        type=float,
        default=100,
        help="percentage of CDR residues masked to X on initialization (default 100)",
    )
    antibody.add_argument(
        "--framework-template",
        type=Path,
        help="Parent PDB/mmCIF required by default for antibody cycling; removes CDR atoms and templates only aligned fixed framework positions",
    )
    antibody.add_argument(
        "--no-framework-template",
        action="store_true",
        help="Explicitly disable the default framework template for antibody cycling; antibody input stays single-sequence unless --framework-msa is supplied",
    )
    antibody.add_argument(
        "--framework-template-chain",
        help="Protein chain in --framework-template; required when the file contains multiple protein chains",
    )
    antibody.add_argument(
        "--framework-template-positions",
        help="Optional 1-based query ranges to template, with CDRs always excluded; use antibody domain spans to exclude scFv linkers and tags",
    )
    antibody.add_argument(
        "--framework-msa",
        type=Path,
        help="Parent-query A3M for antibody cycling design; homolog CDR columns are masked and the query is refreshed each fold",
    )

    objective = parser.add_argument_group(
        "target objectives and structural requirements"
    )
    objective.add_argument(
        "--target-objective",
        choices=("joint", "dual", "bispecific"),
        default="joint",
        help="dual evaluates each antigen separately; bispecific also evaluates their joint complex; every context must pass",
    )
    objective.add_argument(
        "--target-groups",
        help="antigen groups, e.g. B+C,D; groups must partition every target chain",
    )
    objective.add_argument(
        "--interface-distance",
        type=float,
        default=8.0,
        help="maximum binder–antigen heavy-atom distance in each dual/bispecific context (angstroms)",
    )
    objective.add_argument(
        "--contact",
        action="append",
        default=[],
        metavar="A:10,B:25@8",
        help="binder-target heavy-atom contact; repeatable, one-based sequence positions",
    )
    objective.add_argument(
        "--pocket",
        action="append",
        default=[],
        metavar="B:20-25@8",
        help="every listed target residue must contact some binder residue; repeatable",
    )
    objective.add_argument(
        "--restraint-weight",
        type=float,
        default=1.0,
        help="weight of normalized distance-restraint losses and coordinate-violation penalties",
    )
    objective.add_argument(
        "--motif-structure",
        type=Path,
        help="PDB/mmCIF supplying a fixed structural motif",
    )
    objective.add_argument(
        "--motif-chain",
        default="A",
        help="chain ID inside --motif-structure (default A)",
    )
    objective.add_argument(
        "--motif-residues", help="one-based source sequence positions, e.g. 5-10,20-24"
    )
    objective.add_argument(
        "--motif-positions",
        help="matching positions in the binder; defaults to source positions",
    )
    objective.add_argument(
        "--motif-rmsd-threshold",
        type=float,
        default=2.0,
        help="maximum aligned N/CA/C motif RMSD, angstroms",
    )
    objective.add_argument(
        "--motif-distance-tolerance",
        type=float,
        default=1.5,
        help="allowed representative-atom distance interval around the reference, angstroms",
    )
    objective.add_argument(
        "--target-template",
        "--target_template",
        type=Path,
        help="mmCIF to attach as a template for the TARGET chain(s). The "
        "featuriser has always read target templates; this exposes "
        "them without hand-editing the input JSON. Not the binder - "
        "see --cycle-template for that.",
    )
    objective.add_argument(
        "--target-template-chain",
        "--target_template_chain",
        help="restrict --target-template to one target chain id; "
        "default is every target protein chain",
    )

    design = parser.add_argument_group(
        "sequence design",
        "Redesign and acceptance settings",
    )
    design.add_argument(
        "--mpnn-model",
        "--mpnn_model",
        default="auto",
        choices=("auto", "soluble_mpnn", "protein_mpnn", "ligand_mpnn", "abmpnn"),
        help="MPNN checkpoint; auto selects the family for the target and binder",
    )
    design.add_argument(
        "--mpnn-temperature",
        "--temperature",
        type=float,
        default=0.1,
        help="MPNN sampling temperature",
    )
    design.add_argument(
        "--mpnn-seed",
        "--mpnn_seed",
        type=int,
        default=111,
        help="base MPNN sampling seed (default 111; offset per design/seed for antibody runs and --hallucination-recipe presets)",
    )
    design.add_argument(
        "--omit-AA",
        "--omit_AA",
        dest="omit_aa",
        default="C",
        metavar="AA",
        help=(
            "residues MPNN may not sample, comma separated; defaults to cysteine. "
            "Fixed identities are preserved. Gumbel initialization omits cysteine "
            "independently of this flag"
        ),
    )
    proline = design.add_mutually_exclusive_group()
    proline.add_argument(
        "--exclude-P",
        "--exclude_P",
        dest="exclude_p",
        action="store_true",
        default=GENERATION_DEFAULTS["exclude_p"],
        help="also omit proline in the first redesign cycle (default)",
    )
    proline.add_argument(
        "--no-exclude-P",
        "--no_exclude_P",
        dest="exclude_p",
        action="store_false",
        help="leave proline available in the first redesign cycle",
    )
    design.add_argument(
        "--alanine-bias",
        "--alanine_bias",
        choices=("auto", "on", "off"),
        default=GENERATION_DEFAULTS["alanine_bias"],
        help="alanine bias ramp: auto applies it to a ligand target with "
        "no protein chain, as the reference does (default)",
    )
    design.add_argument(
        "--alanine-bias-start",
        "--alanine_bias_start",
        type=float,
        default=-0.5,
        help="bias at the first cycle",
    )
    design.add_argument(
        "--alanine-bias-end",
        "--alanine_bias_end",
        type=float,
        default=-0.1,
        help="bias at the last cycle; the ramp is linear",
    )
    design.add_argument(
        "--max-alanine-percentage",
        "--max_alanine_percentage",
        type=float,
        default=0.2,
        help="reject a candidate above this alanine fraction, between 0 and 1 (default 0.2)",
    )
    design.add_argument(
        "--high-iptm-threshold",
        "--high_iptm_threshold",
        type=float,
        default=0.8,
        help="ipTM a candidate must exceed to be accepted",
    )
    design.add_argument(
        "--high-plddt-threshold",
        "--high_plddt_threshold",
        type=float,
        default=0.8,
        help="complex pLDDT a candidate must exceed",
    )
    gate = design.add_mutually_exclusive_group()
    gate.add_argument(
        "--apo-check",
        dest="apo_check",
        action="store_true",
        default=True,
        help="apply the apo-stability gate (default)",
    )
    gate.add_argument(
        "--no-apo-check",
        dest="apo_check",
        action="store_false",
        help="skip the apo-stability gate",
    )
    design.add_argument(
        "--apo-rmsd-threshold",
        "--apo_rmsd_threshold",
        type=float,
        default=2.5,
        help="apo/holo binder RMSD (A) the gate requires",
    )
    design.add_argument(
        "--apo-plddt-threshold",
        "--apo_plddt_threshold",
        type=float,
        default=0.8,
        help="minimum apo pLDDT required by the stability gate",
    )
    design.add_argument(
        "--binder-rg-threshold",
        "--binder_rg_threshold",
        type=float,
        default=20.0,
        help="binder radius of gyration (A) the gate allows; "
        "NOT an upstream criterion - pass inf for the "
        "reference gate, which has no design-time Rg term",
    )
    design.add_argument(
        "--binder-rg-preferred",
        "--binder_rg_preferred",
        type=float,
        default=18.5,
        help="Rg (A) below which a candidate is preferred when choosing between cycles",
    )
    design.add_argument(
        "--no-homo-repeat-filter",
        "--no_homo_repeat_filter",
        dest="no_homo_repeat_filter",
        action="store_true",
        help="do not mark samples with 6+ identical consecutive residues; "
        "this workflow records the mark but never discards a sample",
    )

    paths = parser.add_argument_group(
        "binaries and paths",
        "Override native worker binaries, weights and MPNN backends (auto-resolved from checkout by default)",
    )
    paths.add_argument(
        "--binary",
        default=os.environ.get("PROTEINHUNTERS_CUDA_BINARY"),
        help="path to cf-af3 or cf-ef2 structure-prediction binary",
    )
    paths.add_argument(
        "--weights-root",
        default=os.environ.get("PROTEINHUNTERS_CUDA_WEIGHTS_ROOT"),
        help="directory containing downloaded structure model weights",
    )
    paths.add_argument(
        "--mpnn-python",
        default=os.environ.get("MPNN_PYTHON"),
        help="Python interpreter for the fallback Torch MPNN backend",
    )
    paths.add_argument(
        "--mpnn-entrypoint",
        default=os.environ.get("PROTEINHUNTERS_MPNN_ENTRYPOINT"),
        help="LigandMPNN run.py entrypoint for the fallback Torch MPNN backend",
    )
    paths.add_argument(
        "--mpnn-native",
        "--mpnn_native",
        default=DEFAULT_CF_MPNN,
        help="path to resident cf-mpnn; automatically used when its executable "
        "and startup checkpoint blob are available",
    )
    paths.add_argument(
        "--no-mpnn-native",
        "--no_mpnn_native",
        dest="mpnn_native",
        action="store_const",
        const=None,
        help="redesign through the Python MPNN entrypoint instead",
    )
    paths.add_argument(
        "--mpnn-native-weights",
        "--mpnn_native_weights",
        default=None,
        help="cf-mpnn weight blob (default: beside the binary)",
    )
    paths.add_argument(
        "--nampnn-entrypoint",
        "--nampnn_entrypoint",
        default=os.environ.get("PROTEINHUNTERS_NAMPNN_ENTRYPOINT"),
        help="NAMPNN inference/run.py; required for a dna or rna binder",
    )
    paths.add_argument(
        "--gradient-binary",
        default=os.environ.get("PROTEINHUNTERS_GRADIENT_BINARY"),
        help="path to design_server or ef2_design_server gradient worker",
    )
    paths.add_argument(
        "--featurizer",
        default=os.environ.get("PROTEINHUNTERS_FEATURIZER"),
        help="path to af3-featurise executable for hallucination",
    )
    add_option_aliases(parser)
    return parser


def validate_msa_options(args):
    offline = bool(getattr(args, "offline", False)) or env_truthy(
        "PROTEINHUNTERS_OFFLINE"
    )
    if offline and args.msa_mode == "search":
        raise ValueError(
            "--offline (or PROTEINHUNTERS_OFFLINE=1) cannot be combined with --msa-mode search"
        )
    if (args.msa_mode == "cache-only" or offline) and args.msa_refresh:
        raise ValueError(
            "--msa-refresh cannot be combined with --msa-mode cache-only or --offline"
        )
    return offline


def _nonempty_file(path):
    return path.is_file() and path.stat().st_size > 0


def _torch_checkpoint(entrypoint, pt_name):
    if not entrypoint:
        return None
    script = Path(entrypoint)
    if not script.is_file():
        return None
    return script.resolve().parent / "model_params" / pt_name


def resolve_mpnn_setup(args, targets):
    """Resolve MPNN weights before GPU startup; skips all MPNN checks when cycles == 0.

    Returns ``(native_weights, fallback_note)``. Uses ``resolve_native_weights`` (same
    parent-directory sibling lookup as ``MpnnNativeSession``) and symlink-resolved
    Torch ``model_params/`` lookup (matching ``redesign.py``). When ``--mpnn-model auto``
    selects ``abmpnn`` without usable weights, warns on stderr and switches to
    ``soluble_mpnn``. Drops unusable ``native_weights`` when a valid Torch checkpoint
    is available so native startup does not abort a valid Torch run. Fails fast when
    explicit ``--mpnn-model abmpnn`` lacks weights.
    """
    if getattr(args, "cycles", 1) == 0:
        return None, None

    native_weights = None
    if getattr(args, "mpnn_native", None) and _nonempty_file(Path(args.mpnn_native)):
        native_weights = Path(
            args.mpnn_native_weights or Path(args.mpnn_native).parent / "mpnn/weights"
        )
    requested = getattr(args, "mpnn_model", "auto")
    selected = mpnn_model_type(
        targets, getattr(args, "binder_type", "protein"), requested
    )
    if selected == "na_mpnn":
        return native_weights, None

    def _availability(model_name):
        arch, pt_name = CHECKPOINTS[model_name]
        has_native = (
            native_weights is not None
            and resolve_native_weights(native_weights, arch, pt_name)[1]
        )
        torch_ckpt = _torch_checkpoint(getattr(args, "mpnn_entrypoint", None), pt_name)
        has_torch = bool(torch_ckpt is not None and _nonempty_file(torch_ckpt))
        return has_native, has_torch, torch_ckpt

    has_native, has_torch, torch_ckpt = _availability(selected)
    fallback_note = None

    if requested == "auto" and selected == "abmpnn" and not (has_native or has_torch):
        args.mpnn_model_requested = "auto"
        args.mpnn_model = "soluble_mpnn"
        selected = "soluble_mpnn"
        fallback_note = "abmpnn weights not found; falling back to soluble_mpnn"
        print(f"[generate] Warning: {fallback_note}", file=sys.stderr, flush=True)
        has_native, has_torch, torch_ckpt = _availability(selected)
    elif requested == "abmpnn" and not (has_native or has_torch):
        raise FileNotFoundError(
            "Requested --mpnn-model abmpnn requires non-empty weights: "
            f"native abmpnn.bin (with {MpnnNativeSession.STARTUP_BLOB}) or Torch "
            f"{torch_ckpt or 'model_params/abmpnn.pt'}"
        )

    if native_weights is not None and not has_native and has_torch:
        native_weights = None

    return native_weights, fallback_note


def validate_quality_thresholds(args):
    if any(
        value is not None and not 0 <= value <= 1
        for value in (
            args.max_alanine_percentage,
            args.high_iptm_threshold,
            args.high_plddt_threshold,
            args.apo_plddt_threshold,
        )
    ):
        raise ValueError("Alanine and quality thresholds are fractions between 0 and 1")
    value = args.apo_rmsd_threshold
    if value is not None and (not math.isfinite(value) or value <= 0):
        raise ValueError(
            "The apo RMSD threshold must be a positive distance in angstroms"
        )


def main(argv=None):
    parser = build_parser()
    if "--help-all" in (sys.argv[1:] if argv is None else argv):
        parser.print_help()
        raise SystemExit(0)
    hide_advanced_options(parser)
    args = parser.parse_args(
        argv, namespace=argparse.Namespace(**dict.fromkeys(GENERATION_DEFAULTS))
    )
    ignored = ignored_search_options(
        parser, args, sys.argv[1:] if argv is None else argv
    )
    if ignored:
        print(
            f"[generate] Ignored with --workflow {args.workflow}: {', '.join(ignored)}. "
            "These options only apply to --workflow hallucination.",
            file=sys.stderr,
            flush=True,
        )
    apply_defaults(args)
    if args.workflow == "hallucination" and (
        args.model not in GRADIENT_MODELS
        or not args.featurizer
        or not args.gradient_binary
    ):
        parser.error(
            f"Hallucination needs --featurizer, --gradient-binary and a model with "
            f"verified gradients: {', '.join(sorted(GRADIENT_MODELS))}"
        )
    if getattr(args, "cycling_init", None) is not None:
        if args.workflow == "hallucination":
            parser.error("--cycling-init only applies to --workflow cycling")
        if args.cycling_init in ("gumbel", "gaussian"):
            args.workflow = "gumbel"
    if args.workflow == "gumbel" and args.model not in SOFT_MODELS:
        parser.error(
            "Native Gumbel integration is unavailable for this model; supported: "
            + ", ".join(sorted(SOFT_MODELS))
        )
    if args.designs < 1 or min(args.seed, args.gpu) < 0:
        parser.error("Invalid count, budget or seed")
    if (
        args.generation_prediction_seed is not None
        and args.generation_prediction_seed < 0
    ):
        parser.error("The generation prediction seed must be non-negative")
    if not 0 <= args.percent_x <= 100:
        parser.error("Percent-X must be between 0 and 100")
    from proteinhunters.model_catalog import MODELS

    if args.model not in MODELS:
        parser.error(
            f"unknown --model {args.model!r}. Available models: "
            + ", ".join(sorted(MODELS))
        )
    if args.cycle_models:
        args.cycle_models = [
            m.strip() for m in args.cycle_models.split(",") if m.strip()
        ]
        unknown = [m for m in args.cycle_models if m not in MODELS]
        if unknown:
            parser.error(
                "unknown --cycle-models: "
                + ", ".join(unknown)
                + ". Available models: "
                + ", ".join(sorted(MODELS))
            )
    if not math.isfinite(args.mpnn_temperature) or args.mpnn_temperature <= 0:
        parser.error("MPNN temperature must be positive and finite")
    if args.mpnn_seed < 0:
        parser.error("MPNN seed must be non-negative")
    try:
        validate_quality_thresholds(args)
    except ValueError as error:
        parser.error(str(error))
    try:
        offline = validate_msa_options(args)
    except ValueError as error:
        parser.error(str(error))
    if not all(
        math.isfinite(value)
        for value in (args.alanine_bias_start, args.alanine_bias_end)
    ):
        parser.error("The alanine bias endpoints must be finite")

    try:
        length_min, length_max = parse_binder_length(args.binder_length)
    except ValueError as error:
        parser.error(str(error))
    args.binder_length_range = (
        (length_min, length_max) if length_min is not None else None
    )
    args.binder_length = length_max
    requested_length = args.binder_length
    if args.binder_type in ("dna", "rna"):
        if not args.nampnn_entrypoint and not (
            args.workflow == "hallucination" and args.cycles == 0
        ):
            available = False
            if args.mpnn_native and Path(args.mpnn_native).is_file():
                weights = Path(
                    args.mpnn_native_weights
                    or Path(args.mpnn_native).parent / "mpnn/weights"
                )
                probe = MpnnNativeSession(args.mpnn_native, weights)
                available = (
                    os.access(args.mpnn_native, os.X_OK)
                    and Path(probe.weights).is_file()
                    and Path(probe.weights).stat().st_size > 0
                    and probe.supports("na_mpnn")
                )
            if not available:
                parser.error(
                    "A dna or rna binder needs --nampnn-entrypoint or a built native NAMPNN checkpoint"
                )

        if args.binder_length in (None, 0):
            args.binder_length = 25
    spelled = any(
        [args.target_seq, args.ligand_smiles, args.ligand_ccd, args.nucleic_seq]
    )
    if bool(args.input) == spelled:
        parser.error(
            "Give either --input or a target spelled out with --target-seq/--ligand-*/--nucleic-seq"
        )
    if args.input:
        if requested_length is not None and args.binder_seq:
            parser.error("Give at most one of --binder-length and --binder-seq")
        template = json.loads(args.input.read_text())
        if requested_length is not None or args.binder_seq:
            try:
                resize_binder(
                    template, length=requested_length, sequence=args.binder_seq
                )
            except (ValueError, IndexError, KeyError) as error:
                parser.error(f"Cannot resize the binder of {args.input}: {error}")
    else:
        if bool(args.binder_length) == bool(args.binder_seq):
            parser.error(
                "A spelled-out target needs exactly one of --binder-length or --binder-seq"
            )
        if args.binder_type == "antibody" and not args.binder_seq:
            parser.error(
                "--binder-type antibody starts from a parent antibody sequence: pass "
                "--binder-seq. A --binder-length alone has no framework to keep."
            )
        try:
            template = build_job(
                binder_length=args.binder_length,
                binder_sequence=args.binder_seq,
                targets=args.target_seq,
                ligand_smiles=args.ligand_smiles,
                binder_kind=args.binder_type
                if args.binder_type in ("dna", "rna")
                else "protein",
                ligand_ccd=args.ligand_ccd,
                seed=args.seed,
                nucleic=[(args.nucleic_type, s) for s in args.nucleic_seq],
            )
        except ValueError as error:
            parser.error(str(error))
    try:
        args.hallucination_recipe_settings = configure_recipe(args, template)
    except (IndexError, KeyError, ValueError) as error:
        parser.error(str(error))
    try:
        validate_quality_thresholds(args)
    except ValueError as error:
        parser.error(str(error))
    if args.workflow == "hallucination" and (
        args.hallucination_steps < 0
        or args.hallucination_ligand_masked_steps < 0
        or (
            args.hallucination_preparation_seed is not None
            and args.hallucination_preparation_seed < 0
        )
        or not math.isfinite(args.hallucination_lr)
        or args.hallucination_lr <= 0
        or (
            args.hallucination_soft_start_lr is not None
            and (
                not math.isfinite(args.hallucination_soft_start_lr)
                or args.hallucination_soft_start_lr <= 0
            )
        )
        or (args.hallucination_contacts is not None and args.hallucination_contacts < 1)
    ):
        parser.error(
            "Invalid hallucination step count, preparation seed, learning rate or contact count"
        )
    if args.gumbel_scale is not None and (
        not math.isfinite(args.gumbel_scale) or args.gumbel_scale <= 0
    ):
        parser.error("Gumbel scale must be positive and finite")
    min_cycles = 0 if args.workflow == "hallucination" else 1
    if (
        args.cycles < min_cycles
        or args.mpnn_samples < 1
        or args.generation_recycles < 0
    ):
        parser.error("Invalid cycle, recycle or MPNN sample count")
    if args.mpnn_draws is not None:
        if args.mpnn_draws < args.mpnn_samples:
            parser.error("--mpnn-draws must be at least --mpnn-samples")
        if args.binder_type in ("dna", "rna") and args.mpnn_draws > args.mpnn_samples:
            parser.error("Ranked MPNN sampling requires a protein binder")
    if args.target_template:
        try:
            template = with_target_template(
                template, args.target_template, args.target_template_chain
            )
        except Exception as error:
            parser.error(
                f"Cannot apply --target-template {args.target_template}: {error}"
            )
    # A bond only conditions the design where the gradient worker reads it, which is
    # the hallucination search with a model measured to respond to it. The cycling
    # workflows score through the fold binary, where the same measurement has not
    # been made, so they keep refusing a bonded job rather than folding it linear.
    from proteinhunters.gradients import (
        BONDED_FEATURE,
        CYCLIC_BOND_FEATURE,
        CYCLIC_MODELS,
        CYCLIC_RELPOS_FEATURE,
    )

    # Cyclic conditioning automatically picks the verified closure mechanism for
    # the chosen model(s): wrapped relative positional encoding (relpos) when
    # supported, or covalent N(1)-C(L) bondedAtomPairs for bond-closing models
    # (mol1, esmfold2, esmfold2_fast).
    if args.cyclic:
        if args.binder_type == "antibody":
            parser.error(
                "--cyclic cannot be combined with --binder-type antibody: an antibody "
                "chain is not a cyclic peptide. Use --binder-type protein for a cyclic binder."
            )
        models_used = set([args.model] + (args.cycle_models or []))
        unsupported = models_used - CYCLIC_MODELS
        if unsupported:
            parser.error(
                f"--cyclic is not available for {', '.join(sorted(unsupported))}: neither "
                "wrapped positional encoding nor covalent N-C bond closes the macrocycle. "
                "Qualified models: " + ", ".join(sorted(CYCLIC_MODELS))
            )
        if "protein" not in template["sequences"][0]:
            parser.error("--cyclic applies to a protein binder")
        if models_used <= CYCLIC_RELPOS_FEATURE:
            template["sequences"][0]["protein"]["cyclic"] = True
        elif models_used <= CYCLIC_BOND_FEATURE:
            if args.workflow == "hallucination" and not (models_used <= BONDED_FEATURE):
                parser.error(
                    f"--cyclic with --workflow hallucination is not available for "
                    f"{', '.join(sorted(models_used - BONDED_FEATURE))}: use --workflow cycling "
                    f"or a cyclic-relpos model ({', '.join(sorted(CYCLIC_RELPOS_FEATURE))})."
                )
            binder_len = len(template["sequences"][0]["protein"]["sequence"])
            template["bondedAtomPairs"] = [[["A", 1, "N"], ["A", binder_len, "C"]]]
        else:
            parser.error(
                "Mixed --cycle-models combine relpos-only and bond-only cyclic models; "
                "use models that share either relpos ("
                + ", ".join(sorted(CYCLIC_RELPOS_FEATURE))
                + ") or covalent bond ("
                + ", ".join(sorted(CYCLIC_BOND_FEATURE))
                + ")."
            )

    validate_input(
        template,
        allow_bonded=(
            (args.workflow == "hallucination" and args.model in BONDED_FEATURE)
            or (args.workflow != "hallucination" and args.model in CYCLIC_BOND_FEATURE)
        ),
    )
    try:
        validate_antibody_template_default(args)
    except ValueError as error:
        parser.error(str(error))
    try:
        if (args.motif_residues or args.motif_positions) and not args.motif_structure:
            raise ValueError("Motif selections require --motif-structure")
        if args.motif_structure and not args.motif_residues:
            raise ValueError("--motif-structure requires --motif-residues")
        if args.partial_diffusion_t is not None:
            if not (0.0 < args.partial_diffusion_t <= 1.0):
                raise ValueError(
                    f"--partial-diffusion-t must be in (0, 1], got {args.partial_diffusion_t}"
                )
            if (
                args.partial_diffusion_t < 1.0
                and args.partial_diffusion_structure is None
            ):
                raise ValueError(
                    "--partial-diffusion-t < 1.0 requires --partial-diffusion-structure"
                )
        if args.partial_diffusion_structure is not None and args.model == "esmfold2":
            raise ValueError("ESMFold2 does not support partial diffusion")
        motif = (
            Motif.read(
                args.motif_structure,
                args.motif_chain,
                args.motif_residues,
                args.motif_positions,
                rmsd=args.motif_rmsd_threshold,
                tolerance=args.motif_distance_tolerance,
            )
            if args.motif_structure
            else None
        )
        requirements = Requirements(
            motif,
            tuple(Contact.parse(value) for value in args.contact),
            tuple(Pocket.parse(value) for value in args.pocket),
            args.restraint_weight,
        )
        requirements.validate(template)
        plan = TargetPlan.build(
            template, args.target_objective, args.target_groups, args.interface_distance
        )
        if args.workflow == "hallucination":
            validate_ligand_masking(
                template,
                args.hallucination_ligand_masked_steps,
                w_apo=args.hallucination_w_apo or 0.0,
                requirements=requirements,
                target_plan=plan,
                refresh_features_every=args.hallucination_refresh_features_every,
                model=args.model,
            )
        args.design_spec = (
            {"requirements": requirements.snapshot(), "targets": plan.snapshot()}
            if requirements.active or plan.mode != "joint"
            else None
        )
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        parser.error(str(error))
    if args.binder_type == "antibody":
        if not args.cdr_positions:
            detected, info = detect_cdr_positions(
                template["sequences"][0]["protein"]["sequence"],
                scheme=args.cdr_definition,
            )
            if not detected:
                parser.error(
                    f"Antibody generation requires explicit --cdr-positions ({info})"
                )
            args.cdr_positions = detected
            print(
                f"[generate] ANARCI {info.get('numbering')} numbering, "
                f"{info.get('definition')} CDRs: --cdr-positions {detected} "
                f"({info.get('chain_type')}, {info.get('species')})",
                flush=True,
            )
        try:
            _, fixed = antibody_mask(
                template["sequences"][0]["protein"]["sequence"],
                args.cdr_positions,
                percent=args.cdr_percent_x,
            )
        except ValueError as error:
            parser.error(str(error))
        if len(fixed) == len(template["sequences"][0]["protein"]["sequence"]):
            parser.error("At least one antibody residue must be designable")
        if any(
            position in fixed and fixed[position] != identity
            for position, identity in requirements.fixed.items()
        ):
            parser.error("Motif identity conflicts with the fixed antibody framework")
    elif args.cdr_positions:
        parser.error("--cdr-positions requires --binder-type antibody")
    if (
        args.framework_template_chain or args.framework_template_positions
    ) and not args.framework_template:
        parser.error("Framework template selections require --framework-template")
    if args.framework_template:
        if args.binder_type != "antibody" or normalize_workflow(args.workflow) not in (
            "cycling",
            "gumbel",
        ):
            parser.error(
                "--framework-template currently requires antibody cycling design"
            )
        if args.cycle_template:
            parser.error(
                "--framework-template cannot be combined with --cycle-template, which supplies CDR coordinates"
            )
        protein = template["sequences"][0]["protein"]
        try:
            entry, args.framework_template_info = framework_template(
                args.framework_template,
                protein["sequence"],
                cdr_positions(args.cdr_positions, len(protein["sequence"])),
                chain=args.framework_template_chain,
                positions=(
                    cdr_positions(
                        args.framework_template_positions, len(protein["sequence"])
                    )
                    if args.framework_template_positions
                    else None
                ),
            )
            protein["templates"] = [entry]
        except (OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))
    if args.framework_msa:
        if args.binder_type != "antibody" or normalize_workflow(args.workflow) not in (
            "cycling",
            "gumbel",
        ):
            parser.error("--framework-msa currently requires antibody cycling design")
        protein = template["sequences"][0]["protein"]
        try:
            protected = set(range(len(protein["sequence"]))) - cdr_positions(
                args.cdr_positions, len(protein["sequence"])
            )
            protein["unpairedMsa"] = framework_alignment(
                args.framework_msa.read_text(), protein["sequence"], protected
            )
            args.framework_msa_info = {
                "sha256": hashlib.sha256(protein["unpairedMsa"].encode()).hexdigest(),
                "rows": binder_self_msa_rows(protein),
                "protected_positions": sorted(protected),
                "homolog_cdrs": "gapped; query refreshed for each candidate",
            }
        except (OSError, ValueError) as error:
            parser.error(str(error))
    needed = ("binary", "weights_root", "mpnn_python", "mpnn_entrypoint")
    unset = [name for name in needed if not getattr(args, name)]
    if unset:
        parser.error(unresolved_message(unset))
    targets = template["sequences"][len(binder_strands(template)) :]
    native_weights, abmpnn_fallback = resolve_mpnn_setup(args, targets)
    import subprocess

    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(args.gpu),
            "--query-gpu=uuid",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    if not gpu.startswith("GPU-") or "\n" in gpu:
        parser.error("Expected one physical GPU")
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "campaign").mkdir()
    write(args.output / "configuration.json", vars(args))

    if args.msa_mode != "single":
        from proteinhunters.msa import MSASearch, target_msas

        try:
            search = MSASearch(
                args.msa_search_binary,
                cache=args.msa_cache,
                server=args.msa_server,
                database_id=args.msa_database_id,
                timeout=args.msa_timeout,
                refresh=args.msa_refresh,
                allow_remote=args.msa_mode != "cache-only" and not offline,
            )
            template, msa_records = target_msas(
                template,
                search,
                args.output / "msa",
                force_search=args.msa_mode == "search",
            )
            write(
                args.output / "msa.json",
                {"mode": args.msa_mode, "targets": msa_records},
            )
        except Exception:
            write(
                args.output / "failure.json",
                {"stage": "msa", "error": traceback.format_exc()},
            )
            write(
                args.output / "summary.json",
                {"all_complete": False, "stage": "msa", "accepted": 0},
            )
            raise

    write(args.output / "input.json", template)

    targets = template["sequences"][len(binder_strands(template)) :]
    target_hash = hashlib.sha256(
        json.dumps(targets, sort_keys=True).encode()
    ).hexdigest()
    rows, cycles, accepted = [], [], []
    attempted = 0
    started = time.perf_counter()
    timing = {"startup_policy": args.worker_startup, "design_seconds": []}
    folders, folder = {}, None
    resident_pool = None
    export_error = None
    try:
        setup_started = time.perf_counter()

        wanted = [args.model] + list(getattr(args, "cycle_models", None) or [])
        folders = {}
        for name in dict.fromkeys(wanted):
            binary = args.binary
            if (name in COMPANIONS) != (args.model in COMPANIONS):
                binary = str(
                    Path(args.binary).with_name(
                        "cf-ef2" if name in COMPANIONS else "cf-af3"
                    )
                )
            folders[name] = NativeSession(
                binary,
                args.weights_root,
                name,
                environment=environment,
                exact=args.exact
                or name
                in (args.hallucination_recipe_settings or {}).get(
                    "prediction_exact_models", []
                ),
            )
        folder = folders[args.model]

        redesigner = (
            (args.nampnn_entrypoint or args.mpnn_entrypoint)
            if args.binder_type in ("dna", "rna")
            else args.mpnn_entrypoint
        )
        mpnn = MpnnSession(args.mpnn_python, redesigner, environment=environment)

        native_mpnn = None
        if abmpnn_fallback:
            timing["mpnn_abmpnn_fallback"] = abmpnn_fallback
        if args.cycles > 0 and native_weights is not None:
            startup_blob, _ = native_startup_blob(
                native_weights, startup_blob=MpnnNativeSession.STARTUP_BLOB
            )
            if _nonempty_file(startup_blob):
                native_mpnn = MpnnNativeSession(
                    args.mpnn_native, native_weights, environment=environment
                )
                selected = mpnn_model_type(targets, args.binder_type, args.mpnn_model)
                supported = (
                    native_mpnn.supports("na_mpnn")
                    if selected == "na_mpnn"
                    else native_mpnn.supports(*CHECKPOINTS[selected])
                )
                if supported:
                    native_mpnn.start()
                    timing["mpnn_native_startup_seconds"] = native_mpnn.startup_seconds
                else:
                    native_mpnn.close()
                    native_mpnn = None
                    timing["mpnn_native_unavailable"] = (
                        f"No native checkpoint for {selected}; using resident Torch MPNN"
                    )
            elif args.mpnn_native_weights:
                raise FileNotFoundError(
                    f"Missing native MPNN startup weights: {startup_blob}"
                )
            else:
                timing["mpnn_native_unavailable"] = (
                    "No converted startup checkpoint; using resident Torch MPNN"
                )
        timing["identity_and_construction_seconds"] = (
            time.perf_counter() - setup_started
        )
        with started_workers(
            folder,
            mpnn,
            timing,
            parallel=args.worker_startup == "parallel",
            start_mpnn=native_mpnn is None and args.cycles > 0,
            native_mpnn=native_mpnn,
        ):
            resident_pool = (
                ResidentHallucinationPool(args.output / ".resident-hallucination")
                if getattr(args, "workflow", None) == "hallucination"
                and args.designs > 1
                else None
            )
            args._resident_hallucination_pool = resident_pool
            for index in range(args.designs):
                attempted += 1
                design_started = time.perf_counter()
                design_template = template
                if (
                    args.binder_length_range is not None
                    and args.binder_length_range[0] < args.binder_length_range[1]
                ):
                    lo, hi = args.binder_length_range
                    sampled_length = random.Random(
                        f"{args.seed}:{index}:binder_length"
                    ).randint(lo, hi)
                    design_template = copy.deepcopy(template)
                    resize_binder(design_template, length=sampled_length)
                record, detail, archive = one_design(
                    args,
                    design_template,
                    index,
                    folders,
                    mpnn,
                    native_mpnn=native_mpnn,
                )
                timing["design_seconds"].append(time.perf_counter() - design_started)
                rows.append(record)
                cycles.extend(detail)
                accepted.extend(archive)
                write(args.output / "progress.json", rows)
    except Exception:
        write(args.output / "failure.json", {"error": traceback.format_exc()})
        raise
    finally:
        if resident_pool is not None:
            with contextlib.suppress(Exception):
                resident_pool.close()
        for session in folders.values():
            if session is not folder:
                # One worker refusing to shut down must not strand the others,
                # nor replace the error that brought us into this finally.
                with contextlib.suppress(Exception):
                    session.close()
        complete = len(rows) == args.designs and all(row["complete"] for row in rows)
        exported = []
        if accepted:
            try:
                exported = export_designs(
                    args.output,
                    template,
                    accepted,
                    target_hash,
                    args.model,
                    **({"design_spec": args.design_spec} if args.design_spec else {}),
                    **(
                        {
                            "antibody": {
                                "cdr_positions": args.cdr_positions,
                                "framework_template_info": getattr(
                                    args, "framework_template_info", None
                                ),
                            }
                        }
                        if args.binder_type == "antibody"
                        else {}
                    ),
                )
            except Exception as error:
                export_error = error
                complete = False
                write(
                    args.output / "export_failure.json",
                    {"error": traceback.format_exc()},
                )
        write(
            args.output / "summary.json",
            {
                "workflow": args.workflow,
                "model": args.model,
                "hallucination_recipe": args.hallucination_recipe_settings,
                "designs": rows,
                "attempted_initializations": attempted,
                "requested_designs": args.designs,
                "all_complete": complete,
                "exports_complete": export_error is None,
                "exports": exported,
                "accepted": len(accepted),
                "unique_accepted_sequences": len({r["binder_seq"] for r in accepted}),
                "target_components_unchanged_sha256": target_hash,
                "elapsed_seconds": time.perf_counter() - started,
                "production_enabled": False,
            },
        )

        for filename, records, columns in [
            ("summary_all_runs.csv", rows, None),
            ("high_quality_designs.csv", accepted, MAIN_COLUMNS),
        ]:
            if records:
                write_csv(args.output / "campaign" / filename, records, columns)
        write(
            args.output / "campaign/performance.json",
            {
                "cycles_detail": cycles,
                "backend": "cuda",
                "archived": len(accepted),
                "designs": args.designs,
                "worker_timing": timing,
            },
        )
    if not complete:
        raise RuntimeError(
            "Generation or export failed; partial evidence retained"
        ) from export_error


if __name__ == "__main__":
    main()
