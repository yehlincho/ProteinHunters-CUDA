"""Predict holo/apo structures from exported designs using resident native CUDA."""

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import gemmi
import numpy as np

from proteinhunters import design_scores
from proteinhunters.constraints import Requirements
from proteinhunters.framework_template import framework_template, mask_template_entry
from proteinhunters.gradients import (
    CYCLIC_BOND_FEATURE,
    CYCLIC_RELPOS_FEATURE,
    EF2_FEATURE,
)
from proteinhunters.initialization import cdr_positions
from proteinhunters.job_spec import binder_only_job, binder_strands
from proteinhunters.layout import apply_defaults, unresolved_message
from proteinhunters.metrics import (
    binder_rg,
    design_metric_record,
    interface_pae_scores,
    native_plddt,
)
from proteinhunters.model_catalog import MODELS
from proteinhunters.msa import env_truthy
from proteinhunters.native import NativeSession, sha256
from proteinhunters.objectives import TargetPlan, score_contexts

NATIVE_RECYCLES = {"boltz2": 3, "chai1": 3}

BONDED_READERS = CYCLIC_BOND_FEATURE
DEFAULT_VALIDATOR = "opendde"


def read(path):
    """Read a JSON artefact, transparently handling the `.gz` the dedup step leaves.

    Retaining every cycle export is what makes a design re-scorable by a second assessor
    without regenerating it. The storage pass gzips those exports, which silently broke
    exactly that: `cycle_depth_reassess.py` failed on every job with
    `prediction_input.json` missing, because only the `.gz` was on disk.
    """
    path = Path(path)
    if path.is_file():
        return json.loads(path.read_text())
    packed = path.with_name(path.name + ".gz")
    if packed.is_file():
        import gzip

        with gzip.open(packed, "rt") as handle:
            return json.loads(handle.read())

    return json.loads(path.read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _clean_model_name(value):
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return None


def originating_model(config):
    recipe = config.get("recipe")
    raw = config.get("model")
    if raw is None and isinstance(recipe, dict):
        raw = recipe.get("model")
    return _clean_model_name(raw)


def involved_models(config):
    """Ordered unique list of models that generated, carried forward, or scored a design."""
    models = []
    origin = originating_model(config)
    if origin:
        models.append(origin)
    if "involved_models" in config and config["involved_models"] is not None:
        raw = config["involved_models"]
        if not isinstance(raw, (list, tuple)) or any(
            _clean_model_name(item) is None for item in raw
        ):
            raise ValueError(
                "configuration.json 'involved_models' must be a list of nonempty model names"
            )
        extra = [_clean_model_name(item) for item in raw]
    else:
        extra = []
    for key in ("scoring_model", "assessment_model"):
        val = config.get(key)
        if val is not None:
            name = _clean_model_name(val)
            if name is None:
                raise ValueError(
                    f"configuration.json {key!r} must be a nonempty model name"
                )
            extra.append(name)
    for name in extra:
        if name not in models:
            models.append(name)
    return models


def select_validation_model(designs, model, role):
    """Pick a model for the whole invocation unless the user named one."""
    if model is not None:
        return "openbind0" if model == "openfold3" else model
    if role != "self":
        return DEFAULT_VALIDATOR
    origins = {
        originating_model(read(design / "configuration.json")) for design in designs
    }
    if not origins or None in origins:
        raise ValueError("Every export must identify its originating model")
    if len(origins) != 1:
        raise ValueError("Run self-refolds separately for each originating model")
    return origins.pop()


def check_design(design, model, role):
    job = read(design / "prediction_input.json")
    config = read(design / "configuration.json")

    strands = binder_strands(job)
    entity = job["sequences"][0]
    kind = next(iter(entity))
    targets = job["sequences"][len(strands) :]
    if (
        kind not in ("protein", "dna", "rna")
        or entity[kind].get("id") != "A"
        or not targets
    ):
        raise ValueError(
            "Expected binder chain A (protein, dna or rna) "
            "followed by target components"
        )
    sequence = (design / "generated.fasta").read_text().splitlines()[1]
    if sequence != entity[kind]["sequence"]:
        raise ValueError("Generated sequence and saved input differ")
    if config.get("design_spec"):
        spec = config["design_spec"]
        requirements = Requirements.from_snapshot(spec["requirements"])
        requirements.validate(job)
        TargetPlan.from_snapshot(spec["targets"], job)
        if any(
            sequence[position] != identity
            for position, identity in requirements.fixed.items()
        ):
            raise ValueError("Exported sequence changed a protected motif residue")
    target_hash = hashlib.sha256(
        json.dumps(targets, sort_keys=True).encode()
    ).hexdigest()
    if target_hash != config["target_components_unchanged_sha256"]:
        raise ValueError("Saved target components changed")
    origin = originating_model(config)
    if not origin:
        raise ValueError("Every export must identify its originating model")
    involved = involved_models(config)
    actual_role = "self" if model in involved else "independent"
    if role != "auto" and role != actual_role:
        source_desc = (
            f"{origin} (involved models: {', '.join(involved)})"
            if len(involved) > 1
            else origin
        )
        raise ValueError(
            f"{model} cannot perform {role} validation for a design from {source_desc}. "
            "Use --role auto for this model or choose a model that matches the requested role."
        )
    if job.get("bondedAtomPairs") and model not in BONDED_READERS:
        raise ValueError(
            f"{model!r} does not read a polymer-polymer bond: the macrocycle would "
            "be folded open while the job declared it closed. Qualified models: "
            + ", ".join(sorted(BONDED_READERS))
        )
    cyclic_relpos = entity[kind].get("cyclic", False)
    if (
        (cyclic_relpos or config.get("cyclic"))
        and not job.get("bondedAtomPairs")
        and model not in CYCLIC_RELPOS_FEATURE
    ):
        raise ValueError(
            f"{model!r} does not support wrapped cyclic positional encoding. "
            "Qualified models: " + ", ".join(sorted(CYCLIC_RELPOS_FEATURE))
        )
    validation = {
        "originating_model": origin,
        "involved_models": involved,
        "prediction_model": model,
        "role": actual_role,
        "post_redesign": False,
    }
    if config.get("protected_redesign_record"):
        path = Path(config["protected_redesign_record"])
        if sha256(path) != config["protected_redesign_sha256"]:
            raise ValueError("Protected redesign record changed")
        record = read(path)
        if sequence not in {r["sequence"] for r in record["retained"]}:
            raise ValueError("Sequence is not a retained protected redesign")
        for position, identity in record["protected_identities"].items():
            index = int(position) - 1
            if not 0 <= index < len(sequence) or sequence[index] != identity:
                raise ValueError("Protected residue identity changed")
        validation.update(
            post_redesign=True,
            protected_identities_verified=True,
            protected_redesign_record=str(path),
        )
    if (
        config.get("source_campaign_summary_sha256")
        and sha256(config["source_campaign_summary"])
        != config["source_campaign_summary_sha256"]
    ):
        raise ValueError("Originating generation summary changed")
    return job, config, sequence, target_hash, validation


def prepare_antibody_validation(job, config, args, *, template_free=False):
    """Apply the antibody validation policy without changing target evidence or sequence."""
    metadata = config.get("antibody") or {}
    binder_type = (
        args.binder_type
        or config.get("binder_type")
        or config.get("recipe", {}).get("binder_type")
    )
    antibody = binder_type == "antibody" or bool(metadata)
    requested = (
        args.framework_template
        or args.no_framework_template
        or args.cdr_positions
        or args.framework_template_chain
        or args.framework_template_positions
        or args.template_free_check
    )
    if not antibody:
        if requested:
            raise ValueError(
                "Antibody template validation options require an antibody and an all-atom validator model"
            )
        return job, {}
    if args.model in EF2_FEATURE:
        if requested:
            raise ValueError(
                "Antibody template validation options require an antibody and an all-atom validator model"
            )
        if "protein" not in job["sequences"][0]:
            raise ValueError("Antibody validation requires protein binder chain A")
        result = copy.deepcopy(job)
        protein = result["sequences"][0]["protein"]
        protein["unpairedMsa"] = ""
        protein["pairedMsa"] = ""
        protein.pop("unpairedMsaPath", None)
        protein.pop("pairedMsaPath", None)
        protein["templates"] = []
        return result, {
            "antibody_msa": "single_sequence",
            "antibody_conditioning": "single_sequence_only",
            "template_free_secondary": False,
        }
    if "protein" not in job["sequences"][0]:
        raise ValueError("Antibody validation requires protein binder chain A")
    result = copy.deepcopy(job)
    protein = result["sequences"][0]["protein"]
    protein["unpairedMsa"] = ""
    protein["pairedMsa"] = ""
    protein.pop("unpairedMsaPath", None)
    protein.pop("pairedMsaPath", None)
    info = {"antibody_msa": "single_sequence", "template_free_secondary": template_free}
    if args.no_framework_template or template_free:
        protein["templates"] = []
        return result, {**info, "antibody_conditioning": "single_sequence_only"}
    specification = (
        args.cdr_positions
        or metadata.get("cdr_positions")
        or config.get("cdr_positions")
    )
    if not specification:
        raise ValueError(
            "Antibody validation needs saved CDR positions or --cdr-positions"
        )
    cdrs = cdr_positions(specification, len(protein["sequence"]))
    if args.framework_template:
        entry, source = framework_template(
            args.framework_template,
            protein["sequence"],
            cdrs,
            chain=args.framework_template_chain,
            positions=(
                cdr_positions(
                    args.framework_template_positions, len(protein["sequence"])
                )
                if args.framework_template_positions
                else None
            ),
        )
    else:
        source = metadata.get("framework_template_info") or config.get(
            "framework_template_info"
        )
        entries = protein.get("templates") or []
        if not source or len(entries) != 1:
            raise ValueError(
                "Antibody validation requires a known framework template. "
                "Supply --framework-template parent.pdb, or explicitly use --no-framework-template."
            )
        if (
            hashlib.sha256(entries[0]["mmcif"].encode()).hexdigest()
            != source["masked_mmcif_sha256"]
        ):
            raise ValueError("Saved framework template differs from its provenance")
        if entries[0]["queryIndices"] != source.get("query_indices") or entries[0][
            "templateIndices"
        ] != list(range(len(entries[0]["queryIndices"]))):
            raise ValueError(
                "Saved framework residue mapping differs from its provenance"
            )
        entry = mask_template_entry(entries[0], protein["sequence"], cdrs)
    protein["templates"] = [entry]
    return result, {
        **info,
        "antibody_conditioning": "single_sequence_framework_template",
        "framework_template": source,
        "validation_template_sha256": hashlib.sha256(
            entry["mmcif"].encode()
        ).hexdigest(),
        "cdr_positions": specification,
    }


def validate_msa_options(args):
    """Fail closed on contradictory target MSA / offline flags for validation."""
    offline = bool(
        getattr(args, "offline", False) or env_truthy("PROTEINHUNTERS_OFFLINE")
    )
    msa_mode = getattr(args, "msa_mode", "saved")
    msa_refresh = bool(getattr(args, "msa_refresh", False))
    if offline and msa_mode == "search":
        raise ValueError(
            "--offline (or PROTEINHUNTERS_OFFLINE=1) cannot be combined with --msa-mode search"
        )
    if (msa_mode == "cache-only" or offline) and msa_refresh:
        raise ValueError(
            "--msa-refresh cannot be combined with --msa-mode cache-only or --offline"
        )
    if msa_mode in ("saved", "single") and msa_refresh:
        raise ValueError("--msa-refresh requires --msa-mode auto or search")
    return offline


def prepare_target_msa_validation(job, args, output):
    """Apply the requested target MSA policy to a validated in-memory job."""
    msa_mode = getattr(args, "msa_mode", "saved")
    if msa_mode == "saved":
        return job, {"target_msa_mode": "saved"}
    if msa_mode == "single":
        result = copy.deepcopy(job)
        for entity in result["sequences"][len(binder_strands(result)) :]:
            protein = entity.get("protein")
            if protein is None:
                continue
            protein["unpairedMsa"] = ""
            protein["pairedMsa"] = ""
            protein.pop("unpairedMsaPath", None)
            protein.pop("pairedMsaPath", None)
        return result, {"target_msa_mode": "single"}
    offline = validate_msa_options(args)
    from proteinhunters.msa import MSASearch, target_msas

    search = MSASearch(
        getattr(args, "msa_search_binary", None),
        cache=getattr(args, "msa_cache", None),
        server=getattr(args, "msa_server", "https://api.colabfold.com"),
        database_id=getattr(args, "msa_database_id", "colabfold-current"),
        timeout=getattr(args, "msa_timeout", 1200),
        refresh=bool(getattr(args, "msa_refresh", False)),
        allow_remote=msa_mode != "cache-only" and not offline,
    )
    updated, records = target_msas(
        job,
        search,
        Path(output) / "msa",
        force_search=msa_mode == "search",
    )
    return updated, {"target_msa_mode": msa_mode, "target_msas": records}


def publish_fold(result, output, name, *, retention="standard"):
    source = result["structure"]
    destination = output / f"{name}.cif"
    if retention not in ("standard", "debug"):
        raise ValueError("Unknown retention policy")
    summary, full = result["summary"], result["confidence"]
    metrics = {
        key: summary.get(key)
        for key in ("ptm", "iptm", "ranking_score", "fraction_disordered", "has_clash")
    }
    metrics.update(native_plddt(source, full))
    _pae = np.asarray(full["pae"])
    metrics.update(interface_pae_scores(_pae, full["token_chain_ids"], "A"))

    metrics.update(design_scores.pae_scores(_pae, full["token_chain_ids"], "A"))

    _per_target = design_scores.per_target_pae(_pae, full["token_chain_ids"], "A")
    if len(_per_target) > 1:
        metrics["per_target_pae"] = _per_target
        _chain, _worst = design_scores.weakest_target(_per_target)
        metrics["weakest_target_chain"] = _chain
        metrics["weakest_target_i_pae"] = _worst

    # Structure-derived scores need a readable model and, for DSSP, an optional
    # dependency. Their absence leaves the other metrics intact rather than
    # failing the whole record.
    with contextlib.suppress(Exception):
        metrics.update(design_scores.structure_scores(source, "A"))
        metrics.update(design_scores.secondary_structure(source, "A"))

    for key, value in design_scores.plddt_scores(
        full.get("atom_plddts", []), full.get("atom_chain_ids", []), "A"
    ).items():
        current = metrics.get(key)
        if current is None or (isinstance(current, float) and math.isnan(current)):
            metrics[key] = value
    pair = np.asarray(summary.get("chain_pair_iptm", []))
    if pair.ndim == 2 and pair.shape[0] > 1:
        metrics["per_target_confidence"] = design_scores.chain_pair_scores(
            {**summary, "chain_ids": full["token_chain_ids"]}
        )
        metrics["iptm_global"] = metrics["iptm"]
        metrics["iptm"] = float(np.max(pair[0, 1:]))

    if Path(source).suffix.lower() == ".pdb":
        structure = gemmi.read_structure(str(source))
        structure.make_mmcif_document().write_file(str(destination))
        result["provenance"]["published_structure"] = str(destination.resolve())
        result["provenance"]["published_structure_sha256"] = sha256(destination)
        result["provenance"]["structure_conversion"] = "pdb-to-mmcif"
        write(Path(source).parent / "native.json", result["provenance"])
        if retention == "standard":
            Path(source).unlink()
            result["structure"] = destination
    elif retention == "debug":
        shutil.copyfile(source, destination)
    else:
        Path(source).rename(destination)
        result["structure"] = destination
        result["provenance"]["published_structure"] = str(destination.resolve())
        write(Path(source).parent / "native.json", result["provenance"])
    return destination, metrics


def fold_target_contexts(
    worker, job, sequence, output, *, plan, requirements, seed, recycles, retention
):
    """Independently refold every saved target context without design restraints."""
    native_results = {}

    def refold_context(worker, context, sequence, directory):
        directory.mkdir(parents=True, exist_ok=True)
        result = worker.predict(
            json.dumps(context, allow_nan=False).encode(),
            directory / "native-holo",
            seed=seed,
            recycles=recycles,
            steps=200,
            samples=1,
        )
        path, scores = publish_fold(result, directory, "holo", retention=retention)
        native_results[str(path)] = (result, scores)
        return {
            "cif": str(path),
            "iptm": scores["iptm"],
            "ipsae": scores["ipsae"],
            "plddt": scores["plddt"],
            "per_target_confidence": scores.get("per_target_confidence", {}),
            "seconds": result["provenance"]["client_seconds"],
        }

    combined = score_contexts(
        refold_context,
        worker,
        job,
        sequence,
        output,
        plan=plan,
        requirements=requirements,
    )
    result, metrics = native_results[combined["cif"]]
    return combined, result, metrics


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    validation = parser.add_argument_group(
        "validation and output",
        "Select exported design directories, validator model and output location",
    )
    validation.add_argument(
        "--design",
        action="append",
        type=Path,
        required=True,
        help="exported design directory (e.g. runs/.../exports/design-000); repeatable",
    )
    validation.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new output directory for validation structures and metrics",
    )
    validation.add_argument(
        "--model",
        help="Override the validation model (default: opendde). "
        "Choose any supported open validator such as opendde, openfold3 (Apache 2.0), "
        "boltz2 (MIT), rosettafold3, chai1, intellifold2, mol1, or esmfold2 (protein-only). "
        "Pass a comma-separated list (e.g. opendde,boltz2,rosettafold3) or use --models to "
        "run 2 or more validators and write a consensus summary.",
    )
    validation.add_argument(
        "--models",
        help="Comma-separated list of 2 or more validation models (e.g. "
        "opendde,boltz2,rosettafold3,intellifold2) to run sequentially into per-validator "
        "subdirectories and aggregate into a unified consensus summary.json.",
    )
    validation.add_argument(
        "--role",
        choices=("auto", "self", "independent"),
        default="auto",
        help="Auto labels each result as self if the validator appears in the design's "
        "recorded model lineage, otherwise independent (default). Self selects the "
        "originating model when --model is omitted, or accepts any involved model when "
        "named explicitly. Independent requires a model outside the recorded lineage.",
    )
    validation.add_argument(
        "--seed",
        type=int,
        default=0,
        help="random seed for holo and apo structure predictions (default 0)",
    )
    validation.add_argument(
        "--recycles",
        type=int,
        help="number of trunk recycles (defaults to model setting: 3 for boltz2/chai1, 10 otherwise)",
    )
    validation.add_argument(
        "--exact",
        action="store_true",
        help="score in fp32 (--exact) instead of the binary default, which "
        "is FAST mixed precision for both cf-af3 and cf-ef2",
    )

    antibody = parser.add_argument_group(
        "antibody validation",
        "Framework template and CDR overrides for antibody validation",
    )
    antibody.add_argument(
        "--binder-type",
        choices=("protein", "antibody", "dna", "rna"),
        help="Override missing binder metadata in older exports",
    )
    antibody.add_argument(
        "--framework-template",
        type=Path,
        help="Parent framework for antibody validation; saved framework is reused by default, CDR atoms are excluded",
    )
    antibody.add_argument(
        "--framework-template-chain",
        help="Protein chain in --framework-template when the file has multiple protein chains",
    )
    antibody.add_argument(
        "--framework-template-positions",
        help="Optional 1-based query ranges to template, with CDRs always excluded",
    )
    antibody.add_argument(
        "--cdr-positions", help="1-based CDR ranges, overriding saved antibody metadata"
    )
    antibody.add_argument(
        "--no-framework-template",
        action="store_true",
        help="Explicit antibody single-sequence-only validation",
    )
    antibody.add_argument(
        "--template-free-check",
        action="store_true",
        help="Also refold each antibody finalist without its framework template, using the same validator worker and seed",
    )

    alignment = parser.add_argument_group(
        "target MSAs",
        "Control target MSA reuse, single-sequence stripping, or cache/search lookup during validation",
    )
    alignment.add_argument(
        "--msa-mode",
        choices=("saved", "auto", "cache-only", "search", "single"),
        default="saved",
        help="saved (default) reuses target MSAs from prediction_input.json unchanged; "
        "single strips target MSAs for single-sequence validation; "
        "auto keeps inline target MSAs and fetches missing ones from cache or remote search unless --offline is set; "
        "cache-only requires cached or inline target MSAs; "
        "search replaces target unpaired MSAs",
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

    runtime = parser.add_argument_group(
        "runtime and paths",
        "Artifact retention, batching and worker path overrides",
    )
    runtime.add_argument(
        "--retention",
        choices=("standard", "debug"),
        default="standard",
        help="Standard skips redundant artifacts; debug retains diagnostic copies",
    )
    runtime.add_argument(
        "--bucket",
        type=int,
        default=256,
        help="padding bucket recorded in prediction metadata (default 256)",
    )
    runtime.add_argument(
        "--backend",
        choices=("cuda",),
        default="cuda",
        help="native execution backend (default cuda)",
    )
    runtime.add_argument(
        "--binary",
        default=os.environ.get("PROTEINHUNTERS_CUDA_BINARY"),
        help="path to cf-af3 or cf-ef2 structure-prediction binary",
    )
    runtime.add_argument(
        "--weights-root",
        default=os.environ.get("PROTEINHUNTERS_CUDA_WEIGHTS_ROOT"),
        help="directory containing downloaded structure model weights",
    )
    return parser


def _read_summary_dict(path):
    if not path.is_file():
        return None
    with contextlib.suppress(OSError, ValueError, json.JSONDecodeError):
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            return data
    return None


def _sanitize_json_value(value):
    """Replace non-finite floats so strict allow_nan=False writes never crash."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value), True
    if isinstance(value, dict):
        sanitized = {}
        had_nonfinite = False
        for key, item in value.items():
            clean_item, nonfinite = _sanitize_json_value(item)
            sanitized[key] = clean_item
            had_nonfinite = had_nonfinite or nonfinite
        return sanitized, had_nonfinite
    if isinstance(value, (list, tuple)):
        sanitized = []
        had_nonfinite = False
        for item in value:
            clean_item, nonfinite = _sanitize_json_value(item)
            sanitized.append(clean_item)
            had_nonfinite = had_nonfinite or nonfinite
        return sanitized, had_nonfinite
    return value, False


def _parse_unit_score(value):
    if isinstance(value, bool):
        raise ValueError(f"expected float in [0, 1], got bool {value!r}")
    score = float(value)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"expected finite score in [0, 1], got {value!r}")
    return score


def parse_validation_models(model_arg, models_arg):
    """Parse --model / --models into an ordered, deduplicated list of validator names."""
    if model_arg and models_arg:
        raise ValueError("Specify either --model or --models, not both")
    raw = models_arg if models_arg is not None else model_arg
    if not raw:
        return []
    parts = [part.strip() for part in str(raw).split(",") if part.strip()]
    seen = []
    aliased = []
    duplicates = []
    for part in parts:
        resolved = "openbind0" if part == "openfold3" else part
        if resolved != part:
            aliased.append(f"{part}->{resolved}")
        if resolved in seen:
            duplicates.append(part)
        else:
            seen.append(resolved)
    if duplicates or (len(parts) > 1 and aliased):
        details = []
        if aliased:
            details.append("aliased " + ", ".join(aliased))
        if duplicates:
            details.append("deduplicated " + ", ".join(duplicates))
        print(
            f"[predict] Warning: validator list {','.join(parts)!r} resolved to "
            f"{', '.join(seen)} ({'; '.join(details)}).",
            file=sys.stderr,
            flush=True,
        )
    return seen


def _run_multi_validator(args, models):
    """Run N >= 2 validators sequentially and write a consensus summary.json."""
    unknown = [m for m in models if m not in MODELS]
    if unknown:
        raise ValueError(
            "unknown validation model(s): "
            + ", ".join(unknown)
            + ". Available models: "
            + ", ".join(sorted(MODELS))
        )
    if (
        args.binary
        and any(m in EF2_FEATURE for m in models)
        and any(m not in EF2_FEATURE for m in models)
    ):
        print(
            f"[predict] Warning: --binary {args.binary} applies to every child "
            f"validator ({', '.join(models)}), which mixes ESMFold2 and AF3-family "
            "models; omit --binary to let each validator resolve its default binary.",
            file=sys.stderr,
            flush=True,
        )
    args.output.mkdir(parents=True, exist_ok=False)
    per_validator = {}
    all_complete = True
    for model_name in models:
        sub_out = args.output / model_name
        sub_argv = []
        for d in args.design:
            sub_argv.extend(["--design", str(d)])
        sub_argv.extend(
            [
                "--output",
                str(sub_out),
                "--model",
                model_name,
                "--role",
                args.role,
                "--seed",
                str(args.seed),
                "--retention",
                args.retention,
                "--bucket",
                str(args.bucket),
            ]
        )
        if args.recycles is not None:
            sub_argv.extend(["--recycles", str(args.recycles)])
        if args.exact:
            sub_argv.append("--exact")
        if args.binder_type:
            sub_argv.extend(["--binder-type", args.binder_type])
        if args.framework_template:
            sub_argv.extend(["--framework-template", str(args.framework_template)])
        if args.framework_template_chain:
            sub_argv.extend(
                ["--framework-template-chain", args.framework_template_chain]
            )
        if args.framework_template_positions:
            sub_argv.extend(
                ["--framework-template-positions", args.framework_template_positions]
            )
        if args.cdr_positions:
            sub_argv.extend(["--cdr-positions", args.cdr_positions])
        if args.no_framework_template:
            sub_argv.append("--no-framework-template")
        if args.template_free_check:
            sub_argv.append("--template-free-check")
        if getattr(args, "msa_mode", "saved") != "saved":
            sub_argv.extend(["--msa-mode", args.msa_mode])
        if getattr(args, "offline", False):
            sub_argv.append("--offline")
        if getattr(args, "msa_search_binary", None):
            sub_argv.extend(["--msa-search-binary", str(args.msa_search_binary)])
        if getattr(args, "msa_server", None):
            sub_argv.extend(["--msa-server", str(args.msa_server)])
        if getattr(args, "msa_database_id", None):
            sub_argv.extend(["--msa-database-id", str(args.msa_database_id)])
        if getattr(args, "msa_cache", None) is None:
            sub_argv.append("--no-msa-cache")
        else:
            sub_argv.extend(["--msa-cache", str(args.msa_cache)])
        if getattr(args, "msa_refresh", False):
            sub_argv.append("--msa-refresh")
        if getattr(args, "msa_timeout", None) is not None:
            sub_argv.extend(["--msa-timeout", str(args.msa_timeout)])
        if args.binary:
            sub_argv.extend(["--binary", str(args.binary)])
        if args.weights_root:
            sub_argv.extend(["--weights-root", str(args.weights_root)])
        child_error = None
        try:
            main(sub_argv)
        except SystemExit as exc:
            if exc.code not in (None, 0):
                child_error = f"Validator exited with code {exc.code}"
        except Exception as exc:  # noqa: BLE001
            child_error = str(exc)

        loaded = _read_summary_dict(sub_out / "summary.json")
        if loaded is not None:
            sub_summary, had_nonfinite = _sanitize_json_value(loaded)
            issues = []
            if child_error is not None:
                issues.append(child_error)
            if had_nonfinite:
                issues.append("Validator summary.json contained non-finite values")
            raw_complete = sub_summary.get("all_complete")
            if type(raw_complete) is not bool:
                issues.append(
                    f"Validator summary.json all_complete must be bool, got {raw_complete!r}"
                )
            raw_rows = sub_summary.get("rows")
            if not isinstance(raw_rows, list) or not all(
                isinstance(r, dict) for r in raw_rows
            ):
                issues.append("Validator summary.json rows must be a list of objects")
                sub_summary["rows"] = (
                    [r for r in raw_rows if isinstance(r, dict)]
                    if isinstance(raw_rows, list)
                    else []
                )
            else:
                valid_rows = []
                bad_rows = False
                for r in raw_rows:
                    tf_flag = r.get("template_free_secondary")
                    if (
                        isinstance(r.get("source"), str)
                        and type(r.get("complete")) is bool
                        and (tf_flag is None or type(tf_flag) is bool)
                    ):
                        valid_rows.append(r)
                    else:
                        bad_rows = True
                if bad_rows:
                    issues.append(
                        "Validator summary.json contains malformed row fields"
                    )
                if raw_complete is True:
                    completed_primary = {
                        r["source"]
                        for r in valid_rows
                        if r["complete"] is True
                        and not r.get("template_free_secondary")
                    }
                    missing_designs = [
                        str(d) for d in args.design if str(d) not in completed_primary
                    ]
                    if missing_designs:
                        issues.append(
                            "Validator summary.json missing completed primary row(s): "
                            + ", ".join(missing_designs)
                        )
            if issues:
                all_complete = False
                sub_summary["all_complete"] = False
                sub_summary["error"] = "; ".join(issues)
        else:
            all_complete = False
            sub_summary = {
                "all_complete": False,
                "error": child_error
                or "Validator completed without writing a readable summary.json",
                "rows": [],
            }
        per_validator[model_name] = sub_summary
        if sub_summary.get("all_complete") is not True:
            all_complete = False

    # Build per-design consensus table across all validators
    consensus = []
    metric_errors = []
    for design in args.design:
        key = str(design)
        iptms = {}
        plddts = {}
        for model_name in models:
            rows = per_validator[model_name].get("rows")
            if not isinstance(rows, list):
                continue
            for row in rows:
                tf_flag = row.get("template_free_secondary")
                if not (
                    isinstance(row, dict)
                    and isinstance(row.get("source"), str)
                    and row["source"] == key
                    and row.get("complete") is True
                    and (tf_flag is None or tf_flag is False)
                ):
                    continue
                raw_metrics = row.get("metrics")
                if not raw_metrics:
                    all_complete = False
                    metric_errors.append(
                        {
                            "validator": model_name,
                            "source": key,
                            "field": "metrics",
                            "error": "completed row missing metrics path",
                        }
                    )
                    continue
                try:
                    md = json.loads(Path(raw_metrics).read_text())
                    if not isinstance(md, dict) or not md:
                        raise ValueError("metrics.json must be a non-empty JSON object")
                except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                    all_complete = False
                    metric_errors.append(
                        {
                            "validator": model_name,
                            "source": key,
                            "field": "metrics",
                            "error": str(exc),
                        }
                    )
                    continue
                for field, target in (("iptm", iptms), ("binder_plddt", plddts)):
                    if md.get(field) is None:
                        continue
                    try:
                        target[model_name] = _parse_unit_score(md[field])
                    except (OverflowError, ValueError, TypeError) as exc:
                        all_complete = False
                        metric_errors.append(
                            {
                                "validator": model_name,
                                "source": key,
                                "field": field,
                                "error": str(exc),
                            }
                        )
        consensus.append(
            {
                "source": key,
                "validators_completed": len(iptms),
                "validators_total": len(models),
                "quorum_complete": len(iptms) == len(models),
                "per_model_iptm": iptms,
                "mean_iptm": (sum(iptms.values()) / len(iptms)) if iptms else None,
                "min_iptm": min(iptms.values()) if iptms else None,
                "mean_binder_plddt": (
                    (sum(plddts.values()) / len(plddts)) if plddts else None
                ),
            }
        )
    summary_payload = {
        "validators": models,
        "per_validator": per_validator,
        "consensus": consensus,
        "all_complete": all_complete,
    }
    if metric_errors:
        summary_payload["metric_errors"] = metric_errors
    write(args.output / "summary.json", summary_payload)
    if not all_complete:
        raise RuntimeError(
            "One or more multi-validator predictions failed; partial evidence retained"
        )


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.no_framework_template and (
        args.framework_template or args.template_free_check
    ):
        parser.error(
            "--no-framework-template conflicts with --framework-template and --template-free-check"
        )
    if (
        args.framework_template_chain or args.framework_template_positions
    ) and not args.framework_template:
        parser.error("Framework template selections require --framework-template")
    try:
        validate_msa_options(args)
    except ValueError as error:
        parser.error(str(error))
    try:
        requested = parse_validation_models(args.model, getattr(args, "models", None))
    except ValueError as error:
        parser.error(str(error))
    if len(requested) > 1:
        try:
            _run_multi_validator(args, requested)
        except ValueError as error:
            parser.error(str(error))
        return
    if len(requested) == 1:
        args.model = requested[0]
    try:
        args.model = select_validation_model(args.design, args.model, args.role)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.model not in MODELS:
        parser.error(
            f"unknown --model {args.model!r}. Available models: "
            + ", ".join(sorted(MODELS))
        )
    apply_defaults(args)
    unset = [name for name in ("binary", "weights_root") if not getattr(args, name)]
    if unset:
        parser.error(unresolved_message(unset))
    if args.bucket < 1:
        parser.error("Bucket must be positive")

    recycles = (
        args.recycles
        if args.recycles is not None
        else NATIVE_RECYCLES.get(args.model, 10)
    )
    if recycles < 0 or args.seed < 0:
        parser.error("Seed and recycles must be nonnegative")
    args.output.mkdir(parents=True, exist_ok=False)
    write(
        args.output / "invocation.json",
        {
            k: str(v)
            if isinstance(v, Path)
            else [str(p) for p in v]
            if isinstance(v, list)
            else v
            for k, v in vars(args).items()
        },
    )
    rows = []
    started = time.perf_counter()
    try:
        with NativeSession(
            args.binary, args.weights_root, args.model, exact=args.exact
        ) as worker:
            setup = time.perf_counter() - started
            tasks = [
                (i, design, secondary)
                for i, design in enumerate(args.design)
                for secondary in (
                    [False, True] if args.template_free_check else [False]
                )
            ]
            for i, design, secondary in tasks:
                output = args.output / f"design-{i:03d}"
                if secondary:
                    output = output / "template-free"
                output.mkdir(parents=True, exist_ok=True)
                try:
                    job, config, sequence, target_hash, validation = check_design(
                        design, args.model, args.role
                    )
                    job, conditioning = prepare_antibody_validation(
                        job, config, args, template_free=secondary
                    )
                    job, msa_info = prepare_target_msa_validation(job, args, output)
                    conditioning.update(msa_info)
                    validation.update(conditioning)
                    write(output / "validation_input.json", job)
                    write(output / "validation_conditioning.json", conditioning)
                    context_scores = None
                    if config.get("design_spec"):
                        spec = config["design_spec"]
                        requirements = Requirements.from_snapshot(spec["requirements"])
                        plan = TargetPlan.from_snapshot(spec["targets"], job)
                        combined, holo, original_metrics = fold_target_contexts(
                            worker,
                            job,
                            sequence,
                            output / "contexts",
                            plan=plan,
                            requirements=requirements,
                            seed=args.seed,
                            recycles=recycles,
                            retention=args.retention,
                        )
                        holo_path = Path(combined["cif"])
                        holo_metrics = {
                            **original_metrics,
                            "iptm": combined["iptm"],
                            "ipsae": combined["ipsae"],
                            "plddt": combined["plddt"],
                        }
                        context_scores = combined["context_scores"]
                        write(output / "contexts.json", context_scores)
                        validation.update(
                            target_objective=plan.mode,
                            all_target_contexts_refolded=True,
                            requirements_passed=combined["requirements_passed"],
                        )
                    else:
                        holo = worker.predict(
                            json.dumps(job, allow_nan=False).encode(),
                            output / "native-holo",
                            seed=args.seed,
                            recycles=recycles,
                            steps=200,
                            samples=1,
                        )
                        holo_path, holo_metrics = publish_fold(
                            holo, output, "holo", retention=args.retention
                        )
                    if args.retention == "debug":
                        np.savez(
                            output / "confidence_arrays.npz",
                            pae=holo["confidence"]["pae"],
                            token_chain_ids=holo["confidence"]["token_chain_ids"],
                        )
                    write(
                        output / "holo_complete.json",
                        {
                            "structure": str(holo_path),
                            "seconds": holo["provenance"]["client_seconds"],
                            "source": str(design),
                            "target_components_sha256": target_hash,
                        },
                    )
                    apo_job = binder_only_job(job)
                    apo_raw = (
                        json.dumps(apo_job, indent=2, allow_nan=False) + "\n"
                    ).encode()
                    if args.retention == "debug":
                        (output / "apo_input.json").write_bytes(apo_raw)
                    apo = worker.predict(
                        apo_raw,
                        output / "native-apo",
                        seed=args.seed,
                        recycles=recycles,
                        steps=200,
                        samples=1,
                    )
                    apo_path, apo_metrics = publish_fold(
                        apo, output, "apo", retention=args.retention
                    )
                    metrics = design_metric_record(
                        holo_metrics,
                        holo=holo_path,
                        apo=apo_path,
                        apo_metrics=apo_metrics,
                        validation=validation,
                        stage_seconds={
                            "setup": setup,
                            "prediction": holo["provenance"]["client_seconds"],
                            "apo": apo["provenance"]["client_seconds"],
                        },
                    )
                    metrics.update(
                        source=str(design),
                        sequence=sequence,
                        target_components_sha256=target_hash,
                        radius_of_gyration=binder_rg(holo_path, sequence=sequence),
                        holo=str(holo_path),
                        apo=str(apo_path),
                        seed=args.seed,
                        prediction_model=args.model,
                        backend="cuda",
                        recycles=recycles,
                        bucket=args.bucket,
                        native_padding=False,
                        prediction_profile=holo["provenance"],
                        apo_profile=apo["provenance"],
                        independent_validation_complete=validation["role"]
                        == "independent",
                        **(
                            {
                                "context_scores": context_scores,
                                "requirements_passed": combined["requirements_passed"],
                                "target_objective": combined["target_objective"],
                            }
                            if context_scores is not None
                            else {}
                        ),
                    )
                    for key in (
                        "run_id",
                        "selected_by_public_threshold",
                        "generation_selection_failure",
                        "source_export_summary",
                        "source_attempted_initializations",
                        "source_campaign",
                        "source_campaign_summary",
                        "source_campaign_summary_sha256",
                    ):
                        if key in config:
                            metrics[key] = config[key]
                    write(output / "metrics.json", metrics)
                    rows.append(
                        {
                            "source": str(design),
                            "complete": True,
                            "metrics": str(output / "metrics.json"),
                            "template_free_secondary": secondary,
                        }
                    )
                except Exception:  # noqa: BLE001 -- Preserve every per-design failure in the denominator.
                    failure = {
                        "source": str(design),
                        "complete": False,
                        "error": traceback.format_exc(),
                        "template_free_secondary": secondary,
                    }
                    write(output / "failure.json", failure)
                    rows.append(failure)
                write(args.output / "progress.json", rows)
    except Exception:
        write(args.output / "failure.json", {"error": traceback.format_exc()})
        raise
    finally:
        complete = len(rows) == len(args.design) * (
            2 if args.template_free_check else 1
        ) and all(row["complete"] for row in rows)
        write(
            args.output / "summary.json",
            {
                "rows": rows,
                "all_complete": complete,
                "production_enabled": False,
                "post_mpnn_quality_qualified": False,
            },
        )
    if not complete:
        raise RuntimeError("One or more predictions failed; partial evidence retained")


if __name__ == "__main__":
    main()
