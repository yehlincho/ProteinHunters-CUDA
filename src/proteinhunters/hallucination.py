"""Native protein-target hallucination orchestration (unqualified release)."""

import copy
import hashlib
import json
import shutil
import time
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from proteinhunters.constraints import Requirements, write_distance_groups
from proteinhunters.design_features import EsmcSequenceFeatures, FeatureArchive
from proteinhunters.featurization import prepare_protein_design
from proteinhunters.gradients import (
    EF2_FEATURE,
    GRADIENT_MODELS,
    REDUCED_PRECISION_UNVERIFIED,
    SUMMED_FEATURE,
    GradientSession,
    design_bin_centers,
    restraint_bin_centers,
)
from proteinhunters.initialization import (
    AA20,
    DEFAULT_HALLUCINATION_INITIALIZATION,
    default_initialization_scale,
    design_distribution,
)
from proteinhunters.job_spec import binder_only_job, binder_strands
from proteinhunters.native import sha256
from proteinhunters.objectives import TargetPlan, reduce_losses
from proteinhunters.optimization import optimize
from proteinhunters.schedules import ppi_stage_iters
from proteinhunters.sequence_constraints import fixed_token_arrays, restore_fixed

BOLTZDESIGN_PPI = {
    "recipe": "boltzdesign_ppi",
    "msa_rows": 1024,
    "msa_mode": "integer_query",
    "profile_mode": "mean",
    "recycles": 0,
    "detach_recycle_state": False,
    "zero_deletions": True,
    "normalize_gradient": True,
    "schedule": "boltzdesign_ppi",
    "tf32": False,
    "bf16": True,
}
PPI_CONTACT_OPTIONS = {"cutoff_inter": 20.0, "topk_intra": 2}


def default_recipe(model, *, job=None, msa_mode=None, profile_mode=None):
    recipe = dict(BOLTZDESIGN_PPI)
    if model in EF2_FEATURE:
        recipe.update(msa_mode="detached", profile_mode="frozen", bf16=True)
    elif model == "boltz2" and job and job.get("sequences"):
        targets = job["sequences"][len(binder_strands(job)) :]
        # BoltzDesign's ligand path feeds the fractional query and a
        # detached per-position profile, without averaging across residues.
        if (
            targets
            and all("ligand" in target for target in targets)
            and profile_mode != "mean"
        ):
            recipe.update(msa_mode="query_only", profile_mode="position")
    if job and job.get("sequences"):
        total_tokens = sum(
            len(next(iter(entity.values())).get("sequence", ""))
            for entity in job["sequences"]
            if isinstance(entity, dict) and entity
        )
        if total_tokens > 280 or (model == "opendde" and total_tokens > 220):
            recipe["msa_rows"] = min(recipe["msa_rows"], 256)
    if msa_mode is not None:
        recipe["msa_mode"] = msa_mode
    if profile_mode is not None:
        recipe["profile_mode"] = profile_mode
    return recipe


class _SerialGradientSession:
    """Lease one native context per evaluation, bounding GPU activation memory.

    Contexts are evaluated at the same sequence before reducing their losses.
    Reopening costs startup time but avoids retaining several full gradient
    models, particularly with deep MSAs. Every evaluation keeps its native log.
    """

    supports_feature_refresh = True

    def __init__(self, factory, features, output):
        self.factory, self.features, self.output = factory, features, Path(output)
        self.evaluations = 0

    def evaluate(self, pseudo, **kwargs):
        directory = self.output / f"evaluation-{self.evaluations:06d}"
        self.evaluations += 1
        with self.factory(self.features, directory) as worker:
            return worker.evaluate(pseudo, **kwargs)

    def refresh_features(self, features):
        self.features = features
        return True

    def close(self):
        # evaluate() owns and closes every process, including on exceptions.
        pass


def validate_ligand_masking(
    job,
    ligand_masked_steps,
    *,
    w_apo=0.0,
    requirements=None,
    target_plan=None,
    refresh_features_every=None,
    model=None,
):
    """Validate the opt-in binder-only warmup before creating any resources."""
    if type(ligand_masked_steps) is not int or ligand_masked_steps < 0:
        raise ValueError("ligand_masked_steps must be a nonnegative integer")
    if not ligand_masked_steps:
        return
    entities = job.get("sequences", [])
    binder = entities[0].get("protein", {}) if entities else {}
    if (
        len(entities) < 2
        or not binder
        or not isinstance(binder.get("id"), str)
        or any(set(entity) != {"ligand"} for entity in entities[1:])
    ):
        raise ValueError(
            "Ligand masking requires one protein binder and all-ligand targets"
        )
    if w_apo:
        raise ValueError("Ligand masking is incompatible with w_apo")
    if target_plan and target_plan.mode != "joint":
        raise ValueError("Ligand masking requires one joint target context")
    if (
        (requirements and requirements.active)
        or job.get("constraints")
        or job.get("bondedAtomPairs")
        or binder.get("templates")
        or binder.get("modifications")
    ):
        raise ValueError("Ligand masking does not support structural requirements")
    if refresh_features_every or (
        model in EF2_FEATURE and refresh_features_every is not None
    ):
        raise ValueError(
            "Ligand masking with explicit native feature refresh is unqualified"
        )


def _build_pooled_worker(
    current_features,
    worker_directory,
    context_job,
    *,
    output,
    token_key,
    model,
    requirements,
    target_plan,
    record,
    gradient_binary,
    bundle,
    environment,
    recipe,
    activation_cache_mb,
    esm_bundle,
    esmc_refresh,
    vocab_offset,
    vocab_size,
):
    current_archive = FeatureArchive(current_features)
    current_tokens = current_archive.metadata(token_key)
    groups = (
        requirements.distance_groups(
            context_job,
            current_archive,
            ef2=model in EF2_FEATURE,
            bin_centers=restraint_bin_centers(model),
        )
        if requirements.active
        else []
    )
    groups.extend(
        target_plan.distance_groups(
            context_job, current_archive, ef2=model in EF2_FEATURE
        )
    )
    restraint_path = (
        write_distance_groups(
            Path(current_features).parent / "distance-restraints.txt",
            groups,
        )
        if groups
        else None
    )
    record["distance_restraints"]["gradient"] = len(groups)
    return GradientSession(
        gradient_binary,
        bundle,
        current_features,
        worker_directory,
        tokens=current_tokens,
        environment=environment,
        model=model,
        bin_centers=design_bin_centers(model),
        tf32=recipe["tf32"],
        bf16=recipe["bf16"],
        activation_cache_mb=activation_cache_mb,
        recycles=recipe["recycles"],
        detach_recycle_state=bool(recipe.get("detach_recycle_state", False)),
        msa_mode=recipe["msa_mode"],
        profile_mode=recipe["profile_mode"],
        esm_bundle=esm_bundle,
        cuda_graph=not esmc_refresh,
        vocab_offset=vocab_offset,
        vocab_size=vocab_size,
        **({"distance_restraints": restraint_path} if restraint_path else {}),
    )


class ResidentHallucinationPool:
    """Keep one prepared feature batch and warm GradientSession resident across designs.

    Avoids repeating af3-featurise, weight loading, cuBLASLt autotuning, arena
    mapping, and CUDA graph capture when consecutive designs share identical
    prepared features and worker settings. Bit-identical to fresh per-design
    workers; closes cleanly on key change or pool exit.
    """

    def __init__(self, root):
        self.root = Path(root)
        self._key = None
        self._features = None
        self._preparation = None
        self._worker = None
        self._counter = 0

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def close(self):
        if self._worker is not None:
            try:
                self._worker.close()
            finally:
                self._worker = None
        self._key = None
        self._features = None
        self._preparation = None

    def get_or_prepare(self, key, prepare_fn):
        if self._key == key and self._features is not None:
            return self._features, copy.deepcopy(self._preparation), True
        self.close()
        self._counter += 1
        prep_dir = self.root / f"prep-{self._counter:03d}"
        prep_dir.parent.mkdir(parents=True, exist_ok=True)
        features, preparation = prepare_fn(prep_dir)
        self._key = key
        self._features = features
        self._preparation = copy.deepcopy(preparation)
        return features, preparation, False

    def get_or_start_worker(self, key, start_fn):
        if self._key == key and self._worker is not None:
            return self._worker, True
        if self._worker is not None:
            self._worker.close()
            self._worker = None
        worker_dir = self.root / f"worker-{self._counter:03d}"
        worker_dir.parent.mkdir(parents=True, exist_ok=True)
        worker = start_fn(worker_dir)
        worker.__enter__()
        self._key = key
        self._worker = worker
        return worker, False


def validate_partial_design_positions(
    job,
    design_positions,
    *,
    steps=1,
    w_apo=0.0,
    refresh_features_every=None,
    ligand_masked_steps=0,
):
    """Normalize design_positions once and reject options requiring a full binder mask."""
    if design_positions is None:
        return None
    entities = job.get("sequences") or []
    binder = next(iter(entities[0].values()), {}) if entities else {}
    binder_seq = binder.get("sequence", "")
    normalized = []
    for position in design_positions:
        if isinstance(position, (bool, np.bool_)) or not isinstance(
            position, (int, np.integer)
        ):
            raise ValueError(
                f"design_positions entries must be integers, got {position!r}"
            )
        normalized.append(int(position))
    normalized = sorted(set(normalized))
    if not normalized:
        raise ValueError("design_positions must not be empty")
    if normalized[0] < 0 or normalized[-1] >= len(binder_seq):
        raise ValueError(
            f"design_positions out of range for binder length {len(binder_seq)}"
        )
    if len(normalized) == len(binder_seq) or steps == 0:
        return normalized
    if w_apo:
        raise ValueError(
            "--hallucination-w-apo requires full-binder design and is unsupported "
            "with partial CDR-only design_positions masks"
        )
    if ligand_masked_steps:
        raise ValueError(
            "--hallucination-ligand-masked-steps requires full-binder design and is "
            "unsupported with partial CDR-only design_positions masks"
        )
    if refresh_features_every:
        raise ValueError(
            "--hallucination-refresh-features-every requires full-binder design and "
            "is unsupported with partial CDR-only design_positions masks"
        )
    return normalized


def hallucinate(
    job,
    output,
    *,
    featurizer,
    gradient_binary,
    weights_root,
    model="boltz2",
    recipe=None,
    seed,
    preparation_seed=None,
    steps=50,
    learning_rate=0.2,
    soft_start_lr=None,
    initialization=DEFAULT_HALLUCINATION_INITIALIZATION,
    scale=None,
    optimizer="sgd",
    retention="standard",
    environment=None,
    fixed_positions=None,
    refresh_features_every=None,
    loss_weights=None,
    w_apo=0.0,
    ligand_masked_steps=0,
    requirements=None,
    target_plan=None,
    activation_cache_mb=0,
    design_positions=None,
    resident_pool=None,
):
    "Return a sequence for the common fold→MPNN→refold workflow."
    if type(ligand_masked_steps) is not int or ligand_masked_steps < 0:
        raise ValueError("ligand_masked_steps must be a nonnegative integer")
    if preparation_seed is None:
        preparation_seed = seed
    if type(preparation_seed) is not int or preparation_seed < 0:
        raise ValueError("preparation_seed must be a nonnegative integer")
    if activation_cache_mb == "auto":
        if model in EF2_FEATURE:
            activation_cache_mb = 0
    elif type(activation_cache_mb) is not int or activation_cache_mb < 0:
        raise ValueError("activation_cache_mb must be 'auto' or a nonnegative integer")
    elif activation_cache_mb and model in EF2_FEATURE:
        raise ValueError("Activation reuse requires a zero-recycle all-atom model")
    if (
        type(steps) is not int
        or steps < 0
        or not np.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("Invalid hallucination steps or learning rate")
    if optimizer not in ("sgd", "adam"):
        raise ValueError("Unsupported hallucination optimizer")
    if soft_start_lr is not None and (
        isinstance(soft_start_lr, (bool, np.bool_))
        or not np.isfinite(soft_start_lr)
        or soft_start_lr <= 0
    ):
        raise ValueError("soft_start_lr must be a positive finite learning rate")
    requested_refresh_features_every = refresh_features_every
    esmc_refresh = refresh_features_every is None and model in EF2_FEATURE
    if refresh_features_every is None:
        refresh_features_every = int(esmc_refresh)
    if type(refresh_features_every) is not int or refresh_features_every < 0:
        raise ValueError("refresh_features_every must be a nonnegative integer")
    if not np.isfinite(w_apo) or w_apo < 0:
        raise ValueError("w_apo must be a finite nonnegative weight")
    requirements = requirements or Requirements()
    target_plan = target_plan or TargetPlan()
    original = json.loads(
        Path(job).read_bytes() if isinstance(job, (str, Path)) else bytes(job)
    )
    validate_ligand_masking(
        original,
        ligand_masked_steps,
        w_apo=w_apo,
        requirements=requirements,
        target_plan=target_plan,
        refresh_features_every=requested_refresh_features_every,
        model=model,
    )
    design_positions = validate_partial_design_positions(
        original,
        design_positions,
        steps=steps,
        w_apo=w_apo,
        refresh_features_every=requested_refresh_features_every,
        ligand_masked_steps=ligand_masked_steps,
    )
    requirements.validate(original)
    contexts = target_plan.contexts(original)
    primary_name, primary_job = contexts[0]

    def contact_options(context_job):
        targets = context_job.get("sequences", [])[1:]
        protein_target = targets and all("protein" in target for target in targets)
        defaults = PPI_CONTACT_OPTIONS if protein_target else {}
        return {**defaults, **(loss_weights or {})}

    primary_contact_options = contact_options(primary_job)
    job = json.dumps(primary_job, allow_nan=False).encode()
    fixed_positions = dict(fixed_positions or {})
    for position, identity in requirements.fixed.items():
        if position in fixed_positions and fixed_positions[position] != identity:
            raise ValueError("Motif conflicts with a fixed residue identity")
        fixed_positions[position] = identity
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    recipe = dict(default_recipe(model, job=original) if recipe is None else recipe)
    if activation_cache_mb == "auto" and recipe.get("recycles", 0):
        activation_cache_mb = 0
    elif activation_cache_mb and recipe.get("recycles", 0):
        raise ValueError("Activation reuse requires a zero-recycle all-atom model")
    if set(recipe) != set(BOLTZDESIGN_PPI):
        raise ValueError(
            f"A hallucination recipe needs exactly {sorted(BOLTZDESIGN_PPI)}"
        )
    if soft_start_lr is not None and recipe["schedule"] != "boltzdesign_ppi":
        raise ValueError("soft_start_lr requires the boltzdesign_ppi schedule")

    supported_models = set(GRADIENT_MODELS)
    if model not in supported_models:
        raise ValueError(
            f"Hallucination has no verified gradients for {model!r}; "
            f"supported: {', '.join(sorted(supported_models))}"
        )

    if recipe["bf16"] and model in REDUCED_PRECISION_UNVERIFIED:
        raise ValueError(
            f"{model} has no verified bf16 backward; pass "
            "--hallucination-precision fp32, or measure it first"
        )
    bundle = Path(weights_root) / ("af3am-" + GRADIENT_MODELS[model])
    if model in EF2_FEATURE and Path(gradient_binary).name == "design_server":
        gradient_binary = Path(gradient_binary).with_name("ef2_design_server")

    from proteinhunters.model_catalog import local_dependencies

    dependencies = local_dependencies(weights_root, model)
    if len(dependencies) > 1:
        raise ValueError(
            f"{model} declares several language-model bundles; the gradient "
            "worker takes one --esm-bundle"
        )
    esm_bundle = dependencies[0][1].parent if dependencies else None
    if scale is None:
        scale = default_initialization_scale(initialization)
    record = {
        "status": "running",
        "model": model,
        "seed": seed,
        "preparation_seed": preparation_seed,
        "feature_seed": preparation_seed + 1,
        "steps": steps,
        "learning_rate": learning_rate,
        "soft_start_lr": soft_start_lr,
        "initialization": initialization,
        "scale": scale,
        "optimizer": optimizer,
        **recipe,
        "activation_cache_mb": activation_cache_mb,
        "native_bins": model in SUMMED_FEATURE,
        "scientific_parity_qualified": False,
        "refresh_features_every": refresh_features_every,
        "loss_weights": primary_contact_options,
        "w_apo": float(w_apo),
        "ligand_masked_steps": ligand_masked_steps,
        "effective_ligand_masked_steps": min(ligand_masked_steps, steps),
        "feature_refreshes": [],
        "endpoint_feature_refreshes": [],
        "feature_refresh_skips": [],
        "language_model_gradient": False,
        "feature_refresh_policy": (
            "ESMC binder tokens before every sequence update"
            if esmc_refresh
            else "native re-featurization; resident update when supported"
        ),
        "loss_comparison_conditioning": (
            "endpoint-specific hard-sequence feature state at final schedule"
            if esmc_refresh or refresh_features_every
            else "last prepared feature batch"
        ),
        "fixed_positions": dict(fixed_positions or {}),
        "target_objective": target_plan.mode,
        "target_contexts": [name for name, _ in contexts],
        "context_worker_policy": "serial" if len(contexts) > 1 else "resident",
        "distance_restraints": {},
        "context_evaluations": [],
        "feature_preparation_reused": False,
        "worker_reused": False,
    }
    started = time.perf_counter()
    try:
        preparation_options = {"fold_bundle": bundle} if model in EF2_FEATURE else {}
        if design_positions is not None:
            preparation_options["design_positions"] = design_positions
        can_pool = (
            resident_pool is not None
            and len(contexts) == 1
            and not refresh_features_every
            and not ligand_masked_steps
            and not w_apo
            and not esmc_refresh
            and steps > 0
        )
        pool_key = None
        if can_pool:
            raw_job = (
                Path(job).read_bytes() if isinstance(job, (str, Path)) else bytes(job)
            )
            pool_key = (
                hashlib.sha256(raw_job).hexdigest(),
                int(preparation_seed),
                str(model),
                str(Path(featurizer).resolve()),
                str(Path(gradient_binary).resolve()),
                str(Path(weights_root).resolve()),
                tuple(sorted(recipe.items())),
                activation_cache_mb,
                tuple(design_positions) if design_positions is not None else None,
                json.dumps(requirements.snapshot(), sort_keys=True)
                if requirements.active
                else "",
                json.dumps(target_plan.snapshot(), sort_keys=True),
            )
            features, preparation, prep_reused = resident_pool.get_or_prepare(
                pool_key,
                lambda prep_dir: prepare_protein_design(
                    job,
                    prep_dir,
                    binary=featurizer,
                    seed=preparation_seed,
                    msa_rows=recipe["msa_rows"],
                    zero_deletions=True,
                    retention=retention,
                    environment=environment,
                    model=model,
                    **preparation_options,
                ),
            )
            record["feature_preparation_reused"] = prep_reused
        else:
            features, preparation = prepare_protein_design(
                job,
                output / "preparation",
                binary=featurizer,
                seed=preparation_seed,
                msa_rows=recipe["msa_rows"],
                zero_deletions=True,
                retention=retention,
                environment=environment,
                model=model,
                **preparation_options,
            )
        archive = FeatureArchive(features)
        token_key = "meta/tokens" if model in EF2_FEATURE else "batch.tokens"
        mask_key = "design_mask" if model in EF2_FEATURE else "batch.designMask"
        n = archive.metadata(token_key)
        mask = archive.tensor(mask_key, "i", n).astype(bool)
        opt_fixed_positions = None if design_positions is not None else fixed_positions
        fixed_token_arrays(mask, opt_fixed_positions)
        first_entity = (primary_job.get("sequences") or [{}])[0]
        if "rna" in first_entity:
            binder_key, vocab_offset, vocab_size, alphabet, omit_chars = (
                "rna",
                22,
                4,
                "AGCU",
                AA20[4:],
            )
        elif "dna" in first_entity:
            binder_key, vocab_offset, vocab_size, alphabet, omit_chars = (
                "dna",
                26,
                4,
                "AGCT",
                AA20[4:],
            )
        else:
            binder_key, vocab_offset, vocab_size, alphabet, omit_chars = (
                "protein",
                0,
                20,
                AA20,
                "C",
            )

        initial = design_distribution(
            mask, seed=seed, scale=scale, mode=initialization, omit=omit_chars
        )
        if steps == 0:
            logits = initial[mask]
            for ch in omit_chars:
                logits[:, AA20.index(ch)] = -np.inf
            result = {
                "sequence": "".join(
                    alphabet[i] for i in logits[:, :vocab_size].argmax(-1)
                ),
                "history": [],
                "control": "initial distribution argmax, zero gradient steps",
            }
        else:
            with ExitStack() as sessions:
                esmc_directory = output / "esmc-refresh"
                if esmc_refresh and retention != "debug":
                    esmc_directory = Path(
                        sessions.enter_context(
                            TemporaryDirectory(prefix="esmc-refresh-", dir=output)
                        )
                    )

                def start_worker(current_features, directory, context_job=primary_job):
                    current_archive = FeatureArchive(current_features)
                    current_tokens = current_archive.metadata(token_key)
                    groups = (
                        requirements.distance_groups(
                            context_job,
                            current_archive,
                            ef2=model in EF2_FEATURE,
                            bin_centers=restraint_bin_centers(model),
                        )
                        if requirements.active
                        else []
                    )
                    groups.extend(
                        target_plan.distance_groups(
                            context_job, current_archive, ef2=model in EF2_FEATURE
                        )
                    )
                    restraint_path = (
                        write_distance_groups(
                            Path(current_features).parent / "distance-restraints.txt",
                            groups,
                        )
                        if groups
                        else None
                    )
                    record["distance_restraints"][
                        str(directory.relative_to(output))
                    ] = len(groups)

                    def open_worker(worker_features, worker_directory):
                        return GradientSession(
                            gradient_binary,
                            bundle,
                            worker_features,
                            worker_directory,
                            tokens=current_tokens,
                            environment=environment,
                            model=model,
                            bin_centers=design_bin_centers(model),
                            tf32=recipe["tf32"],
                            bf16=recipe["bf16"],
                            activation_cache_mb=activation_cache_mb,
                            recycles=recipe["recycles"],
                            detach_recycle_state=bool(
                                recipe.get("detach_recycle_state", False)
                            ),
                            msa_mode=recipe["msa_mode"],
                            profile_mode=recipe["profile_mode"],
                            esm_bundle=esm_bundle,
                            cuda_graph=not esmc_refresh,
                            vocab_offset=vocab_offset,
                            vocab_size=vocab_size,
                            **(
                                {"distance_restraints": restraint_path}
                                if restraint_path
                                else {}
                            ),
                        )

                    if len(contexts) > 1:
                        return _SerialGradientSession(
                            open_worker, current_features, directory
                        )
                    return sessions.enter_context(
                        open_worker(current_features, directory)
                    )

                masked_sessions = (
                    sessions.enter_context(ExitStack()) if ligand_masked_steps else None
                )
                active_mask = bool(ligand_masked_steps)
                if active_mask:
                    worker = None
                elif can_pool:
                    worker, worker_reused = resident_pool.get_or_start_worker(
                        pool_key,
                        lambda worker_dir: _build_pooled_worker(
                            features,
                            worker_dir,
                            primary_job,
                            output=output,
                            token_key=token_key,
                            model=model,
                            requirements=requirements,
                            target_plan=target_plan,
                            record=record,
                            gradient_binary=gradient_binary,
                            bundle=bundle,
                            environment=environment,
                            recipe=recipe,
                            activation_cache_mb=activation_cache_mb,
                            esm_bundle=esm_bundle,
                            esmc_refresh=esmc_refresh,
                            vocab_offset=vocab_offset,
                            vocab_size=vocab_size,
                        ),
                    )
                    record["worker_reused"] = worker_reused
                else:
                    worker = start_worker(features, output / "gradient")
                primary_esmc = (
                    EsmcSequenceFeatures(features, esmc_directory / "complex")
                    if esmc_refresh and not active_mask
                    else None
                )
                additional = []
                for name, context_job in contexts[1:]:
                    directory = output / name
                    context_features, context_preparation = prepare_protein_design(
                        json.dumps(context_job, allow_nan=False).encode(),
                        directory / "preparation",
                        binary=featurizer,
                        seed=preparation_seed,
                        msa_rows=recipe["msa_rows"],
                        zero_deletions=True,
                        retention=retention,
                        environment=environment,
                        model=model,
                        **preparation_options,
                    )
                    context_archive = FeatureArchive(context_features)
                    context_tokens = context_archive.metadata(token_key)
                    context_mask = context_archive.tensor(
                        mask_key, "i", context_tokens
                    ).astype(bool)
                    if int(context_mask.sum()) != int(mask.sum()):
                        raise ValueError(
                            "Target context changed the designed binder length"
                        )
                    additional.append(
                        {
                            "name": name,
                            "job": context_job,
                            "mask": context_mask,
                            "contact_options": contact_options(context_job),
                            "worker": start_worker(
                                context_features, directory / "gradient", context_job
                            ),
                            "preparation": context_preparation,
                            "esmc": (
                                EsmcSequenceFeatures(
                                    context_features,
                                    esmc_directory / f"context-{len(additional)}",
                                )
                                if esmc_refresh
                                else None
                            ),
                        }
                    )
                hard_boundary = (
                    sum(ppi_stage_iters(steps)[:2])
                    if recipe["schedule"] == "boltzdesign_ppi"
                    else -1
                )
                raw = (
                    Path(job).read_bytes()
                    if isinstance(job, (str, Path))
                    else bytes(job)
                )
                full_job = json.loads(raw)
                source_job = full_job if refresh_features_every else None
                prepared_sequence = full_job["sequences"][0][binder_key]["sequence"]

                apo_worker = apo_mask = apo_esmc = None

                def start_apo_worker(apo_features, directory):
                    return (masked_sessions or sessions).enter_context(
                        GradientSession(
                            gradient_binary,
                            bundle,
                            apo_features,
                            directory / "gradient",
                            tokens=int(mask.sum()),
                            environment=environment,
                            model=model,
                            bin_centers=design_bin_centers(model),
                            tf32=recipe["tf32"],
                            bf16=recipe["bf16"],
                            activation_cache_mb=activation_cache_mb,
                            recycles=recipe["recycles"],
                            detach_recycle_state=bool(
                                recipe.get("detach_recycle_state", False)
                            ),
                            msa_mode=recipe["msa_mode"],
                            profile_mode=recipe["profile_mode"],
                            esm_bundle=esm_bundle,
                            cuda_graph=not esmc_refresh,
                        )
                    )

                def start_apo(hard_sequence, directory):
                    apo_job = binder_only_job(full_job)
                    if ligand_masked_steps and hard_sequence is None:
                        hard_sequence = "".join(
                            fixed_positions.get(position, "A")
                            for position in range(int(mask.sum()))
                        )
                    if hard_sequence is not None:
                        apo_job["sequences"][0][binder_key]["sequence"] = hard_sequence
                    apo_features, apo_prep = prepare_protein_design(
                        json.dumps(apo_job, allow_nan=False).encode(),
                        directory / "preparation",
                        binary=featurizer,
                        seed=preparation_seed,
                        msa_rows=1,  # The apo input contains only the binder query.
                        zero_deletions=True,
                        retention=retention,
                        environment=environment,
                        model=model,
                        allow_single_chain=True,
                        **preparation_options,
                    )
                    apo_archive = FeatureArchive(apo_features)
                    tokens = apo_archive.metadata(token_key)
                    if tokens != int(mask.sum()):
                        raise ValueError(
                            "Apo featurisation changed the binder token count: "
                            f"{tokens} against {int(mask.sum())}"
                        )
                    local = apo_archive.tensor(mask_key, "i", tokens).astype(bool)
                    if not local.all():
                        raise ValueError(
                            "The apo binder must be designed at every position"
                        )
                    return (
                        start_apo_worker(apo_features, directory),
                        apo_prep,
                        apo_features,
                    )

                if ligand_masked_steps:
                    worker, masked_preparation, masked_features = start_apo(
                        None, output / "masked"
                    )
                    record["masked_preparation"] = masked_preparation
                    if esmc_refresh:
                        primary_esmc = EsmcSequenceFeatures(
                            masked_features, esmc_directory / "masked"
                        )

                if w_apo:
                    apo_worker, apo_preparation, apo_features = start_apo(
                        None, output / "apo"
                    )
                    if esmc_refresh:
                        apo_esmc = EsmcSequenceFeatures(
                            apo_features, esmc_directory / "apo"
                        )
                    apo_mask = mask
                    record["apo_preparation"] = apo_preparation

                previous_refresh = [None]

                def refresh(step, hard_sequence, *, endpoint=None):
                    nonlocal worker, apo_worker, prepared_sequence
                    if endpoint is None and (
                        not refresh_features_every
                        or step == 0
                        or (
                            step % refresh_features_every != 0 and step != hard_boundary
                        )
                    ):
                        return
                    if endpoint is None and hard_sequence == prepared_sequence:
                        record["feature_refresh_skips"].append(
                            {"before_step": step, "reason": "unchanged_sequence"}
                        )
                        return
                    refresh_started = time.perf_counter()
                    resident = getattr(worker, "supports_feature_refresh", False)
                    if not resident:
                        worker.close()
                    refreshed_job = copy.deepcopy(source_job)
                    refreshed_job["sequences"][0][binder_key]["sequence"] = (
                        hard_sequence
                    )
                    refresh_name = (
                        f"endpoint-{endpoint}" if endpoint else f"step-{step:04d}"
                    )
                    directory = output / "refresh" / refresh_name
                    updated, updated_record = prepare_protein_design(
                        json.dumps(refreshed_job, allow_nan=False).encode(),
                        directory / "preparation",
                        binary=featurizer,
                        seed=preparation_seed,
                        msa_rows=recipe["msa_rows"],
                        zero_deletions=True,
                        retention=retention,
                        environment=environment,
                        model=model,
                        **preparation_options,
                    )
                    updated_archive = FeatureArchive(updated)
                    if updated_archive.metadata(token_key) != n or not np.array_equal(
                        updated_archive.tensor(mask_key, "i", n).astype(bool), mask
                    ):
                        raise ValueError(
                            "Feature refresh changed token layout or design mask"
                        )
                    worker_policy = (
                        "serial"
                        if isinstance(worker, _SerialGradientSession)
                        else "resident"
                    )
                    if not resident or not worker.refresh_features(updated):
                        if resident:
                            worker.close()
                        worker = start_worker(updated, directory / "gradient")
                        worker_policy = "restart"
                    feature_inputs = {primary_name: updated_archive.source_hashes}
                    if w_apo:
                        apo_worker.close()
                        apo_worker, _, updated_apo = start_apo(
                            hard_sequence, directory / "apo"
                        )
                        feature_inputs["apo"] = FeatureArchive(
                            updated_apo
                        ).source_hashes
                    for context in additional:
                        context_job = copy.deepcopy(context["job"])
                        context_job["sequences"][0][binder_key]["sequence"] = (
                            hard_sequence
                        )
                        context_directory = (
                            output / context["name"] / "refresh" / refresh_name
                        )
                        updated_context, _ = prepare_protein_design(
                            json.dumps(context_job, allow_nan=False).encode(),
                            context_directory / "preparation",
                            binary=featurizer,
                            seed=preparation_seed,
                            msa_rows=recipe["msa_rows"],
                            zero_deletions=True,
                            retention=retention,
                            environment=environment,
                            model=model,
                            **preparation_options,
                        )
                        updated_archive = FeatureArchive(updated_context)
                        context_tokens = updated_archive.metadata(token_key)
                        feature_inputs[context["name"]] = updated_archive.source_hashes
                        if not np.array_equal(
                            updated_archive.tensor(
                                mask_key, "i", context_tokens
                            ).astype(bool),
                            context["mask"],
                        ):
                            raise ValueError(
                                "Feature refresh changed a target context's binder mask"
                            )
                        local_worker = context["worker"]
                        if not getattr(
                            local_worker, "supports_feature_refresh", False
                        ) or not local_worker.refresh_features(updated_context):
                            local_worker.close()
                            context["worker"] = start_worker(
                                updated_context,
                                context_directory / "gradient",
                                context_job,
                            )
                    prepared_sequence = hard_sequence

                    if retention == "standard" and previous_refresh[0] is not None:
                        for dead in (
                            previous_refresh[0] / "preparation" / "features",
                            previous_refresh[0] / "apo" / "preparation" / "features",
                        ):
                            shutil.rmtree(dead, ignore_errors=True)
                    previous_refresh[0] = directory
                    refresh_records = record[
                        "endpoint_feature_refreshes"
                        if endpoint
                        else "feature_refreshes"
                    ]
                    refresh_records.append(
                        {
                            **(
                                {"endpoint": endpoint}
                                if endpoint
                                else {"before_step": step}
                            ),
                            "sequence": hard_sequence,
                            "feature_inputs": feature_inputs,
                            "worker_policy": worker_policy,
                            "seconds": time.perf_counter() - refresh_started,
                            "preparation": updated_record,
                        }
                    )

                def update_esmc(step, hard_sequence, *, endpoint=None):
                    nonlocal worker, apo_worker
                    started = time.perf_counter()
                    refresh_name = (
                        f"endpoint-{endpoint}" if endpoint else f"step-{step:04d}"
                    )
                    directory = output / "refresh" / refresh_name
                    policies = {}
                    feature_inputs = {}

                    def update(current, esmc, name, reopen):
                        features = esmc.update(step, hard_sequence)
                        if endpoint is not None:
                            feature_inputs[name] = {
                                filename: sha256(Path(features) / filename)
                                for filename in ("model.idx", "model.bin")
                            }
                        if getattr(
                            current, "supports_feature_refresh", False
                        ) and current.refresh_features(features):
                            policies[name] = (
                                "serial"
                                if isinstance(current, _SerialGradientSession)
                                else "resident"
                            )
                            return current
                        current.close()
                        policies[name] = "restart"
                        return reopen(features)

                    worker = update(
                        worker,
                        primary_esmc,
                        primary_name,
                        partial(start_apo_worker, directory=directory / "masked")
                        if active_mask
                        else partial(start_worker, directory=directory / "gradient"),
                    )
                    for context in additional:
                        name = context["name"]
                        context["worker"] = update(
                            context["worker"],
                            context["esmc"],
                            name,
                            partial(
                                start_worker,
                                directory=output
                                / name
                                / "refresh"
                                / directory.name
                                / "gradient",
                                context_job=context["job"],
                            ),
                        )
                    if apo_esmc is not None:
                        apo_worker = update(
                            apo_worker,
                            apo_esmc,
                            "apo",
                            partial(start_apo_worker, directory=directory / "apo"),
                        )
                    refresh_records = record[
                        "endpoint_feature_refreshes"
                        if endpoint
                        else "feature_refreshes"
                    ]
                    refresh_records.append(
                        {
                            **(
                                {"endpoint": endpoint}
                                if endpoint
                                else {"before_step": step}
                            ),
                            "sequence": hard_sequence,
                            **({"feature_inputs": feature_inputs} if endpoint else {}),
                            "worker_policy": policies[primary_name],
                            "context_worker_policies": policies,
                            "seconds": time.perf_counter() - started,
                        }
                    )

                def before_masked_step(step, hard_sequence):
                    nonlocal worker, primary_esmc, active_mask
                    if active_mask and step >= ligand_masked_steps:
                        masked_sessions.close()
                        active_mask = False
                        worker = start_worker(features, output / "gradient")
                        if esmc_refresh:
                            primary_esmc = EsmcSequenceFeatures(
                                features, esmc_directory / "complex"
                            )

                    if esmc_refresh:
                        update_esmc(step, hard_sequence)
                        record["feature_refreshes"][-1][
                            "ligand_visible"
                        ] = not active_mask

                def refresh_endpoint(endpoint, hard_sequence):
                    index = steps + (endpoint == "final")
                    if esmc_refresh:
                        update_esmc(index, hard_sequence, endpoint=endpoint)
                    elif refresh_features_every:
                        refresh(index, hard_sequence, endpoint=endpoint)
                    else:
                        return
                    record["endpoint_feature_refreshes"][-1][
                        "ligand_visible"
                    ] = not active_mask

                def evaluate(pseudo, **kwargs):
                    weights = {**primary_contact_options, **kwargs}
                    if active_mask:
                        loss, derivative = worker.evaluate(
                            pseudo[mask], **{**weights, "w_inter": 0.0}
                        )
                        if derivative is None:
                            return loss, None
                        lifted = np.zeros_like(pseudo)
                        lifted[mask] = derivative
                        return loss, lifted
                    loss, derivative = worker.evaluate(pseudo, **weights)
                    if additional:
                        evaluations = [(loss, derivative)]
                        context_losses = {primary_name: float(loss)}
                        for context in additional:
                            context_pseudo = np.zeros(
                                (len(context["mask"]), 20), dtype=pseudo.dtype
                            )
                            context_pseudo[context["mask"]] = pseudo[mask]
                            local_loss, local_derivative = context["worker"].evaluate(
                                context_pseudo,
                                **{**context["contact_options"], **kwargs},
                            )
                            lifted = None
                            if local_derivative is not None:
                                lifted = np.zeros_like(pseudo)
                                lifted[mask] = local_derivative[context["mask"]]
                            evaluations.append((local_loss, lifted))
                            context_losses[context["name"]] = float(local_loss)
                        loss, derivative = reduce_losses(evaluations)
                        record["context_evaluations"].append(context_losses)
                    if not w_apo:
                        return loss, derivative

                    apo_weights = {**weights, "w_inter": 0.0}
                    apo_loss, apo_derivative = apo_worker.evaluate(
                        pseudo[apo_mask], **apo_weights
                    )
                    if derivative is None or apo_derivative is None:
                        return loss + w_apo * apo_loss, None
                    total = derivative.copy()
                    total[apo_mask] += w_apo * apo_derivative
                    return loss + w_apo * apo_loss, total

                result = optimize(
                    evaluate,
                    initial,
                    mask,
                    steps=steps,
                    learning_rate=learning_rate,
                    schedule=recipe["schedule"],
                    optimizer=optimizer,
                    normalize=recipe["normalize_gradient"],
                    omit=omit_chars,
                    fixed_positions=opt_fixed_positions,
                    before_endpoint=(
                        refresh_endpoint
                        if esmc_refresh or refresh_features_every
                        else None
                    ),
                    before_step=(
                        before_masked_step
                        if ligand_masked_steps
                        else update_esmc
                        if esmc_refresh
                        else refresh
                        if refresh_features_every
                        else None
                    ),
                    **(
                        {"soft_start_lr": soft_start_lr}
                        if soft_start_lr is not None
                        else {}
                    ),
                )
            if ligand_masked_steps:
                for entry in result["history"]:
                    entry["ligand_visible"] = entry["step"] >= ligand_masked_steps
            parameters = result.pop("parameters")
            if retention == "debug":
                np.save(output / "parameters.npy", parameters)
        raw_sequence = result["sequence"]
        if alphabet != AA20:
            raw_sequence = raw_sequence.translate(
                str.maketrans(AA20[:vocab_size], alphabet)
            )
        if design_positions is not None:
            if len(raw_sequence) != len(design_positions) or set(raw_sequence) - set(
                alphabet
            ):
                raise ValueError("Invalid hallucination sequence")
            full_seq = list(primary_job["sequences"][0][binder_key]["sequence"])
            for pos, ch in zip(design_positions, raw_sequence):
                full_seq[pos] = ch
            sequence = "".join(full_seq)
            result["sequence"] = sequence
        else:
            sequence = restore_fixed(raw_sequence, fixed_positions)
            result["sequence"] = sequence
            if len(sequence) != int(mask.sum()) or set(sequence) - set(alphabet):
                raise ValueError("Invalid hallucination sequence")
        (output / "generated.fasta").write_text(">binder\n" + sequence + "\n")
        record.update(status="completed", preparation=preparation, result=result)
    except BaseException as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        record["seconds"] = time.perf_counter() - started
        (output / "optimization.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )
    return sequence, record
