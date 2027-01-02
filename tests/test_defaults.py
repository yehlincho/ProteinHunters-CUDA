"""What a user must still spell out, and what the CLI now supplies."""

from argparse import Namespace

import pytest

from proteinhunters.gradients import GRADIENT_MODELS
from proteinhunters.hallucination import default_recipe
from proteinhunters.hallucination_recipes import GENERATION_DEFAULTS, configure_recipe
from proteinhunters.workflows.generate import build_parser

MINIMAL = [
    "--target-seq",
    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ",
    "--binder-length",
    "80",
    "--model",
    "boltz2",
    "--output",
    "runs/example",
]


def test_a_design_run_needs_only_the_target_binder_model_and_output():
    args = build_parser().parse_args(MINIMAL)
    assert args.workflow == "cycling"
    assert args.gpu == 0
    assert args.designs == 2 and args.cycles == 8 and args.mpnn_samples == 2
    assert args.mpnn_draws is None


def test_percent_x_remains_an_alias_for_cycling():
    args = build_parser().parse_args(MINIMAL + ["--workflow", "percent_x"])
    assert args.workflow == "cycling"


def test_the_other_workflows_are_still_one_flag_away():
    for workflow in ("gumbel", "hallucination"):
        args = build_parser().parse_args(MINIMAL + ["--workflow", workflow])
        assert args.workflow == workflow


def test_explicit_soft_learning_rate_start_survives_preset_resolution():
    args = parsed_recipe_args(
        "boltz2",
        "--hallucination-recipe",
        "panel-v1",
        "--hallucination-soft-start-lr",
        "0.2",
        "--hallucination-lr",
        "0.1",
    )
    job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "ACD"}},
            {"protein": {"id": "B", "sequence": "EFG"}},
        ]
    }
    configure_recipe(args, job)
    assert args.hallucination_soft_start_lr == 0.2
    assert args.hallucination_lr == 0.1


@pytest.mark.parametrize("rate", [None, 0.2])
@pytest.mark.parametrize("preparation_seed", [None, 7])
def test_soft_learning_rate_start_and_preparation_seed_reach_hallucination(
    tmp_path, monkeypatch, rate, preparation_seed
):
    from types import SimpleNamespace

    from proteinhunters.workflows import generate

    args = build_parser().parse_args(
        MINIMAL + ["--workflow", "hallucination", "--output", str(tmp_path / "run")]
    )
    args.hallucination_soft_start_lr = rate
    args.hallucination_preparation_seed = preparation_seed
    job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "ACDEFGHIKLMN"}},
            {"protein": {"id": "B", "sequence": "QRSTVWY"}},
        ]
    }
    captured = {}

    class CapturedCall(Exception):
        pass

    def hallucinate(*args, **kwargs):
        captured.update(kwargs)
        raise CapturedCall

    monkeypatch.setattr(generate, "hallucinate", hallucinate)
    with pytest.raises(CapturedCall):
        generate.one_design(args, job, 0, None, SimpleNamespace(environment={}))
    if rate is None:
        assert "soft_start_lr" not in captured
    else:
        assert captured["soft_start_lr"] == rate
    if preparation_seed is None:
        assert "preparation_seed" not in captured
    else:
        assert captured["preparation_seed"] == preparation_seed


def parsed_recipe_args(model, *extra):
    return build_parser().parse_args(
        [
            "--model",
            model,
            "--workflow",
            "hallucination",
            "--output",
            "runs/example",
            *extra,
        ],
        namespace=Namespace(**dict.fromkeys(GENERATION_DEFAULTS)),
    )


@pytest.mark.parametrize("model", GRADIENT_MODELS)
@pytest.mark.parametrize(
    ("target", "kind"),
    [
        ({"protein": {"id": "B", "sequence": "EFG"}}, "protein"),
        ({"ligand": {"id": "B", "ccdCodes": ["SAM"]}}, "small_molecule"),
    ],
)
def test_panel_v1_covers_every_designer_on_both_target_classes(model, target, kind):
    args = parsed_recipe_args(model, "--hallucination-recipe", "panel-v1")
    job = {"sequences": [{"protein": {"id": "A", "sequence": "ACD"}}, target]}
    recipe = configure_recipe(args, job)
    assert recipe["target_class"] == kind
    assert (args.cycles, args.mpnn_draws, args.mpnn_samples) == (1, 16, 2)
    assert args.hallucination_steps == 50
    assert args.hallucination_contacts in (2, 4, 6)
    assert args.hallucination_refresh_features_every is None
    assert args.exclude_p is False and args.alanine_bias == "off"
    assert args.cycle_models == ["opendde"]
    assert args.generation_prediction_seed == args.seed
    assert args.hallucination_preparation_seed == 7
    assert args.hallucination_msa_rows == (32 if kind == "small_molecule" else 1024)
    assert (
        args.high_iptm_threshold,
        args.apo_plddt_threshold,
        args.apo_rmsd_threshold,
    ) == (0.7, 0.7, 3.5)
    assert args.high_plddt_threshold == 0.0 and args.max_alanine_percentage == 1.0
    assert args.binder_rg_threshold == 18.5
    if model == "boltz2":
        expected = (
            ("query_only", "position")
            if kind == "small_molecule"
            else ("integer_query", "mean")
        )
        assert (
            args.hallucination_msa_mode,
            args.hallucination_profile_mode,
        ) == expected


def test_boltz2_ligand_conditioning_preserves_explicit_mean_profile():
    job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "ACD"}},
            {"ligand": {"id": "B", "ccdCodes": ["SAM"]}},
        ]
    }
    default = default_recipe("boltz2", job=job)
    assert (default["msa_mode"], default["profile_mode"]) == ("query_only", "position")

    explicit = default_recipe("boltz2", job=job, profile_mode="mean")
    assert (explicit["msa_mode"], explicit["profile_mode"]) == ("integer_query", "mean")

    args = parsed_recipe_args(
        "boltz2",
        "--hallucination-recipe",
        "panel-v1",
        "--hallucination-profile-mode",
        "mean",
    )
    configure_recipe(args, job)
    assert (args.hallucination_msa_mode, args.hallucination_profile_mode) == (
        "integer_query",
        "mean",
    )

    job["sequences"].append({"protein": {"id": "C", "sequence": "EFG"}})
    mixed = default_recipe("boltz2", job=job)
    assert (mixed["msa_mode"], mixed["profile_mode"]) == ("integer_query", "mean")


def test_panel_v1_uses_model_parameters_and_honors_explicit_options():
    job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "ACD"}},
            {"protein": {"id": "B", "sequence": "EFG"}},
        ]
    }
    args = parsed_recipe_args("esmfold2", "--hallucination-recipe", "panel-v1")
    configure_recipe(args, job)
    assert (args.hallucination_lr, args.hallucination_contacts, args.gumbel_scale) == (
        0.10,
        6,
        0.01,
    )
    custom = parsed_recipe_args(
        "esmfold2",
        "--hallucination-recipe",
        "panel-v1",
        "--hallucination-lr",
        ".3",
        "--hallucination-contacts",
        "3",
        "--hallucination-initialization",
        "uniform",
        "--cycles",
        "8",
        "--mpnn-samples",
        "8",
        "--exclude-P",
    )
    configure_recipe(custom, job)
    assert custom.hallucination_lr == 0.3 and custom.hallucination_contacts == 3
    assert (
        custom.hallucination_initialization == "uniform" and custom.gumbel_scale is None
    )
    assert (custom.cycles, custom.mpnn_samples, custom.exclude_p) == (8, 8, True)
    ordinary = parsed_recipe_args("esmfold2")
    assert configure_recipe(ordinary, job) is None
    assert all(getattr(ordinary, k) == v for k, v in GENERATION_DEFAULTS.items())


def test_panel_assessment_preserves_explicit_validation_and_seed_overrides():
    args = parsed_recipe_args(
        "boltz2",
        "--hallucination-recipe",
        "panel-v1",
        "--cycle-models",
        "boltz2",
        "--generation-prediction-seed",
        "77",
        "--hallucination-preparation-seed",
        "5",
        "--hallucination-msa-rows",
        "64",
        "--high-iptm-threshold",
        "0.8",
        "--high-plddt-threshold",
        "0.5",
        "--max-alanine-percentage",
        "0.4",
        "--apo-plddt-threshold",
        "0.9",
        "--apo-rmsd-threshold",
        "2",
        "--binder-rg-threshold",
        "16",
    )
    job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "ACD"}},
            {"ligand": {"id": "B", "ccdCodes": ["SAM"]}},
        ]
    }
    configure_recipe(args, job)
    assert args.cycle_models == "boltz2"
    assert (
        args.generation_prediction_seed == 77
        and args.hallucination_preparation_seed == 5
    )
    assert args.hallucination_msa_rows == 64
    assert (
        args.high_iptm_threshold,
        args.high_plddt_threshold,
        args.max_alanine_percentage,
    ) == (0.8, 0.5, 0.4)
    assert (
        args.apo_plddt_threshold,
        args.apo_rmsd_threshold,
        args.binder_rg_threshold,
    ) == (0.9, 2, 16)


@pytest.mark.parametrize("case", ["missing", "zero_byte", "no_startup_blob"])
def test_abmpnn_auto_fallback_handles_missing_or_empty_weights(tmp_path, capsys, case):
    from proteinhunters.mpnn_native import MpnnNativeSession
    from proteinhunters.workflows import generate

    native_bin = tmp_path / "cf-mpnn"
    native_bin.write_bytes(b"bin")
    native_bin.chmod(0o755)
    wdir = tmp_path / "weights"
    wdir.mkdir()
    if case == "zero_byte":
        (wdir / MpnnNativeSession.STARTUP_BLOB).write_bytes(b"ok")
        (wdir / "abmpnn.bin").write_bytes(b"")
    elif case == "no_startup_blob":
        (wdir / "abmpnn.bin").write_bytes(b"ok")

    args = Namespace(
        mpnn_model="auto",
        binder_type="antibody",
        cycles=1,
        mpnn_native=str(native_bin),
        mpnn_native_weights=str(wdir),
        mpnn_entrypoint=str(tmp_path / "run.py"),
    )
    targets = [{"protein": {"id": "B", "sequence": "EFG"}}]
    _, note = generate.resolve_mpnn_setup(args, targets)
    assert args.mpnn_model == "soluble_mpnn"
    assert args.mpnn_model_requested == "auto"
    assert note and "soluble_mpnn" in note
    assert "falling back to soluble_mpnn" in capsys.readouterr().err


def test_abmpnn_sibling_blob_symlink_torch_fallback_and_cycles_zero(tmp_path, capsys):
    from proteinhunters.mpnn_native import MpnnNativeSession
    from proteinhunters.workflows import generate

    targets = [{"protein": {"id": "B", "sequence": "EFG"}}]
    native_bin = tmp_path / "cf-mpnn"
    native_bin.write_bytes(b"bin")
    native_bin.chmod(0o755)
    wdir = tmp_path / "weights"
    wdir.mkdir()
    startup = wdir / MpnnNativeSession.STARTUP_BLOB
    startup.write_bytes(b"ok")
    (wdir / "abmpnn.bin").write_bytes(b"ok")

    # Startup-file --mpnn-native-weights finds sibling abmpnn.bin (matching MpnnNativeSession)
    sibling_args = Namespace(
        mpnn_model="abmpnn",
        binder_type="antibody",
        cycles=1,
        mpnn_native=str(native_bin),
        mpnn_native_weights=str(startup),
        mpnn_entrypoint=str(tmp_path / "missing/run.py"),
    )
    resolved_weights, note = generate.resolve_mpnn_setup(sibling_args, targets)
    assert resolved_weights == startup and note is None

    # Nonstandard startup filename suffix (e.g. startup.alt) resolves identically in preflight & startup
    from proteinhunters.mpnn_native import native_startup_blob

    alt_startup = wdir / "startup.alt"
    alt_startup.write_bytes(b"ok")
    alt_args = Namespace(
        mpnn_model="abmpnn",
        binder_type="antibody",
        cycles=1,
        mpnn_native=str(native_bin),
        mpnn_native_weights=str(alt_startup),
        mpnn_entrypoint=str(tmp_path / "missing/run.py"),
    )
    resolved_alt, note = generate.resolve_mpnn_setup(alt_args, targets)
    assert resolved_alt == alt_startup and note is None
    assert native_startup_blob(resolved_alt) == (alt_startup, wdir)
    assert MpnnNativeSession(native_bin, resolved_alt).weights == str(
        alt_startup.resolve()
    )

    # Extensionless startup file/symlink resolves identically to .bin/.alt files
    noext_startup = wdir / "startup_noext"
    noext_startup.write_bytes(b"ok")
    noext_link = wdir / "startup_link"
    noext_link.symlink_to(noext_startup)
    for candidate in (noext_startup, noext_link):
        noext_args = Namespace(
            mpnn_model="abmpnn",
            binder_type="antibody",
            cycles=1,
            mpnn_native=str(native_bin),
            mpnn_native_weights=str(candidate),
            mpnn_entrypoint=str(tmp_path / "missing/run.py"),
        )
        resolved_noext, note = generate.resolve_mpnn_setup(noext_args, targets)
        assert resolved_noext == candidate and note is None
        assert native_startup_blob(resolved_noext) == (candidate, wdir)
        assert MpnnNativeSession(native_bin, resolved_noext).weights == str(
            candidate.resolve()
        )

    real_mpnn = tmp_path / "real_mpnn"
    (real_mpnn / "model_params").mkdir(parents=True)
    real_run = real_mpnn / "run.py"
    real_run.write_text("")
    (real_mpnn / "model_params/abmpnn.pt").write_bytes(b"ok")
    (real_mpnn / "model_params/solublempnn_v_48_020.pt").write_bytes(b"ok")
    link_run = tmp_path / "run_link.py"
    link_run.symlink_to(real_run)

    # Missing Torch entrypoint script cannot promise a usable Torch backend even if model_params exists
    missing_ep_args = Namespace(
        mpnn_model="abmpnn",
        binder_type="antibody",
        cycles=1,
        mpnn_native=None,
        mpnn_native_weights=None,
        mpnn_entrypoint=str(real_mpnn / "missing_run.py"),
    )
    with pytest.raises(FileNotFoundError, match="abmpnn"):
        generate.resolve_mpnn_setup(missing_ep_args, targets)

    # Unusable native dir (missing startup blob) + valid symlinked Torch abmpnn.pt -> drops native
    bad_wdir = tmp_path / "bad_weights"
    bad_wdir.mkdir()
    torch_ab_args = Namespace(
        mpnn_model="abmpnn",
        binder_type="antibody",
        cycles=1,
        mpnn_native=str(native_bin),
        mpnn_native_weights=str(bad_wdir),
        mpnn_entrypoint=str(link_run),
    )
    resolved_weights, note = generate.resolve_mpnn_setup(torch_ab_args, targets)
    assert resolved_weights is None and note is None

    # Unusable native dir + missing abmpnn.pt + valid Torch soluble -> falls back and drops native
    (real_mpnn / "model_params/abmpnn.pt").unlink()
    fallback_args = Namespace(
        mpnn_model="auto",
        binder_type="antibody",
        cycles=1,
        mpnn_native=str(native_bin),
        mpnn_native_weights=str(bad_wdir),
        mpnn_entrypoint=str(link_run),
    )
    resolved_weights, note = generate.resolve_mpnn_setup(fallback_args, targets)
    assert fallback_args.mpnn_model == "soluble_mpnn"
    assert resolved_weights is None and note is not None
    assert "falling back to soluble_mpnn" in capsys.readouterr().err

    # --cycles 0 skips MPNN resolution, warnings, config rewrites, and native startup
    c0_args = Namespace(
        mpnn_model="auto",
        binder_type="antibody",
        cycles=0,
        mpnn_native=str(native_bin),
        mpnn_native_weights=str(bad_wdir),
        mpnn_entrypoint=str(tmp_path / "missing/run.py"),
    )
    assert generate.resolve_mpnn_setup(c0_args, targets) == (None, None)
    assert c0_args.mpnn_model == "auto"
    assert capsys.readouterr().err == ""


def test_abmpnn_explicit_fails_fast_and_auto_fallback_records_config(
    tmp_path, monkeypatch, capsys
):
    import json
    import subprocess

    from proteinhunters.workflows import generate

    base_argv = [
        "--workflow",
        "hallucination",
        "--model",
        "boltz2",
        "--binder-type",
        "antibody",
        "--binder-seq",
        "QVQLVESGGGLVQAGGSLRLSCAAS",
        "--cdr-positions",
        "10-15",
        "--target-seq",
        "ACDEFGHIK",
        "--msa-mode",
        "single",
        "--binary",
        "b",
        "--weights-root",
        "w",
        "--featurizer",
        "f",
        "--gradient-binary",
        "g",
        "--mpnn-python",
        "p",
        "--mpnn-entrypoint",
        str(tmp_path / "missing_mpnn/run.py"),
        "--no-mpnn-native",
    ]
    monkeypatch.setattr(
        subprocess, "check_output", lambda *a, **kw: pytest.fail("must fail before GPU")
    )
    monkeypatch.setattr(
        generate,
        "NativeSession",
        lambda *a, **kw: pytest.fail("must fail before worker"),
    )
    with pytest.raises(FileNotFoundError, match="abmpnn"):
        generate.main(
            [
                *base_argv,
                "--mpnn-model",
                "abmpnn",
                "--output",
                str(tmp_path / "fail_out"),
            ]
        )
    assert not (tmp_path / "fail_out").exists()

    # Auto fallback updates configuration.json before worker startup
    class StopAtWorker(Exception):
        pass

    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "GPU-fixture")
    monkeypatch.setattr(
        generate, "NativeSession", lambda *a, **kw: (_ for _ in ()).throw(StopAtWorker)
    )
    out = tmp_path / "fallback_out"
    with pytest.raises(StopAtWorker):
        generate.main([*base_argv, "--output", str(out)])
    cfg = json.loads((out / "configuration.json").read_text())
    assert cfg["mpnn_model"] == "soluble_mpnn"
    assert cfg["mpnn_model_requested"] == "auto"
    assert "falling back to soluble_mpnn" in capsys.readouterr().err
