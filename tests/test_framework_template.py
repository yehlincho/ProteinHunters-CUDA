"""No CDR coordinates or antigen pose may leak into a framework template."""

import copy
import json

import gemmi
import pytest

from proteinhunters.framework_template import (
    FRAMEWORK_TEMPLATE_MODELS,
    framework_template,
)
from proteinhunters.job_spec import build
from proteinhunters.model_catalog import MODELS
from proteinhunters.workflows.generate import (
    binder_job,
    build_parser,
    validate_antibody_template_default,
)
from proteinhunters.workflows.generate import main as generate


def source(tmp_path, sequence="ACDEFGHIK", chains=("H",)):
    structure = gemmi.Structure()
    model = gemmi.Model("1")
    for name in chains:
        chain = gemmi.Chain(name)
        for i, letter in enumerate(sequence):
            residue = gemmi.Residue()
            residue.name = gemmi.expand_one_letter(letter, gemmi.ResidueKind.AA)
            residue.seqid = gemmi.SeqId(i + 1, " ")
            for j, atom_name in enumerate(("N", "CA", "C", "O")):
                atom = gemmi.Atom()
                atom.name = atom_name
                atom.element = gemmi.Element(atom_name[0])
                atom.pos = gemmi.Position(i * 10 + j, 0, 0)
                residue.add_atom(atom)
            chain.add_residue(residue)
        model.add_chain(chain)
    structure.add_model(model)
    path = tmp_path / "parent.pdb"
    structure.write_pdb(str(path))
    return path


def read(entry):
    return gemmi.make_structure_from_block(
        gemmi.cif.read_string(entry["mmcif"]).sole_block()
    )


def test_cdr_atoms_and_other_chains_are_physically_removed(tmp_path):
    path = source(tmp_path, chains=("H", "B"))
    entry, info = framework_template(path, "ACDEFGHIK", {2, 3, 6}, chain="H")
    assert entry["queryIndices"] == [0, 1, 4, 5, 7, 8]
    assert entry["templateIndices"] == list(range(6))
    structure = read(entry)
    assert [c.name for c in structure[0]] == ["A"]
    xs = {a.pos.x for r in structure[0]["A"] for a in r}
    assert not xs & {i * 10 + j for i in (2, 3, 6) for j in range(4)}
    assert len(structure[0]["A"]) == 6
    assert info["masked_cdr_indices"] == [2, 3, 6]


def test_masked_template_carries_a_sequence_record_for_the_kept_residues(tmp_path):
    # Boltz-2 aligns a template through _entity_poly_seq and refuses one without it.
    path = source(tmp_path, chains=("H", "B"))
    entry, _ = framework_template(path, "ACDEFGHIK", {2, 3, 6}, chain="H")
    block = gemmi.cif.read_string(entry["mmcif"]).sole_block()
    recorded = list(block.find_values("_entity_poly_seq.mon_id"))
    kept = [residue.name for residue in read(entry)[0]["A"]]
    assert recorded == kept
    assert len(recorded) == 6


def test_missing_loop_residues_do_not_shift_framework_mapping(tmp_path):
    entry, _ = framework_template(source(tmp_path, "ACFGHIK"), "ACDEFGHIK", {2, 3, 6})
    assert entry["queryIndices"] == [0, 1, 4, 5, 7, 8]
    assert gemmi.one_letter_code([r.name for r in read(entry)[0]["A"]]) == "ACFGIK"


def test_scaffold_selection_can_exclude_linker_and_terminal_positions(tmp_path):
    entry, _ = framework_template(
        source(tmp_path), "ACDEFGHIK", {2, 3}, positions={0, 1, 2, 3, 4, 5}
    )
    assert entry["queryIndices"] == [0, 1, 4, 5]


def test_template_survives_cdr_redesign_without_touching_target(tmp_path):
    entry, _ = framework_template(source(tmp_path), "ACDEFGHIK", {2, 3, 6})
    job = build(binder_sequence="ACDEFGHIK", targets=["GGG"])
    job["sequences"][0]["protein"]["templates"] = [entry]
    before = copy.deepcopy(job)
    changed = binder_job(job, "ACWWFGWIK")
    assert job == before
    assert changed["sequences"][0]["protein"]["templates"] == [entry]
    assert changed["sequences"][1:] == before["sequences"][1:]


def test_explicit_template_errors_cannot_silently_degrade(tmp_path):
    with pytest.raises(ValueError, match="Select --framework-template-chain"):
        framework_template(source(tmp_path, chains=("H", "B")), "ACDEFGHIK", {2, 3})
    with pytest.raises(ValueError, match="framework identity differs"):
        framework_template(source(tmp_path), "WCDEFGHIK", {2, 3})
    with pytest.raises(ValueError, match="nonempty framework"):
        framework_template(source(tmp_path), "ACDEFGHIK", set(range(9)))
    with pytest.raises(ValueError, match="three aligned residues"):
        framework_template(source(tmp_path), "ACDEFGHIK", set(range(2, 9)))


@pytest.mark.parametrize(
    "extra,message",
    [
        (["--model", "esmfold2"], "unsupported for: esmfold2"),
        (["--model", "esmfold2_fast"], "unsupported for: esmfold2_fast"),
        (["--cycle-template"], "cannot be combined with --cycle-template"),
        (["--workflow", "hallucination"], "Hallucination needs"),
    ],
)
def test_invalid_template_protocols_fail_before_gpu_startup(
    tmp_path, capsys, monkeypatch, extra, message
):
    from proteinhunters.workflows import generate as workflow

    original_defaults = workflow.apply_defaults

    def without_native_installation(args):
        original_defaults(args)
        for name in ("binary", "weights_root", "mpnn_python", "mpnn_entrypoint"):
            setattr(args, name, None)

    monkeypatch.setattr(workflow, "apply_defaults", without_native_installation)
    with pytest.raises(SystemExit) as exit_info:
        generate(
            [
                "--model",
                "openbind0",
                "--binder-type",
                "antibody",
                "--binder-seq",
                "ACDEFGHIK",
                "--target-seq",
                "GGG",
                "--cdr-positions",
                "3-4",
                "--framework-template",
                str(source(tmp_path)),
                "--output",
                str(tmp_path / "run"),
                *extra,
            ]
        )
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def policy_args(model="openbind0", *extra):
    return build_parser().parse_args(
        [
            "--model",
            model,
            "--binder-type",
            "antibody",
            "--output",
            "unused",
            *extra,
        ]
    )


@pytest.mark.parametrize("model", MODELS)
def test_antibody_default_requires_template_on_every_compatible_model(model):
    args = policy_args(model)
    if model in FRAMEWORK_TEMPLATE_MODELS:
        with pytest.raises(ValueError, match="defaults to single-sequence"):
            validate_antibody_template_default(args)
        args.framework_template = "parent.cif"
        validate_antibody_template_default(args)
    else:
        with pytest.raises(ValueError, match="unsupported for"):
            validate_antibody_template_default(args)
        args.no_framework_template = True
        validate_antibody_template_default(args)


def test_explicit_single_sequence_and_msa_override_the_template_default():
    validate_antibody_template_default(
        policy_args("openbind0", "--no-framework-template")
    )
    validate_antibody_template_default(
        policy_args("openbind0", "--framework-msa", "parent.a3m")
    )
    with pytest.raises(ValueError, match="conflicts"):
        validate_antibody_template_default(
            policy_args(
                "openbind0",
                "--framework-template",
                "parent.cif",
                "--no-framework-template",
            )
        )


def test_non_antibody_and_gradient_defaults_are_unchanged():
    validate_antibody_template_default(
        policy_args("openbind0", "--binder-type", "protein")
    )
    validate_antibody_template_default(policy_args("openbind0", "--workflow", "gumbel"))
    validate_antibody_template_default(policy_args("esmfold2", "--workflow", "gumbel"))
    validate_antibody_template_default(
        policy_args("esmfold2", "--workflow", "gumbel", "--cycling-init", "gaussian")
    )


@pytest.mark.parametrize(
    ("model", "extra", "unsupported"),
    [
        ("esmfold2", ["--workflow", "gumbel"], "esmfold2"),
        ("esmfold2_fast", ["--workflow", "gumbel"], "esmfold2_fast"),
        (
            "esmfold2",
            ["--workflow", "gumbel", "--cycling-init", "gaussian"],
            "esmfold2",
        ),
        (
            "openbind0",
            [
                "--workflow",
                "gumbel",
                "--cycling-init",
                "gaussian",
                "--cycle-models",
                "esmfold2",
            ],
            "esmfold2",
        ),
    ],
)
def test_explicit_framework_template_on_gumbel_rejects_unsupported_models(
    model, extra, unsupported
):
    args = policy_args(model, *extra, "--framework-template", "parent.cif")
    with pytest.raises(ValueError, match=f"unsupported for: {unsupported}"):
        validate_antibody_template_default(args)


@pytest.mark.parametrize(
    ("target_cli", "target_kwargs", "extra", "api_kwargs", "match"),
    [
        (
            ["--target-seq", "GGG"],
            {"targets": ["GGG"]},
            ["--hallucination-w-apo", "0.5"],
            {"w_apo": 0.5},
            "--hallucination-w-apo",
        ),
        (
            ["--target-seq", "GGG"],
            {"targets": ["GGG"]},
            ["--hallucination-refresh-features-every", "5"],
            {"refresh_features_every": 5},
            "--hallucination-refresh-features-every",
        ),
        (
            ["--ligand-smiles", "CCO"],
            {"ligand_smiles": ["CCO"]},
            ["--hallucination-ligand-masked-steps", "2"],
            {"ligand_masked_steps": 2},
            "--hallucination-ligand-masked-steps",
        ),
    ],
)
def test_partial_mask_antibody_hallucination_rejects_apo_and_refresh_before_gpu(
    tmp_path, capsys, target_cli, target_kwargs, extra, api_kwargs, match
):
    from proteinhunters.hallucination import hallucinate

    # CLI preflight rejects before GPU / output directory creation
    with pytest.raises(SystemExit) as stop:
        generate(
            [
                "--workflow",
                "hallucination",
                "--model",
                "boltz2",
                "--binder-type",
                "antibody",
                "--binder-seq",
                "ACDEFGHIK",
                *target_cli,
                "--cdr-positions",
                "3-4",
                "--featurizer",
                "f",
                "--gradient-binary",
                "g",
                "--output",
                str(tmp_path / "cli_run"),
                *extra,
            ]
        )
    assert stop.value.code == 2
    assert match in capsys.readouterr().err
    assert not (tmp_path / "cli_run").exists()

    # Direct Python API also fails fast before creating output or calling featurizer
    job = build(binder_sequence="ACDEFGHIK", **target_kwargs)
    with pytest.raises(ValueError, match=match):
        hallucinate(
            json.dumps(job).encode(),
            tmp_path / "api_run",
            featurizer="missing",
            gradient_binary="missing",
            weights_root=str(tmp_path),
            model="boltz2",
            seed=0,
            design_positions=[2, 3],
            **api_kwargs,
        )
    assert not (tmp_path / "api_run").exists()


def test_partial_mask_iterator_bounds_and_zero_steps(tmp_path, monkeypatch):
    import numpy as np

    from proteinhunters import hallucination as h

    job = build(binder_sequence="ACDEFGHIK", targets=["GGG"])
    raw = json.dumps(job).encode()
    seen = []

    def stub_prepare(job_bytes, output, **kwargs):
        seen.append(kwargs.get("design_positions"))
        output.mkdir(parents=True)
        mask = np.array(
            [
                1 if i in (kwargs.get("design_positions") or range(9)) else 0
                for i in range(9)
            ]
            + [0, 0, 0],
            dtype="<i4",
        )
        (output / "model.bin").write_bytes(mask.tobytes())
        (output / "model.idx").write_text(
            "m batch.tokens 12\ni batch.designMask 0 12\n"
        )
        return output, {"fixture": True}

    monkeypatch.setattr(h, "prepare_protein_design", stub_prepare)

    # Full iterator is normalized once rather than consumed twice into []
    h.hallucinate(
        raw,
        tmp_path / "iter_run",
        featurizer="stub",
        gradient_binary="stub",
        weights_root=str(tmp_path),
        model="boltz2",
        seed=0,
        steps=0,
        design_positions=(i for i in range(9)),
    )
    assert seen == [list(range(9))]

    # Zero-step control skips active-step restrictions even on partial masks
    h.hallucinate(
        raw,
        tmp_path / "zero_step_run",
        featurizer="stub",
        gradient_binary="stub",
        weights_root=str(tmp_path),
        model="boltz2",
        seed=0,
        steps=0,
        w_apo=0.5,
        refresh_features_every=5,
        design_positions=[2, 3],
    )
    assert seen[-1] == [2, 3]
    ligand_raw = json.dumps(
        build(binder_sequence="ACDEFGHIK", ligand_smiles=["CCO"])
    ).encode()
    h.hallucinate(
        ligand_raw,
        tmp_path / "zero_step_ligand_run",
        featurizer="stub",
        gradient_binary="stub",
        weights_root=str(tmp_path),
        model="boltz2",
        seed=0,
        steps=0,
        ligand_masked_steps=2,
        design_positions=[2, 3],
    )
    assert seen[-1] == [2, 3]

    # Empty or out-of-range positions fail before creating output
    for bad in ([], [0, 1, 2, 3, 4, 5, 6, 7, 99], [-1, 2]):
        out = tmp_path / f"bad_{len(bad)}_{bad[0] if bad else 'empty'}"
        with pytest.raises(ValueError, match="design_positions"):
            h.hallucinate(
                raw,
                out,
                featurizer="stub",
                gradient_binary="stub",
                weights_root=str(tmp_path),
                model="boltz2",
                seed=0,
                design_positions=bad,
            )
        assert not out.exists()


def test_partial_mask_implicit_esmfold2_refresh_preserves_fixed_and_target_rows(
    tmp_path, monkeypatch
):
    import numpy as np

    from proteinhunters import hallucination as h
    from proteinhunters import model_catalog
    from proteinhunters.design_features import EsmcSequenceFeatures, FeatureArchive

    job = build(binder_sequence="ACDEFGHIK", targets=["GGG"])
    initial_ids = np.array(
        [EsmcSequenceFeatures.TOKEN_IDS[aa] for aa in "ACDEFGHIKGGG"], dtype="<i4"
    )
    refreshed_ids = []

    def stub_prepare(job_bytes, output, **kwargs):
        positions = set(kwargs["design_positions"])
        archive = FeatureArchive.__new__(FeatureArchive)
        archive.entries = {
            "meta/tokens": ("m", 12),
            "meta/lm_rows": ("m", 12),
            "design_mask": (
                "i",
                np.array([1 if i in positions else 0 for i in range(12)], dtype="<i4"),
            ),
            "lm/token_to_row": ("i", np.arange(12, dtype="<i4")),
            "lm/ids": ("i", initial_ids.copy()),
        }
        archive.write(output)
        return output, {"fixture": True}

    class StubSession:
        supports_feature_refresh = True

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def close(self):
            pass

        def refresh_features(self, path):
            refreshed_ids.append(FeatureArchive(path).tensor("lm/ids", "i", 12).copy())
            return True

        def evaluate(self, pseudo, gradient=True, **kwargs):
            derivative = np.broadcast_to(np.arange(20, dtype=np.float32), pseudo.shape)
            return float((pseudo * derivative).sum()), derivative if gradient else None

    monkeypatch.setattr(h, "prepare_protein_design", stub_prepare)
    monkeypatch.setattr(h, "GradientSession", StubSession)
    monkeypatch.setattr(
        model_catalog,
        "local_dependencies",
        lambda root, model: [("esmc", tmp_path / "esmc" / "esmc.bin.zst", "stub")],
    )

    _, record = h.hallucinate(
        json.dumps(job).encode(),
        tmp_path / "ef2_run",
        featurizer="stub",
        gradient_binary="stub",
        weights_root=str(tmp_path),
        model="esmfold2",
        seed=0,
        steps=1,
        design_positions=[2, 3],
    )
    assert record["status"] == "completed"
    assert refreshed_ids
    for ids in refreshed_ids:
        # Fixed framework (0, 1, 4..8) and target (9..11) rows are untouched.
        assert np.array_equal(
            ids[[0, 1, 4, 5, 6, 7, 8, 9, 10, 11]],
            initial_ids[[0, 1, 4, 5, 6, 7, 8, 9, 10, 11]],
        )


def test_missing_default_scaffold_fails_before_creating_output(tmp_path, capsys):
    with pytest.raises(SystemExit) as info:
        generate(
            [
                "--model",
                "openbind0",
                "--binder-type",
                "antibody",
                "--binder-seq",
                "ACDEFGHIK",
                "--target-seq",
                "GGG",
                "--cdr-positions",
                "3-4",
                "--output",
                str(tmp_path / "run"),
                "--binary",
                "unused",
                "--weights-root",
                "unused",
                "--mpnn-python",
                "unused",
                "--mpnn-entrypoint",
                "unused",
            ]
        )
    assert info.value.code == 2
    assert "Supply --framework-template" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()
