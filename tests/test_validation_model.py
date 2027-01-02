"""Exercise model selection through the prediction CLI without starting CUDA."""

import hashlib
import json
from argparse import Namespace
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import pytest

from proteinhunters.workflows import generate, predict


class WorkerSelected(Exception):
    pass


@pytest.mark.parametrize(
    ("origin", "options", "expected_model", "expected_role"),
    [
        ("boltz2", [], "opendde", "auto"),
        ("openbind0", [], "opendde", "auto"),
        ("opendde", [], "opendde", "auto"),
        ("boltz2", ["--role", "independent"], "opendde", "independent"),
        (
            "boltz2",
            ["--role", "independent", "--model", "openfold3"],
            "openbind0",
            "independent",
        ),
        (
            "boltz2",
            ["--role", "independent", "--model", "openbind0"],
            "openbind0",
            "independent",
        ),
        ("opendde", ["--role", "independent"], "opendde", "independent"),
        (
            "boltz2",
            ["--role", "independent", "--model", "openbind0"],
            "openbind0",
            "independent",
        ),
        (
            "boltz2",
            ["--role", "independent", "--model", "chai1"],
            "chai1",
            "independent",
        ),
        ("boltz2", ["--role", "self"], "boltz2", "self"),
    ],
)
def test_predict_selects_default_or_explicit_model(
    tmp_path, monkeypatch, origin, options, expected_model, expected_role
):
    design = tmp_path / "design"
    design.mkdir()
    (design / "configuration.json").write_text(
        json.dumps({"recipe": {"model": origin}})
    )
    output = tmp_path / "prediction"

    def worker(binary, weights, model, **kwargs):
        assert model == expected_model
        raise WorkerSelected

    monkeypatch.setattr(predict, "NativeSession", worker)
    with pytest.raises(WorkerSelected):
        predict.main(
            [
                "--design",
                str(design),
                "--output",
                str(output),
                "--binary",
                "test-predictor",
                "--weights-root",
                "test-weights",
                *options,
            ]
        )
    invocation = json.loads((output / "invocation.json").read_text())
    assert invocation["model"] == expected_model
    assert invocation["role"] == expected_role


@pytest.mark.parametrize(
    ("origin", "expected_role"), [("boltz2", "independent"), ("opendde", "self")]
)
def test_default_validator_refold_records_the_role_for_each_origin(
    tmp_path, origin, expected_role
):
    fixture = Path(__file__).resolve().parents[1] / "examples" / "design"
    for name in ("prediction_input.json", "generated.fasta"):
        copyfile(fixture / name, tmp_path / name)
    config = json.loads((fixture / "configuration.json").read_text())
    config["model"] = origin
    (tmp_path / "configuration.json").write_text(json.dumps(config))

    validator = predict.select_validation_model([tmp_path], None, "auto")
    _, _, _, _, record = predict.check_design(tmp_path, validator, "auto")
    assert record["prediction_model"] == "opendde"
    assert record["role"] == expected_role
    if expected_role == "self":
        validator = predict.select_validation_model([tmp_path], None, "independent")
        with pytest.raises(ValueError, match="cannot perform independent validation"):
            predict.check_design(tmp_path, validator, "independent")


def test_an_unknown_validation_model_lists_the_available_ones(tmp_path, capsys):
    design = tmp_path / "design"
    design.mkdir()
    (design / "configuration.json").write_text(
        json.dumps({"recipe": {"model": "boltz2"}})
    )
    with pytest.raises(SystemExit) as stop:
        predict.main(
            [
                "--design",
                str(design),
                "--output",
                str(tmp_path / "prediction"),
                "--role",
                "independent",
                "--model",
                "no_such_model",
            ]
        )
    assert stop.value.code == 2
    error = capsys.readouterr().err.rsplit("error:", 1)[-1]
    assert "unknown --model 'no_such_model'" in error
    assert "opendde" in error


def _minimal_job(seq="ACDE"):
    return {
        "sequences": [
            {"protein": {"id": "A", "sequence": seq}},
            {"protein": {"id": "B", "sequence": "EFGH"}},
        ]
    }


def _target_hash(job):
    return hashlib.sha256(
        json.dumps(job["sequences"][1:], sort_keys=True).encode()
    ).hexdigest()


def test_tuned_export_preserves_scoring_provenance_and_blocks_self_as_independent(
    tmp_path,
):
    job = _minimal_job("ACDE")
    accepted = [
        {
            "run_id": "0",
            "cycle": 1,
            "binder_seq": "ACDE",
            "binder_length": 4,
            "scoring_model": "opendde",
            "involved_models": ["boltz2", "opendde"],
        }
    ]
    exported = generate.export_designs(
        tmp_path, job, accepted, _target_hash(job), "boltz2"
    )
    design = Path(exported[0])

    # Direct role checks first so regressions fail immediately on the role decision
    _, _, _, _, val_auto = predict.check_design(design, "opendde", "auto")
    assert val_auto["role"] == "self"
    assert val_auto["originating_model"] == "boltz2"
    assert val_auto["involved_models"] == ["boltz2", "opendde"]

    # Explicit --role self is permitted for a non-origin cycle scorer
    _, _, _, _, val_self = predict.check_design(design, "opendde", "self")
    assert val_self["role"] == "self"

    with pytest.raises(
        ValueError,
        match=r"cannot perform independent validation.*involved models: boltz2, opendde",
    ):
        predict.check_design(design, "opendde", "independent")

    _, _, _, _, val_ind = predict.check_design(design, "chai1", "independent")
    assert val_ind["role"] == "independent"
    assert val_ind["involved_models"] == ["boltz2", "opendde"]

    with pytest.raises(ValueError, match="cannot perform self validation"):
        predict.check_design(design, "chai1", "self")

    cfg = json.loads((design / "configuration.json").read_text())
    assert cfg["model"] == "boltz2"
    assert cfg["scoring_model"] == "opendde"
    assert cfg["involved_models"] == ["boltz2", "opendde"]


@pytest.mark.parametrize("cycle1_carries_forward", [True, False])
def test_one_design_cycle_models_lineage_and_export_independence(
    tmp_path, monkeypatch, cycle1_carries_forward
):
    job = _minimal_job("AAA")
    args = Namespace(
        output=tmp_path,
        model="boltz2",
        cycle_models=["opendde", "chai1"],
        workflow="cycling",
        cycles=2,
        mpnn_samples=1,
        mpnn_draws=1,
        generation_recycles=1,
        percent_x=0,
        seed=0,
        binder_type="protein",
        mpnn_python="python",
        mpnn_entrypoint="mpnn.py",
        apo_check=False,
        high_iptm_threshold=0.7,
        high_plddt_threshold=0.7,
        max_alanine_percentage=0.5,
        binder_rg_threshold=18.5,
    )
    rgs = {}

    class Worker:
        def __init__(self, model):
            self.model = model

        def predict(self, raw, output, **kwargs):
            seq = json.loads(raw)["sequences"][0]["protein"]["sequence"]
            output.mkdir(parents=True)
            cif = output / "model.cif"
            cif.write_text("synthetic")
            rgs[str(cif)] = (
                25.0 if (seq == "DDD" and not cycle1_carries_forward) else 14.0
            )
            return {
                "structure": str(cif),
                "provenance": {"client_seconds": 0.01},
                "metrics": {"iptm": 0.85, "plddt": 0.90, "ipsae": 0.70},
            }

    cycle_seqs = iter([["DDD"], ["EEE"]])
    monkeypatch.setattr(
        generate,
        "redesign",
        lambda *a, **kw: (next(cycle_seqs), {"seconds": 0.01}),
    )
    monkeypatch.setattr(
        generate,
        "publish_fold",
        lambda result, *a, **kw: (result["structure"], result["metrics"]),
    )
    monkeypatch.setattr(
        generate,
        "binder_rg",
        lambda path, seq: {"rg_angstrom": rgs[str(Path(path))]},
    )

    folders = {m: Worker(m) for m in ("boltz2", "opendde", "chai1")}
    _, _, accepted = generate.one_design(
        args, job, 0, folders, SimpleNamespace(environment={})
    )
    exported = [
        Path(p)
        for p in generate.export_designs(
            tmp_path, job, accepted, _target_hash(job), "boltz2"
        )
    ]

    if cycle1_carries_forward:
        assert len(accepted) == 2
        assert accepted[0]["scoring_model"] == "opendde"
        assert accepted[0]["involved_models"] == ["boltz2", "opendde"]
        assert accepted[1]["scoring_model"] == "chai1"
        assert accepted[1]["involved_models"] == ["boltz2", "opendde", "chai1"]

        # Cycle 1 export: chai1 has not touched it yet, so chai1 is still independent
        assert (
            predict.check_design(exported[0], "chai1", "independent")[4]["role"]
            == "independent"
        )
        with pytest.raises(ValueError, match="cannot perform independent validation"):
            predict.check_design(exported[0], "opendde", "independent")

        # Cycle 2 export: both opendde (carried forward) and chai1 (scored) are involved
        for involved in ("boltz2", "opendde", "chai1"):
            with pytest.raises(
                ValueError, match="cannot perform independent validation"
            ):
                predict.check_design(exported[1], involved, "independent")
        val_c2 = predict.check_design(exported[1], "protenix1", "independent")[4]
        assert val_c2["role"] == "independent"
        assert val_c2["involved_models"] == ["boltz2", "opendde", "chai1"]
    else:
        # Cycle 1 had no selected winner (rg=25 > 18.5), so opendde must not pollute Cycle 2
        assert len(accepted) == 1
        assert accepted[0]["cycle"] == 2
        assert accepted[0]["scoring_model"] == "chai1"
        assert accepted[0]["involved_models"] == ["boltz2", "chai1"]
        val_c2 = predict.check_design(exported[0], "opendde", "independent")[4]
        assert val_c2["role"] == "independent"
        assert val_c2["involved_models"] == ["boltz2", "chai1"]
        with pytest.raises(ValueError, match="cannot perform independent validation"):
            predict.check_design(exported[0], "chai1", "independent")


def test_legacy_configuration_without_involved_models_remains_compatible(tmp_path):
    fixture = Path(__file__).resolve().parents[1] / "examples" / "design"
    for name in ("prediction_input.json", "generated.fasta"):
        copyfile(fixture / name, tmp_path / name)
    base_cfg = json.loads((fixture / "configuration.json").read_text())
    legacy = {
        "recipe": {"model": "boltz2"},
        "target_components_unchanged_sha256": base_cfg[
            "target_components_unchanged_sha256"
        ],
    }
    (tmp_path / "configuration.json").write_text(json.dumps(legacy))
    assert predict.involved_models(legacy) == ["boltz2"]

    val = predict.check_design(tmp_path, "opendde", "independent")[4]
    assert val["role"] == "independent"
    assert val["involved_models"] == ["boltz2"]

    # Legacy assessment_model field is also recognized as involved
    legacy_assessed = {**legacy, "assessment_model": "opendde"}
    (tmp_path / "configuration.json").write_text(json.dumps(legacy_assessed))
    assert predict.involved_models(legacy_assessed) == ["boltz2", "opendde"]
    with pytest.raises(ValueError, match="cannot perform independent validation"):
        predict.check_design(tmp_path, "opendde", "independent")

    # Whitespace-only origin and malformed involved_models must fail closed
    (tmp_path / "configuration.json").write_text(json.dumps({**legacy, "model": "   "}))
    with pytest.raises(ValueError, match="must identify its originating model"):
        predict.check_design(tmp_path, "opendde", "independent")

    for bad in ({"bad": 1}, "opendde", ["boltz2", "   "], ["boltz2", 123]):
        (tmp_path / "configuration.json").write_text(
            json.dumps({**legacy, "involved_models": bad})
        )
        with pytest.raises(ValueError, match="involved_models"):
            predict.check_design(tmp_path, "opendde", "independent")

    # Padded string names are normalized cleanly
    (tmp_path / "configuration.json").write_text(
        json.dumps(
            {
                **legacy,
                "model": " boltz2 ",
                "involved_models": [" boltz2 ", " opendde "],
            }
        )
    )
    assert predict.check_design(tmp_path, "opendde", "auto")[4]["role"] == "self"


def test_predict_target_msa_modes_and_offline_guards(tmp_path):
    from proteinhunters.msa import MSASearch

    job = {
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": "ACDE",
                    "unpairedMsa": "",
                    "pairedMsa": "",
                    "templates": [],
                }
            },
            {
                "protein": {
                    "id": "B",
                    "sequence": "EFGH",
                    "unpairedMsa": ">q\nEFGH\n>h1\nEFGH\n",
                    "pairedMsa": ">p\nEFGH\n",
                    "unpairedMsaPath": "target.a3m",
                    "templates": [],
                }
            },
        ]
    }
    saved_job, saved_info = predict.prepare_target_msa_validation(
        job, Namespace(msa_mode="saved"), tmp_path
    )
    assert saved_job == job
    assert saved_info == {"target_msa_mode": "saved"}

    single_job, single_info = predict.prepare_target_msa_validation(
        job, Namespace(msa_mode="single"), tmp_path
    )
    assert single_info == {"target_msa_mode": "single"}
    assert single_job["sequences"][1]["protein"]["unpairedMsa"] == ""
    assert single_job["sequences"][1]["protein"]["pairedMsa"] == ""
    assert "unpairedMsaPath" not in single_job["sequences"][1]["protein"]
    assert job["sequences"][1]["protein"]["unpairedMsa"] == ">q\nEFGH\n>h1\nEFGH\n"

    # Populate MSA cache and verify cache-only lookup fills missing target MSA without network
    cache = tmp_path / "msa-cache"
    search = MSASearch(None, cache=cache, allow_remote=False)
    identity = search.identity("EFGH")
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    a3m = ">q\nEFGH\n>hit\nEFGH\n"
    entry_path = cache / key[:2] / f"{key}.json"
    entry_path.parent.mkdir(parents=True, exist_ok=True)
    entry_path.write_text(
        json.dumps(
            {
                "identity": identity,
                "a3m": a3m,
                "sha256": hashlib.sha256(a3m.encode()).hexdigest(),
            }
        )
    )
    bare_job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "ACDE", "unpairedMsa": ""}},
            {"protein": {"id": "B", "sequence": "EFGH", "unpairedMsa": ""}},
        ]
    }
    args = Namespace(
        msa_mode="cache-only",
        offline=True,
        msa_search_binary=None,
        msa_cache=cache,
        msa_server="https://api.colabfold.com",
        msa_database_id="colabfold-current",
        msa_timeout=60.0,
        msa_refresh=False,
    )
    cached_job, cached_info = predict.prepare_target_msa_validation(
        bare_job, args, tmp_path / "run1"
    )
    assert cached_job["sequences"][1]["protein"]["unpairedMsa"] == a3m
    assert cached_job["sequences"][0]["protein"]["unpairedMsa"] == ""
    assert cached_info["target_msa_mode"] == "cache-only"
    assert cached_info["target_msas"][0]["cache_hit"] is True

    # Cache miss in cache-only mode fails closed
    miss_job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "ACDE", "unpairedMsa": ""}},
            {
                "protein": {
                    "id": "B",
                    "sequence": "WXYZ".replace("Z", "A"),
                    "unpairedMsa": "",
                }
            },
        ]
    }
    with pytest.raises(RuntimeError, match="Offline/cache-only MSA mode"):
        predict.prepare_target_msa_validation(miss_job, args, tmp_path / "run2")

    # Contradictory CLI flags fail closed
    with pytest.raises(ValueError, match="cannot be combined with --msa-mode search"):
        predict.validate_msa_options(
            Namespace(msa_mode="search", offline=True, msa_refresh=False)
        )
    with pytest.raises(
        ValueError, match="cannot be combined with --msa-mode cache-only"
    ):
        predict.validate_msa_options(
            Namespace(msa_mode="cache-only", offline=False, msa_refresh=True)
        )
    with pytest.raises(ValueError, match="requires --msa-mode auto or search"):
        predict.validate_msa_options(
            Namespace(msa_mode="saved", offline=False, msa_refresh=True)
        )


def _write_metrics(path, raw_text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(raw_text)
    return str(path)


def _row(src, metrics=None, *, complete=True, secondary=False, error=None):
    out = {
        "source": str(src),
        "complete": complete,
        "template_free_secondary": secondary,
    }
    if metrics is not None:
        out["metrics"] = metrics
    if error is not None:
        out["error"] = error
    return out


def _stub_children(monkeypatch, handler):
    real_main = predict.main

    def fake_main(argv=None):
        if argv and "--models" in argv:
            return real_main(argv)
        sub_args = predict.build_parser().parse_args(argv)
        return handler(sub_args, list(argv))

    monkeypatch.setattr(predict, "main", fake_main)
    return real_main


def test_multi_validator_retains_partial_rows_and_quorum_on_failure(
    tmp_path, monkeypatch
):
    d0, d1, out = tmp_path / "d0", tmp_path / "d1", tmp_path / "multi"

    def handler(sub, _argv):
        sub.output.mkdir(parents=True)
        if sub.model == "opendde":
            m0 = _write_metrics(
                sub.output / "d0/m.json", '{"iptm": 0.8, "binder_plddt": 0.9}'
            )
            m1 = _write_metrics(
                sub.output / "d1/m.json", '{"iptm": 0.7, "binder_plddt": 0.85}'
            )
            predict.write(
                sub.output / "summary.json",
                {"all_complete": True, "rows": [_row(d0, m0), _row(d1, m1)]},
            )
            return
        m0 = _write_metrics(
            sub.output / "d0/m.json", '{"iptm": 0.9, "binder_plddt": 0.8}'
        )
        predict.write(
            sub.output / "summary.json",
            {
                "all_complete": False,
                "rows": [_row(d0, m0), _row(d1, complete=False, error="OOM")],
            },
        )
        raise RuntimeError("One or more predictions failed; partial evidence retained")

    run = _stub_children(monkeypatch, handler)
    with pytest.raises(RuntimeError, match="partial evidence retained"):
        run(
            [
                "--design",
                str(d0),
                "--design",
                str(d1),
                "--output",
                str(out),
                "--models",
                "opendde,chai1",
            ]
        )

    summary = json.loads((out / "summary.json").read_text())
    assert summary["all_complete"] is False
    by_src = {r["source"]: r for r in summary["consensus"]}
    assert by_src[str(d0)]["validators_completed"] == 2
    assert by_src[str(d0)]["quorum_complete"] is True
    assert by_src[str(d0)]["mean_iptm"] == pytest.approx(0.85)
    assert by_src[str(d0)]["min_iptm"] == pytest.approx(0.80)
    assert by_src[str(d0)]["mean_binder_plddt"] == pytest.approx(0.85)
    assert by_src[str(d1)]["validators_completed"] == 1
    assert by_src[str(d1)]["quorum_complete"] is False


@pytest.mark.parametrize("clean_code", [0, None])
def test_multi_validator_handles_clean_and_nonzero_system_exit(
    tmp_path, monkeypatch, clean_code
):
    d0 = tmp_path / "d0"

    # Clean SystemExit(0)/SystemExit(None) with readable summary succeeds
    def clean_handler(sub, _argv):
        sub.output.mkdir(parents=True)
        m0 = _write_metrics(
            sub.output / "d0/m.json", '{"iptm": 0.84, "binder_plddt": 0.88}'
        )
        predict.write(
            sub.output / "summary.json", {"all_complete": True, "rows": [_row(d0, m0)]}
        )
        if sub.model == "opendde":
            raise SystemExit(clean_code)

    out_ok = tmp_path / f"clean_{clean_code}"
    run = _stub_children(monkeypatch, clean_handler)
    run(["--design", str(d0), "--output", str(out_ok), "--models", "opendde,chai1"])
    ok_summary = json.loads((out_ok / "summary.json").read_text())
    assert ok_summary["all_complete"] is True
    assert ok_summary["consensus"][0]["quorum_complete"] is True

    # Nonzero SystemExit(2) continues to next validator and records failure
    called = []

    def fail_handler(sub, _argv):
        called.append(sub.model)
        if sub.model == "opendde":
            raise SystemExit(2)
        sub.output.mkdir(parents=True)
        m0 = _write_metrics(
            sub.output / "d0/m.json", '{"iptm": 0.84, "binder_plddt": 0.88}'
        )
        predict.write(
            sub.output / "summary.json", {"all_complete": True, "rows": [_row(d0, m0)]}
        )

    out_err = tmp_path / f"err_{clean_code}"
    run = _stub_children(monkeypatch, fail_handler)
    with pytest.raises(RuntimeError, match="partial evidence retained"):
        run(
            ["--design", str(d0), "--output", str(out_err), "--models", "opendde,chai1"]
        )
    assert called == ["opendde", "chai1"]
    err_summary = json.loads((out_err / "summary.json").read_text())
    assert err_summary["all_complete"] is False
    assert "2" in err_summary["per_validator"]["opendde"]["error"]
    assert err_summary["consensus"][0]["per_model_iptm"] == {"chai1": 0.84}


@pytest.mark.parametrize(
    ("bad_json", "expected_field"),
    [
        ("{corrupt", "metrics"),
        ('{"iptm": NaN, "binder_plddt": 0.8}', "iptm"),
        ('{"iptm": 0.8, "binder_plddt": Infinity}', "binder_plddt"),
        (f'{{"iptm": {"9" * 401}, "binder_plddt": 0.8}}', "iptm"),
        ('{"iptm": true, "binder_plddt": 0.8}', "iptm"),
        ('{"iptm": 1.5, "binder_plddt": 0.8}', "iptm"),
    ],
)
def test_multi_validator_rejects_corrupt_or_out_of_range_scores_without_aborting(
    tmp_path, monkeypatch, bad_json, expected_field
):
    d0, out = tmp_path / "d0", tmp_path / "corrupt"

    def handler(sub, _argv):
        sub.output.mkdir(parents=True)
        text = (
            bad_json
            if sub.model == "opendde"
            else '{"iptm": 0.82, "binder_plddt": 0.87}'
        )
        m0 = _write_metrics(sub.output / "d0/m.json", text)
        predict.write(
            sub.output / "summary.json", {"all_complete": True, "rows": [_row(d0, m0)]}
        )

    run = _stub_children(monkeypatch, handler)
    with pytest.raises(RuntimeError, match="partial evidence retained"):
        run(["--design", str(d0), "--output", str(out), "--models", "opendde,chai1"])

    summary = json.loads((out / "summary.json").read_text())
    assert summary["all_complete"] is False
    expected_iptms = (
        {"opendde": 0.8, "chai1": 0.82}
        if expected_field == "binder_plddt"
        else {"chai1": 0.82}
    )
    assert summary["consensus"][0]["per_model_iptm"] == expected_iptms
    if expected_field == "binder_plddt":
        assert summary["consensus"][0]["mean_binder_plddt"] == pytest.approx(0.87)
    assert any(
        e["validator"] == "opendde" and e["field"] == expected_field
        for e in summary["metric_errors"]
    )


def test_multi_validator_legitimate_null_score_keeps_all_complete_without_quorum(
    tmp_path, monkeypatch
):
    d0, out = tmp_path / "d0", tmp_path / "null_iptm"

    def handler(sub, _argv):
        sub.output.mkdir(parents=True)
        text = (
            '{"iptm": null, "binder_plddt": 0.85}'
            if sub.model == "opendde"
            else '{"iptm": 0.82, "binder_plddt": 0.87}'
        )
        m0 = _write_metrics(sub.output / "d0/m.json", text)
        predict.write(
            sub.output / "summary.json", {"all_complete": True, "rows": [_row(d0, m0)]}
        )

    run = _stub_children(monkeypatch, handler)
    run(["--design", str(d0), "--output", str(out), "--models", "opendde,chai1"])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["all_complete"] is True
    assert "metric_errors" not in summary
    assert summary["consensus"][0]["validators_completed"] == 1
    assert summary["consensus"][0]["quorum_complete"] is False
    assert summary["consensus"][0]["mean_binder_plddt"] == pytest.approx(0.86)


def test_multi_validator_forwards_binary_and_warns_on_mixed_families(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.delenv("PROTEINHUNTERS_CUDA_BINARY", raising=False)
    d0 = tmp_path / "d0"
    seen_argvs = []

    def handler(sub, argv):
        seen_argvs.append(argv)
        sub.output.mkdir(parents=True)
        m0 = _write_metrics(
            sub.output / "d0/m.json", '{"iptm": 0.82, "binder_plddt": 0.87}'
        )
        predict.write(
            sub.output / "summary.json", {"all_complete": True, "rows": [_row(d0, m0)]}
        )

    run = _stub_children(monkeypatch, handler)
    run(
        [
            "--design",
            str(d0),
            "--output",
            str(tmp_path / "same"),
            "--models",
            "opendde,chai1",
            "--binary",
            "/custom/cf-af3",
        ]
    )
    assert len(seen_argvs) == 2
    assert all("--binary" in a and "/custom/cf-af3" in a for a in seen_argvs)
    assert capsys.readouterr().err == ""

    # Mixed EF2 + AF3 families with shared --binary warns clearly on stderr
    run(
        [
            "--design",
            str(d0),
            "--output",
            str(tmp_path / "mixed"),
            "--models",
            "opendde,esmfold2",
            "--binary",
            "/custom/cf-af3",
        ]
    )
    assert "mixes ESMFold2 and AF3-family" in capsys.readouterr().err

    # Without --binary, child invocations omit --binary so apply_defaults resolves per model
    seen_argvs.clear()
    run(
        [
            "--design",
            str(d0),
            "--output",
            str(tmp_path / "default"),
            "--models",
            "opendde,esmfold2",
        ]
    )
    assert all("--binary" not in a for a in seen_argvs)
    assert capsys.readouterr().err == ""


def test_parse_validation_models_warning_behavior(capsys):
    assert predict.parse_validation_models("openfold3", None) == ["openbind0"]
    assert capsys.readouterr().err == ""

    assert predict.parse_validation_models(None, "openfold3,openbind0") == ["openbind0"]
    err = capsys.readouterr().err
    assert "openfold3->openbind0" in err and "deduplicated" in err

    assert predict.parse_validation_models(None, "boltz2,boltz2") == ["boltz2"]
    assert "deduplicated" in capsys.readouterr().err

    assert predict.parse_validation_models(None, "opendde,chai1") == [
        "opendde",
        "chai1",
    ]
    assert capsys.readouterr().err == ""


def test_multi_validator_template_free_secondary_failure_keeps_primary_consensus(
    tmp_path, monkeypatch
):
    d0, out = tmp_path / "d0", tmp_path / "multi_tf"

    def handler(sub, _argv):
        sub.output.mkdir(parents=True)
        m_p = _write_metrics(
            sub.output / "d0/m.json",
            '{"iptm": 0.86, "binder_plddt": 0.9}'
            if sub.model == "opendde"
            else '{"iptm": 0.8, "binder_plddt": 0.9}',
        )
        if sub.model == "opendde":
            m_s = _write_metrics(
                sub.output / "d0/tf.json", '{"iptm": 0.5, "binder_plddt": 0.6}'
            )
            predict.write(
                sub.output / "summary.json",
                {
                    "all_complete": True,
                    "rows": [_row(d0, m_p), _row(d0, m_s, secondary=True)],
                },
            )
            return
        predict.write(
            sub.output / "summary.json",
            {
                "all_complete": False,
                "rows": [
                    _row(d0, m_p),
                    _row(d0, complete=False, secondary=True, error="tf failed"),
                ],
            },
        )
        raise RuntimeError("One or more predictions failed; partial evidence retained")

    run = _stub_children(monkeypatch, handler)
    with pytest.raises(RuntimeError, match="partial evidence retained"):
        run(
            [
                "--design",
                str(d0),
                "--output",
                str(out),
                "--models",
                "opendde,chai1",
                "--template-free-check",
            ]
        )

    summary = json.loads((out / "summary.json").read_text())
    assert summary["all_complete"] is False
    c0 = summary["consensus"][0]
    assert c0["validators_completed"] == 2 and c0["quorum_complete"] is True
    assert c0["per_model_iptm"] == {"opendde": 0.86, "chai1": 0.80}


def test_multi_validator_rejects_malformed_child_summary_and_sanitizes_nan(
    tmp_path, monkeypatch
):
    d0 = tmp_path / "d0"

    # Case 1: child claims all_complete=True with rows=None
    out1 = tmp_path / "multi_null_rows"

    def handler_null_rows(sub, _argv):
        sub.output.mkdir(parents=True)
        if sub.model == "opendde":
            m = _write_metrics(
                sub.output / "d0/m.json", '{"iptm": 0.84, "binder_plddt": 0.9}'
            )
            predict.write(
                sub.output / "summary.json",
                {"all_complete": True, "rows": [_row(d0, m)]},
            )
        else:
            predict.write(
                sub.output / "summary.json", {"all_complete": True, "rows": None}
            )

    run = _stub_children(monkeypatch, handler_null_rows)
    with pytest.raises(RuntimeError, match="partial evidence retained"):
        run(["--design", str(d0), "--output", str(out1), "--models", "opendde,chai1"])
    s1 = json.loads((out1 / "summary.json").read_text())
    assert s1["all_complete"] is False
    assert s1["per_validator"]["chai1"]["all_complete"] is False
    assert "rows" in s1["per_validator"]["chai1"]["error"]
    assert s1["consensus"][0]["per_model_iptm"] == {"opendde": 0.84}
    assert s1["consensus"][0]["quorum_complete"] is False

    # Case 2: child summary contains an unrelated NaN (strict allow_nan=False write must succeed)
    out2 = tmp_path / "multi_child_nan"

    def handler_child_nan(sub, _argv):
        sub.output.mkdir(parents=True)
        m = _write_metrics(
            sub.output / "d0/m.json", '{"iptm": 0.82, "binder_plddt": 0.88}'
        )
        if sub.model == "opendde":
            predict.write(
                sub.output / "summary.json",
                {"all_complete": True, "rows": [_row(d0, m)]},
            )
        else:
            row = {**_row(d0, m), "unrelated_stat": float("nan")}
            (sub.output / "summary.json").write_text(
                json.dumps({"all_complete": True, "rows": [row]}, allow_nan=True)
            )

    run = _stub_children(monkeypatch, handler_child_nan)
    with pytest.raises(RuntimeError, match="partial evidence retained"):
        run(["--design", str(d0), "--output", str(out2), "--models", "opendde,chai1"])
    s2 = json.loads((out2 / "summary.json").read_text())
    assert s2["all_complete"] is False
    assert s2["per_validator"]["chai1"]["all_complete"] is False
    assert "non-finite" in s2["per_validator"]["chai1"]["error"]
    assert s2["per_validator"]["chai1"]["rows"][0]["unrelated_stat"] == "nan"
    assert s2["consensus"][0]["per_model_iptm"] == {"opendde": 0.82, "chai1": 0.82}

    # Case 3: unhashable source ([]), string template_free_secondary ("false"), and empty metrics ({})
    out3 = tmp_path / "multi_bad_row_types"

    def handler_bad_rows(sub, _argv):
        sub.output.mkdir(parents=True)
        if sub.model == "opendde":
            m_empty = _write_metrics(sub.output / "d0/m.json", "{}")
            predict.write(
                sub.output / "summary.json",
                {"all_complete": True, "rows": [_row(d0, m_empty)]},
            )
        else:
            m = _write_metrics(
                sub.output / "d0/m.json", '{"iptm": 0.81, "binder_plddt": 0.89}'
            )
            predict.write(
                sub.output / "summary.json",
                {
                    "all_complete": True,
                    "rows": [
                        {"source": [], "complete": True, "metrics": str(m)},
                        {
                            "source": str(d0),
                            "complete": True,
                            "template_free_secondary": "false",
                            "metrics": str(m),
                        },
                    ],
                },
            )

    run = _stub_children(monkeypatch, handler_bad_rows)
    with pytest.raises(RuntimeError, match="partial evidence retained"):
        run(["--design", str(d0), "--output", str(out3), "--models", "opendde,chai1"])
    s3 = json.loads((out3 / "summary.json").read_text())
    assert s3["all_complete"] is False
    assert "malformed row fields" in s3["per_validator"]["chai1"]["error"]
    assert any(
        e["validator"] == "opendde" and "non-empty" in e["error"]
        for e in s3["metric_errors"]
    )
    assert s3["consensus"][0]["per_model_iptm"] == {}
