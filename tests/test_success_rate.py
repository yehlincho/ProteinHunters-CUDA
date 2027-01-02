"""Unit tests for literature success-rate presets and ligand buriedness."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from proteinhunters.success_rate import (
    SUCCESS_PRESETS,
    _load_records,
    evaluate_design,
    get_preset,
    main,
    measure_cdr_contact_fraction,
    measure_ligand_buriedness,
    summarize_presets,
)


def test_default_panel_v1_and_literature_presets():
    assert "panel-v1" in SUCCESS_PRESETS
    assert {
        "protein-hunter",
        "bindcraft",
        "rfdiffusion-strict",
        "ipsae-protein",
        "ligand-pocket",
        "antibody-cdr",
    } <= set(SUCCESS_PRESETS)

    good = {
        "iptm": 0.86,
        "plddt": 0.90,
        "apo_plddt": 0.88,
        "apo_holo_rmsd": 1.6,
        "rg": 14.2,
        "ipsae": 0.72,
        "alanine_fraction": 0.12,
        "ligand_buried_fraction": 0.84,
        "cdr_contact_fraction": 0.78,
    }
    for name in SUCCESS_PRESETS:
        ok, reasons = evaluate_design(good, name)
        assert ok, f"{name} unexpectedly failed: {reasons}"

    weak = {
        "iptm": 0.55,
        "plddt": 0.82,
        "apo_plddt": 0.65,
        "apo_holo_rmsd": 3.1,
        "rg": 16.0,
    }
    assert evaluate_design(weak, "bindcraft")[0] is True
    assert evaluate_design(weak, "panel-v1")[0] is False
    assert evaluate_design(weak, "rfdiffusion-strict")[0] is False

    summary = summarize_presets([good, weak])
    assert summary["bindcraft"]["passed"] == 2
    assert summary["panel-v1"]["passed"] == 1


def test_unknown_preset_raises():
    with pytest.raises(KeyError):
        get_preset("nonexistent-paper")


def test_measure_ligand_buriedness_synthetic_cif(tmp_path: Path):
    # Ligand atom at origin surrounded by 6 protein carbon atoms at +/-3.2 A (deep pocket)
    cif = tmp_path / "pocket.cif"
    cif.write_text(
        "data_test\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.type_symbol\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "HETATM C 0.0 0.0 0.0\n"
        "ATOM C 3.2 0.0 0.0\n"
        "ATOM C -3.2 0.0 0.0\n"
        "ATOM C 0.0 3.2 0.0\n"
        "ATOM C 0.0 -3.2 0.0\n"
        "ATOM C 0.0 0.0 3.2\n"
        "ATOM C 0.0 0.0 -3.2\n"
        "#\n",
        encoding="utf-8",
    )
    res = measure_ligand_buriedness(cif)
    assert res is not None
    assert res["ligand_buried_fraction"] > 0.70
    assert res["ligand_dsasa"] > 0.0
    assert res["ligand_contacts_4_5a"] == 6


def test_measure_cdr_contact_fraction_synthetic_cif(tmp_path: Path):
    cif = tmp_path / "vhh.cif"
    cif.write_text(
        "data_test\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.type_symbol\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "ATOM C A 28 0.0 0.0 3.5\n"
        "ATOM C A 29 1.0 0.0 3.5\n"
        "ATOM C A 100 0.0 1.0 3.5\n"
        "ATOM C A 10 0.0 0.0 3.8\n"
        "ATOM C A 12 20.0 20.0 20.0\n"
        "ATOM C B 1 0.0 0.0 0.0\n"
        "#\n",
        encoding="utf-8",
    )
    res = measure_cdr_contact_fraction(cif, "26-33,97-109")
    assert res["cdr_contact_atoms"] == 3
    assert res["framework_contact_atoms"] == 1
    assert res["cdr_contact_fraction"] == 0.75
    assert evaluate_design({"iptm": 0.85, "plddt": 0.90, **res}, "antibody-cdr")[0]
    assert not evaluate_design(
        {"iptm": 0.85, "plddt": 0.90, "cdr_contact_fraction": 0.25}, "antibody-cdr"
    )[0]


def _write_cdr_cif(path: Path, *, cdr_dominant: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    res_ids = (28, 29, 100, 10) if cdr_dominant else (28, 10, 11, 12)
    atoms = "".join(f"ATOM C A {r} {i}.0 0.0 3.5\n" for i, r in enumerate(res_ids))
    path.write_text(
        "data_test\nloop_\n_atom_site.group_PDB\n_atom_site.type_symbol\n"
        "_atom_site.auth_asym_id\n_atom_site.label_seq_id\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
        f"{atoms}ATOM C B 1 0.0 0.0 0.0\n#\n",
        encoding="utf-8",
    )
    return path


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)


def _write_json(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _run_row(
    rid: int, cyc: int, seq: str = "", iptm: float = 0.85, **extra: object
) -> dict[str, object]:
    row: dict[str, object] = {"run_id": str(rid), "best_cycle": str(cyc)}
    if seq:
        row["best_sequence"] = seq
    if cyc >= 0:
        row[f"cycle_{cyc}_iptm"] = str(iptm)
        row.setdefault(f"cycle_{cyc}_plddt", "0.89")
        row.setdefault(f"cycle_{cyc}_ipsae", "0.68")
    row.update(extra)
    return row


def _cand(seq: str, **kw: object) -> dict[str, object]:
    return {"seq": seq, "iptm": 0.85, "plddt": 0.89, "ipsae": 0.68, **kw}


def _hq_row(rid: int, cyc: int, seq: str, **kw: object) -> dict[str, object]:
    return {
        "run_id": str(rid),
        "cycle": str(cyc),
        "binder_seq": seq,
        "iptm": "0.87",
        "apo_plddt": "0.86",
        "apo_rmsd": "1.5",
        **kw,
    }


def test_evaluate_design_predict_aliases_nested_rg_and_plddt_precedence():
    rec: dict[str, object] = {
        "iptm": 0.84,
        "complex_plddt": 0.89,
        "apo_binder_plddt": 0.86,
        "binder_apo_holo_rmsd_angstrom": 1.75,
        "radius_of_gyration": {"rg_angstrom": 15.0},
        "ipsae": 0.68,
        "alanine_percentage": 0.14,
    }
    for preset in (
        "panel-v1",
        "protein-hunter",
        "bindcraft",
        "rfdiffusion-strict",
        "ipsae-protein",
    ):
        assert evaluate_design(rec, preset)[0], preset

    assert (
        "rmsd>3.5"
        in evaluate_design({**rec, "binder_apo_holo_rmsd_angstrom": 4.2}, "panel-v1")[1]
    )
    assert (
        "rg>18.5"
        in evaluate_design(
            {**rec, "radius_of_gyration": {"rg_angstrom": 25.0}}, "panel-v1"
        )[1]
    )
    assert (
        "ala>0.2"
        in evaluate_design({**rec, "alanine_percentage": 0.25}, "protein-hunter")[1]
    )
    assert (
        "ala>0.2"
        in evaluate_design(
            {**rec, "alanine_percentage": None, "ala": 0.24}, "protein-hunter"
        )[1]
    )
    assert (
        "plddt<0.8" in evaluate_design({**rec, "complex_plddt": 0.72}, "bindcraft")[1]
    )
    # Backward-compatible precedence: binder_plddt before complex_plddt when plddt absent
    assert (
        "plddt<0.8"
        in evaluate_design(
            {**rec, "binder_plddt": 0.70, "complex_plddt": 0.92}, "bindcraft"
        )[1]
    )
    assert evaluate_design(
        {**rec, "binder_plddt": 0.88, "complex_plddt": 0.65}, "bindcraft"
    )[0]


def test_cli_campaign_layout_relocation_and_cdr_positions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    camp = tmp_path / "campaign"
    droot = camp / "0_design"
    # Run 0: second candidate wins in cycle-002; passes all presets (injected ligand burial)
    r0_cif = _write_cdr_cif(droot / "run_0/cycle-002/candidate-001/holo.cif")
    _write_json(
        droot / "run_0/cycle-002/cycle.json",
        {
            "cycle": 2,
            "selected_sequence": "SEQ0_WIN",
            "candidates": [
                _cand(
                    "SEQ0_LOSE",
                    iptm=0.60,
                    apo_plddt=0.50,
                    apo_rmsd=6.0,
                    binder_rg=22.0,
                    ala=0.35,
                ),
                _cand(
                    "SEQ0_WIN",
                    cif=str(r0_cif),
                    iptm=0.88,
                    plddt=0.91,
                    ipsae=0.72,
                    apo_plddt=0.87,
                    apo_rmsd=1.5,
                    binder_rg=14.8,
                    ala=0.10,
                    ligand_buried_fraction=0.85,
                ),
            ],
        },
    )
    # Run 1: non-HQ; fails panel-v1 (rg=19.2) & protein-hunter (rmsd=2.9); positive CDR pass
    # must rebase a relocated relative nonstandard path (no candidate-000/holo.cif exists)
    _write_cdr_cif(droot / "run_1/cycle-001/shared_reused.cif")
    _write_json(
        droot / "run_1/cycle-001/cycle.json",
        {
            "cycle": 1,
            "selected_sequence": "SEQ1_WIN",
            "candidates": [
                _cand(
                    "SEQ1_WIN",
                    cif="runs/old/campaign/0_design/run_1/cycle-001/shared_reused.cif",
                    iptm=0.79,
                    plddt=0.85,
                    ipsae=0.66,
                    apo_plddt=0.76,
                    apo_rmsd=2.9,
                    binder_rg=19.2,
                    ala=0.15,
                )
            ],
        },
    )
    _write_rows(
        camp / "summary_all_runs.csv",
        [
            _run_row(
                0, 2, "SEQ0_WIN", 0.88, cycle_2_plddt="0.91", cycle_2_ipsae="0.72"
            ),
            _run_row(
                1, 1, "SEQ1_WIN", 0.79, cycle_1_plddt="0.85", cycle_1_ipsae="0.66"
            ),
            _run_row(2, -1),
        ],
    )
    _write_rows(
        camp / "high_quality_designs.csv",
        [
            _hq_row(
                0,
                2,
                "SEQ0_WIN",
                structure_path=str(r0_cif),
                iptm="0.88",
                ipsae="0.72",
                binder_plddt="0.91",
                complex_plddt="0.91",
                apo_plddt="0.87",
                alanine_percentage="0.10",
            )
        ],
    )
    assert main([str(tmp_path), "--cdr-positions", "26-33,97-109", "--json"]) == 0
    s = json.loads(capsys.readouterr().out)
    assert (s["panel-v1"]["total"], s["panel-v1"]["passed"]) == (3, 1)
    assert (s["ipsae-protein"]["passed"], s["bindcraft"]["passed"]) == (2, 2)
    assert (s["protein-hunter"]["passed"], s["ligand-pocket"]["passed"]) == (1, 1)
    assert s["antibody-cdr"]["passed"] == 2


def test_cross_candidate_isolation_ambiguous_and_empty_cycle_json(tmp_path: Path):
    camp, droot = tmp_path / "campaign", tmp_path / "campaign/0_design"
    # Run 0: CSV has no sequence col; cycle.json picks SEQ_A (no apo); HQ has SEQ_B (passing apo)
    _write_json(
        droot / "run_0/cycle-001/cycle.json",
        {
            "cycle": 1,
            "selected_sequence": "SEQ_A",
            "candidates": [_cand("SEQ_A", binder_rg=14.0)],
        },
    )
    # Run 1: empty cycle.json ({}) falls through to candidate-001/metrics.json
    _write_json(droot / "run_1/cycle-001/cycle.json", {})
    _write_json(
        droot / "run_1/cycle-001/candidate-001/metrics.json",
        _cand("SEQ_FALL", apo_plddt=0.84, apo_rmsd=1.6, binder_rg=14.5),
    )
    # Run 2: conflicting duplicate candidates for SEQ_DUP are skipped as ambiguous
    _write_json(
        droot / "run_2/cycle-001/cycle.json",
        {
            "cycle": 1,
            "selected_sequence": "SEQ_DUP",
            "candidates": [
                _cand("SEQ_DUP", apo_plddt=0.85, apo_rmsd=1.5, binder_rg=14.0),
                _cand("SEQ_DUP", apo_plddt=0.45, apo_rmsd=5.5, binder_rg=14.0),
            ],
        },
    )
    _write_rows(
        camp / "summary_all_runs.csv",
        [
            _run_row(0, 1),
            _run_row(1, 1, "SEQ_FALL"),
            _run_row(2, 1, "SEQ_DUP"),
            _run_row(3, 1, "SEQ_HQ"),
        ],
    )
    _write_rows(
        camp / "high_quality_designs.csv",
        [
            _hq_row(0, 1, "SEQ_B", iptm="0.89", apo_plddt="0.90", apo_rmsd="1.1"),
            _hq_row(3, 1, "SEQ_HQ", apo_rmsd="1.4", alanine_percentage="0.11"),
        ],
    )
    recs = _load_records(camp)
    assert [evaluate_design(r, "panel-v1")[0] for r in recs] == [
        False,
        True,
        False,
        True,
    ]


def test_cli_cycles_zero_pure_hallucination_layout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    camp, droot = tmp_path / "campaign", tmp_path / "campaign/0_design"
    _write_cdr_cif(droot / "run_0/initial/holo.cif")
    _write_json(
        droot / "run_0/initial/metrics.json",
        _cand("VHH0", apo_plddt=0.82, apo_rmsd=1.8, binder_rg=15.2, ala=0.11),
    )
    _write_cdr_cif(droot / "run_1/initial/holo.cif")
    _write_rows(
        camp / "summary_all_runs.csv",
        [_run_row(0, 0, "VHH0"), _run_row(1, 0, "VHH1", 0.81)],
    )
    assert not (camp / "high_quality_designs.csv").exists()
    assert main([str(tmp_path), "--cdr-positions", "26-33,97-109", "--json"]) == 0
    s = json.loads(capsys.readouterr().out)
    assert (
        s["antibody-cdr"]["passed"],
        s["panel-v1"]["passed"],
        s["ipsae-protein"]["passed"],
    ) == (2, 1, 1)


def test_standalone_csv_fallback_override_and_stale_struct_alias(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    valid_cif = _write_cdr_cif(tmp_path / "local.cif")
    _write_rows(
        tmp_path / "summary_all_runs.csv",
        [
            {
                "run_id": "0",
                "best_cycle": "1",
                "iptm": "0.83",
                "plddt": "0.88",
                "apo_plddt": "0.85",
                "apo_rmsd": "1.9",
                "rg": "15.1",
                "alanine_fraction": "0.10",
                "ipsae": "0.69",
                "structure_path": "/missing/stale.cif",
                "cif_path": valid_cif.name,
            },
            {
                "run_id": "1",
                "best_cycle": "1",
                "iptm": "0.55",
                "plddt": "0.82",
                "apo_plddt": "0.60",
                "apo_rmsd": "3.0",
                "rg": "16.5",
            },
        ],
    )
    assert main([str(tmp_path), "--cdr-positions", "26-33,97-109", "--json"]) == 0
    s = json.loads(capsys.readouterr().out)
    assert (
        s["panel-v1"]["passed"],
        s["bindcraft"]["passed"],
        s["antibody-cdr"]["passed"],
    ) == (1, 2, 1)

    ovr = tmp_path / "override"
    _write_json(
        ovr / "campaign/0_design/run_0/cycle-001/cycle.json",
        {
            "cycle": 1,
            "selected_sequence": "SEQOVR",
            "candidates": [
                _cand("SEQOVR", apo_plddt=0.90, apo_rmsd=5.0, binder_rg=25.0, ala=0.40)
            ],
        },
    )
    _write_rows(
        ovr / "campaign/summary_all_runs.csv",
        [
            {
                "run_id": "0",
                "best_cycle": "1",
                "best_sequence": "SEQOVR",
                "iptm": "0.84",
                "plddt": "0.89",
                "apo_rmsd": "1.2",
                "rg": "14.0",
                "ala_fraction": "0.08",
            }
        ],
    )
    recs = _load_records(ovr)
    assert (recs[0]["apo_rmsd"], recs[0]["rg"], recs[0]["ala_fraction"]) == (
        "1.2",
        "14.0",
        "0.08",
    )
    assert recs[0]["apo_plddt"] == pytest.approx(0.90)
    assert (
        evaluate_design(recs[0], "panel-v1")[0]
        and evaluate_design(recs[0], "protein-hunter")[0]
    )


def test_sequence_boundaries_conflicting_structures_and_stale_csv_fallback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    camp, droot = tmp_path / "campaign", tmp_path / "campaign/0_design"
    # Run 0 (cycle 0): summary seq SEQ_A disagrees with initial/metrics.json seq SEQ_B -> skip merge
    _write_cdr_cif(droot / "run_0/initial/holo.cif")
    _write_json(
        droot / "run_0/initial/metrics.json",
        _cand("SEQ_B", apo_plddt=0.90, apo_rmsd=1.0, binder_rg=14.0, ala=0.05),
    )
    # Run 1 (cycle 1): no sequence in CSV and no selected_sequence -> partial candidate dir must not win
    _write_json(droot / "run_1/cycle-001/cycle.json", {})
    _write_json(
        droot / "run_1/cycle-001/candidate-001/metrics.json",
        _cand("SEQ_SOLE", apo_plddt=0.90, apo_rmsd=1.0, binder_rg=14.0, ala=0.05),
    )
    # Run 2 (cycle 1): equal scores on duplicate SEQ_TIE with conflicting CIFs -> ambiguous
    cif_a = _write_cdr_cif(droot / "run_2/cycle-001/candidate-000/holo.cif")
    cif_b = _write_cdr_cif(droot / "run_2/cycle-001/candidate-001/holo.cif")
    _write_json(
        droot / "run_2/cycle-001/cycle.json",
        {
            "cycle": 1,
            "selected_sequence": "SEQ_TIE",
            "candidates": [
                _cand(
                    "SEQ_TIE",
                    cif=str(cif_a),
                    apo_plddt=0.88,
                    apo_rmsd=1.2,
                    binder_rg=14.0,
                ),
                _cand(
                    "SEQ_TIE",
                    cif=str(cif_b),
                    apo_plddt=0.88,
                    apo_rmsd=1.2,
                    binder_rg=14.0,
                ),
            ],
        },
    )
    # Run 3 (cycle 1): stale nonempty CSV structure_path falls through to valid artifact CIF
    r3_cif = _write_cdr_cif(droot / "run_3/cycle-001/candidate-000/holo.cif")
    _write_json(
        droot / "run_3/cycle-001/cycle.json",
        {
            "cycle": 1,
            "selected_sequence": "SEQ_STALE",
            "candidates": [
                _cand(
                    "SEQ_STALE",
                    cif=str(r3_cif),
                    apo_plddt=0.86,
                    apo_rmsd=1.4,
                    binder_rg=14.5,
                )
            ],
        },
    )
    _write_rows(
        camp / "summary_all_runs.csv",
        [
            _run_row(0, 0, "SEQ_A"),
            _run_row(1, 1),
            _run_row(2, 1, "SEQ_TIE"),
            _run_row(3, 1, "SEQ_STALE", structure_path="/missing/stale.cif"),
        ],
    )
    recs = _load_records(camp)
    assert [evaluate_design(r, "panel-v1")[0] for r in recs] == [
        False,
        False,
        False,
        True,
    ]
    assert recs[3]["structure_path"] == str(r3_cif)
    assert main([str(tmp_path), "--cdr-positions", "26-33,97-109", "--json"]) == 0
    s = json.loads(capsys.readouterr().out)
    assert (s["panel-v1"]["total"], s["panel-v1"]["passed"]) == (4, 1)
    assert s["antibody-cdr"]["passed"] == 1


def test_first_float_rejects_bool_inf_overflow_and_skips_conflicting_cycle_seq(
    tmp_path: Path,
):
    from proteinhunters.success_rate import _first_float

    assert _first_float({"iptm": True}, "iptm") is None
    assert _first_float({"iptm": float("inf")}, "iptm") is None
    assert _first_float({"iptm": float("-inf")}, "iptm") is None
    assert _first_float({"iptm": 10**400}, "iptm") is None
    assert (
        _first_float({"iptm": True, "best_score": 0.85}, "iptm", "best_score") == 0.85
    )

    camp = tmp_path / "campaign"
    _write_rows(
        camp / "summary_all_runs.csv",
        [
            {
                "run_id": "0",
                "best_cycle": "1",
                "best_sequence": "SEQ_A",
                "cycle_1_sequence": "SEQ_B",
                "cycle_1_iptm": "0.95",
                "cycle_1_plddt": "0.95",
                "cycle_1_ipsae": "0.85",
            }
        ],
    )
    recs = _load_records(camp)
    assert len(recs) == 1
    assert "iptm" not in recs[0] and "plddt" not in recs[0] and "ipsae" not in recs[0]
    assert not evaluate_design(recs[0], "panel-v1")[0]
