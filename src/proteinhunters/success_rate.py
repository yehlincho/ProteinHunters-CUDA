"""Configurable design acceptance presets and small-molecule buried SASA metrics.

Keeps ``panel-v1`` as the default ProteinHunters-CUDA gate while letting users
evaluate or filter any campaign against standard thresholds from other binder
design papers (BindCraft, Protein-Hunter, RFdiffusion strict, Ligand pocket).

Can also be invoked directly to compare a finished run across all presets:
    python -m proteinhunters.success_rate runs/my-campaign
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Bondi van der Waals radii (Angstroms) for Shrake-Rupley SASA
_VDW_RADII = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "F": 1.47,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "B": 1.92,
    "SE": 1.90,
}
_WATER_PROBE = 1.4


@dataclass(frozen=True)
class SuccessPreset:
    """Named acceptance-threshold preset from ProteinHunters-CUDA or literature."""

    name: str
    reference: str
    min_iptm: float | None = None
    min_plddt: float | None = None
    min_apo_plddt: float | None = None
    max_apo_rmsd: float | None = None
    max_rg: float | None = None
    max_alanine_fraction: float | None = None
    min_ipsae: float | None = None
    min_ligand_buried_fraction: float | None = None
    max_cyclic_nc_angstrom: float | None = None
    min_cdr_contact_fraction: float | None = None


SUCCESS_PRESETS: dict[str, SuccessPreset] = {
    "panel-v1": SuccessPreset(
        name="panel-v1",
        reference="ProteinHunters-CUDA default (OpenDDE cross-validated)",
        min_iptm=0.70,
        min_apo_plddt=0.70,
        max_apo_rmsd=3.5,
        max_rg=18.5,
    ),
    "protein-hunter": SuccessPreset(
        name="protein-hunter",
        reference="Protein-Hunter (Cho et al., 2025)",
        min_iptm=0.70,
        min_plddt=0.80,
        max_apo_rmsd=2.5,
        max_alanine_fraction=0.20,
    ),
    "bindcraft": SuccessPreset(
        name="bindcraft",
        reference="BindCraft (Pacesa et al., Nature 2025)",
        min_iptm=0.50,
        min_plddt=0.80,
        max_apo_rmsd=3.5,
    ),
    "rfdiffusion-strict": SuccessPreset(
        name="rfdiffusion-strict",
        reference="RFdiffusion / Baker Lab strict self-consistency",
        min_iptm=0.80,
        min_plddt=0.85,
        min_apo_plddt=0.85,
        max_apo_rmsd=2.0,
    ),
    "ipsae-protein": SuccessPreset(
        name="ipsae-protein",
        reference="ipSAE interface gate (Dunbrack Lab / protein targets)",
        min_iptm=0.70,
        min_ipsae=0.60,
        min_apo_plddt=0.70,
        max_apo_rmsd=3.5,
    ),
    "ligand-pocket": SuccessPreset(
        name="ligand-pocket",
        reference="RFdiffusionAA / LigandMPNN deep small-molecule pocket",
        min_iptm=0.70,
        min_plddt=0.80,
        max_apo_rmsd=2.5,
        min_ligand_buried_fraction=0.80,
    ),
    "antibody-cdr": SuccessPreset(
        name="antibody-cdr",
        reference="Antibody CDR-mediated binding (majority of contacts on CDRs)",
        min_iptm=0.70,
        min_plddt=0.80,
        min_cdr_contact_fraction=0.50,
    ),
}


def get_preset(name: str) -> SuccessPreset:
    """Return a named ``SuccessPreset``, raising ``KeyError`` with valid options."""
    key = name.strip().lower()
    if key in ("tuned", "default"):
        key = "panel-v1"
    if key not in SUCCESS_PRESETS:
        valid = ", ".join(sorted(SUCCESS_PRESETS))
        raise KeyError(f"Unknown success preset {name!r}; expected one of: {valid}")
    return SUCCESS_PRESETS[key]


def _fibonacci_sphere(n_points: int = 92) -> np.ndarray:
    phi = math.pi * (3.0 - math.sqrt(5.0))
    pts = []
    for i in range(n_points):
        y = 1.0 - (i / float(n_points - 1)) * 2.0
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = phi * i
        pts.append((math.cos(theta) * r, y, math.sin(theta) * r))
    return np.asarray(pts, dtype=np.float64)


_UNIT_SPHERE = _fibonacci_sphere(92)


def measure_ligand_buriedness(cif_path: Path | str) -> dict[str, float] | None:
    """Compute Shrake-Rupley ligand buried SASA fraction, delta-SASA (A^2), and <4.5 A contacts.

    Returns ``None`` if the mmCIF contains no non-hydrogen ``HETATM`` ligand atoms
    or no polymer ``ATOM`` records.
    """
    path = Path(cif_path)
    cols: list[str] = []
    in_atom = False
    p_xyz: list[tuple[float, float, float]] = []
    p_rad: list[float] = []
    l_xyz: list[tuple[float, float, float]] = []
    l_rad: list[float] = []

    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("_atom_site."):
            cols.append(s)
            in_atom = True
            continue
        if in_atom and (s.startswith("ATOM ") or s.startswith("HETATM ")):
            toks = s.split()
            if len(toks) < len(cols):
                continue
            row = dict(zip(cols, toks))
            el = (row.get("_atom_site.type_symbol") or "C").upper()
            if el == "H":
                continue
            xyz = (
                float(row["_atom_site.Cartn_x"]),
                float(row["_atom_site.Cartn_y"]),
                float(row["_atom_site.Cartn_z"]),
            )
            rad = _VDW_RADII.get(el, 1.70) + _WATER_PROBE
            if row.get("_atom_site.group_PDB", toks[0]) == "HETATM":
                l_xyz.append(xyz)
                l_rad.append(rad)
            else:
                p_xyz.append(xyz)
                p_rad.append(rad)
        elif (
            in_atom
            and (s.startswith("#") or s.startswith("loop_"))
            and (p_xyz or l_xyz)
        ):
            break

    if not l_xyz or not p_xyz:
        return None

    p_arr = np.asarray(p_xyz, dtype=np.float64)
    p_r = np.asarray(p_rad, dtype=np.float64)
    l_arr = np.asarray(l_xyz, dtype=np.float64)
    l_r = np.asarray(l_rad, dtype=np.float64)

    def _sasa(occ_xyz: np.ndarray, occ_r: np.ndarray) -> float:
        total = 0.0
        for i in range(len(l_arr)):
            pts = l_arr[i] + l_r[i] * _UNIT_SPHERE
            d2 = np.sum((pts[:, None, :] - occ_xyz[None, :, :]) ** 2, axis=2)
            mask = d2 < (occ_r[None, :] ** 2)
            mask[:, i] = False
            exposed = int(np.sum(~np.any(mask, axis=1)))
            total += (exposed / len(_UNIT_SPHERE)) * 4.0 * math.pi * (l_r[i] ** 2)
        return total

    sasa_apo = _sasa(l_arr, l_r)
    sasa_holo = _sasa(np.vstack([l_arr, p_arr]), np.concatenate([l_r, p_r]))
    buried_frac = max(0.0, min(1.0, 1.0 - sasa_holo / max(sasa_apo, 1e-6)))
    d2_lp = np.sum((l_arr[:, None, :] - p_arr[None, :, :]) ** 2, axis=2)
    contacts_4_5a = int(np.sum(d2_lp < 4.5**2))

    return {
        "ligand_buried_fraction": round(buried_frac, 4),
        "ligand_dsasa": round(sasa_apo - sasa_holo, 2),
        "ligand_sasa_holo": round(sasa_holo, 2),
        "ligand_contacts_4_5a": contacts_4_5a,
    }


def _parse_cdr_ranges(spec: str | set[int] | list[int]) -> set[int]:
    if not isinstance(spec, str):
        return {int(p) for p in spec}
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo.strip()), int(hi.strip()) + 1))
        else:
            out.add(int(part))
    return out


def measure_cdr_contact_fraction(
    cif_path: str | Path,
    cdr_positions: str | set[int] | list[int],
    *,
    binder_chain: str = "A",
    cutoff: float = 4.5,
) -> dict[str, float | int]:
    """Measure the fraction of binder-target heavy-atom contacts located on CDR residues.

    ``cdr_positions`` uses 1-indexed residue numbers (matching ``--cdr-positions``,
    e.g. ``"26-33,51-58,97-109"``). Returns ``cdr_contact_fraction`` in ``[0, 1]``
    so callers can verify that the majority of interface contacts come from CDRs.
    """
    cdr_set = _parse_cdr_ranges(cdr_positions)
    cdr_xyz: list[list[float]] = []
    fw_xyz: list[list[float]] = []
    tgt_xyz: list[list[float]] = []

    cols: list[str] = []
    in_atom = False
    for line in (
        Path(cif_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    ):
        s = line.strip()
        if s.startswith("_atom_site."):
            in_atom = True
            cols.append(s.split()[0])
            continue
        if in_atom and (s.startswith("ATOM ") or s.startswith("HETATM ")):
            toks = s.split()
            if len(toks) < len(cols):
                continue
            row = dict(zip(cols, toks))
            el = row.get("_atom_site.type_symbol", "C").upper()
            if el == "H":
                continue
            try:
                xyz = [
                    float(row["_atom_site.Cartn_x"]),
                    float(row["_atom_site.Cartn_y"]),
                    float(row["_atom_site.Cartn_z"]),
                ]
            except (KeyError, ValueError):
                continue
            ch = row.get("_atom_site.auth_asym_id") or row.get(
                "_atom_site.label_asym_id", ""
            )
            if ch == binder_chain:
                res_s = row.get("_atom_site.label_seq_id") or row.get(
                    "_atom_site.auth_seq_id", "0"
                )
                try:
                    res_num = int(res_s)
                except ValueError:
                    res_num = -1
                if res_num in cdr_set:
                    cdr_xyz.append(xyz)
                else:
                    fw_xyz.append(xyz)
            else:
                tgt_xyz.append(xyz)
        elif (
            in_atom
            and (s.startswith("#") or s.startswith("loop_"))
            and (cdr_xyz or fw_xyz or tgt_xyz)
        ):
            break

    if not tgt_xyz or (not cdr_xyz and not fw_xyz):
        return {
            "cdr_contact_fraction": 0.0,
            "cdr_contact_atoms": 0,
            "framework_contact_atoms": 0,
            "total_contact_atoms": 0,
        }
    t_arr = np.asarray(tgt_xyz, dtype=np.float64)
    cdr_c = (
        int(
            (
                np.linalg.norm(
                    np.asarray(cdr_xyz, dtype=np.float64)[:, None, :]
                    - t_arr[None, :, :],
                    axis=-1,
                )
                < cutoff
            )
            .any(axis=1)
            .sum()
        )
        if cdr_xyz
        else 0
    )
    fw_c = (
        int(
            (
                np.linalg.norm(
                    np.asarray(fw_xyz, dtype=np.float64)[:, None, :]
                    - t_arr[None, :, :],
                    axis=-1,
                )
                < cutoff
            )
            .any(axis=1)
            .sum()
        )
        if fw_xyz
        else 0
    )
    tot = cdr_c + fw_c
    return {
        "cdr_contact_fraction": round(cdr_c / tot, 4) if tot else 0.0,
        "cdr_contact_atoms": cdr_c,
        "framework_contact_atoms": fw_c,
        "total_contact_atoms": tot,
    }


_METRIC_KEYS: dict[str, tuple[str, ...]] = {
    "iptm": ("iptm", "holo_iptm", "val_iptm", "best_iptm"),
    "plddt": ("plddt", "holo_plddt", "val_plddt", "binder_plddt", "complex_plddt"),
    "apo_plddt": ("apo_plddt", "apo_binder_plddt"),
    "apo_rmsd": (
        "apo_holo_rmsd",
        "apo_rmsd",
        "binder_apo_holo_rmsd_angstrom",
        "ca_rmsd",
        "rmsd",
    ),
    "rg": ("rg", "holo_rg", "binder_rg"),
    "ala": ("alanine_fraction", "ala_fraction", "alanine_percentage", "ala"),
    "ipsae": ("ipsae", "holo_ipsae"),
    "ligand_buried_fraction": ("ligand_buried_fraction", "f_sasa_buried"),
    "cyclic_nc_distance": ("cyclic_nc_distance", "nc_distance"),
    "cdr_contact_fraction": ("cdr_contact_fraction",),
}
_MERGE_TARGETS = {"rg": ("binder_rg", "rg"), "ala": ("ala", "alanine_fraction")}
_STRUCT_KEYS = ("structure_path", "cif_path", "cif", "holo_structure", "holo")


def _first_float(metrics: dict[str, Any], *keys: str) -> float | None:
    for k in keys:
        val = metrics.get(k)
        if val is None or val == "" or isinstance(val, bool):
            continue
        try:
            f = float(val)
        except (OverflowError, TypeError, ValueError):
            continue
        if math.isfinite(f):
            return f
    return None


def _metric_value(metrics: dict[str, Any], name: str) -> float | None:
    val = _first_float(metrics, *_METRIC_KEYS[name])
    if (
        val is None
        and name == "rg"
        and isinstance(metrics.get("radius_of_gyration"), dict)
    ):
        return _first_float(metrics["radius_of_gyration"], "rg_angstrom")
    return val


def _nonempty_strs(mapping: dict[str, Any], *keys: str) -> list[str]:
    return [
        s for k in keys if (v := mapping.get(k)) is not None and (s := str(v).strip())
    ]


def evaluate_design(
    metrics: dict[str, Any], preset: str | SuccessPreset = "panel-v1"
) -> tuple[bool, list[str]]:
    """Evaluate one design metrics dict against a ``SuccessPreset``.

    Returns ``(passed, failed_reasons)``.
    """
    spec = get_preset(preset) if isinstance(preset, str) else preset
    failures: list[str] = []

    iptm = _metric_value(metrics, "iptm")
    plddt = _metric_value(metrics, "plddt")
    apo_plddt = _metric_value(metrics, "apo_plddt")
    rmsd = _metric_value(metrics, "apo_rmsd")
    rg = _metric_value(metrics, "rg")
    ala = _metric_value(metrics, "ala")
    ipsae = _metric_value(metrics, "ipsae")
    buried = _metric_value(metrics, "ligand_buried_fraction")
    nc_dist = _metric_value(metrics, "cyclic_nc_distance")
    cdr_frac = _metric_value(metrics, "cdr_contact_fraction")

    if spec.min_iptm is not None and (iptm is None or iptm < spec.min_iptm):
        failures.append(f"iptm<{spec.min_iptm}")
    if spec.min_plddt is not None and (plddt is None or plddt < spec.min_plddt):
        failures.append(f"plddt<{spec.min_plddt}")
    if spec.min_apo_plddt is not None and (
        apo_plddt is None or apo_plddt < spec.min_apo_plddt
    ):
        failures.append(f"apo_plddt<{spec.min_apo_plddt}")
    if spec.max_apo_rmsd is not None and (rmsd is None or rmsd > spec.max_apo_rmsd):
        failures.append(f"rmsd>{spec.max_apo_rmsd}")
    if spec.max_rg is not None and rg is not None and rg > spec.max_rg:
        failures.append(f"rg>{spec.max_rg}")
    if (
        spec.max_alanine_fraction is not None
        and ala is not None
        and ala > spec.max_alanine_fraction
    ):
        failures.append(f"ala>{spec.max_alanine_fraction}")
    if spec.min_ipsae is not None and (ipsae is None or ipsae < spec.min_ipsae):
        failures.append(f"ipsae<{spec.min_ipsae}")
    if spec.min_ligand_buried_fraction is not None and (
        buried is None or buried < spec.min_ligand_buried_fraction
    ):
        failures.append(f"ligand_buried<{spec.min_ligand_buried_fraction}")
    if (
        spec.max_cyclic_nc_angstrom is not None
        and nc_dist is not None
        and nc_dist > spec.max_cyclic_nc_angstrom
    ):
        failures.append(f"cyclic_nc>{spec.max_cyclic_nc_angstrom}")
    if spec.min_cdr_contact_fraction is not None and (
        cdr_frac is None or cdr_frac < spec.min_cdr_contact_fraction
    ):
        failures.append(f"cdr_contacts<{spec.min_cdr_contact_fraction}")

    return len(failures) == 0, failures


def summarize_presets(
    records: list[dict[str, Any]], presets: list[str] | None = None
) -> dict[str, dict[str, Any]]:
    """Compute pass counts and success rates across multiple presets."""
    names = presets or list(SUCCESS_PRESETS.keys())
    out: dict[str, dict[str, Any]] = {}
    n = len(records)
    for name in names:
        spec = get_preset(name)
        passed = sum(1 for r in records if evaluate_design(r, spec)[0])
        out[name] = {
            "reference": spec.reference,
            "passed": passed,
            "total": n,
            "success_rate": round(passed / n, 4) if n else 0.0,
            "thresholds": {
                k: v
                for k, v in asdict(spec).items()
                if v is not None and k not in ("name", "reference")
            },
        }
    return out


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if path.is_file():
        with contextlib.suppress(OSError, ValueError, json.JSONDecodeError):
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    return None


def _resolve_existing_path(
    raw_path: str | Path, run_dir: Path, campaign_dir: Path | None = None
) -> Path | None:
    p = Path(raw_path)
    if campaign_dir is not None and "0_design" in p.parts:
        relocated = campaign_dir.joinpath(*p.parts[p.parts.index("0_design") :])
        if relocated.is_file():
            return relocated
    if not p.is_absolute():
        for base in (run_dir, campaign_dir):
            if base is not None and (base / p).is_file():
                return base / p
    return p if p.is_file() else None


def _metric_sig(record: dict[str, Any]) -> tuple[float | None, ...]:
    return tuple(_metric_value(record, name) for name in _METRIC_KEYS)


def _record_struct_sig(
    record: dict[str, Any],
    run_dir: Path,
    campaign_dir: Path,
    fallback_cif: Path | None = None,
) -> str | None:
    raw = _nonempty_strs(record, *_STRUCT_KEYS, "reused_fold")
    for path_str in raw:
        if (
            resolved := _resolve_existing_path(path_str, run_dir, campaign_dir)
        ) is not None:
            return str(resolved.resolve())
    if fallback_cif is not None and fallback_cif.is_file():
        return str(fallback_cif.resolve())
    return raw[0] if raw else None


def _match_candidates(
    items: list[tuple[Path | None, dict[str, Any]]],
    target_seq: str,
    run_dir: Path,
    campaign_dir: Path,
    *,
    allow_sole_without_seq: bool = False,
) -> tuple[str, tuple[Path | None, dict[str, Any]] | None]:
    if not target_seq and not allow_sole_without_seq:
        return "empty", None
    matches = (
        [it for it in items if it[1].get("seq") == target_seq] if target_seq else items
    )
    if not matches:
        return "empty", None
    if not target_seq and len(matches) > 1:
        return "ambiguous", None
    first_sig = _metric_sig(matches[0][1])
    first_struct = _record_struct_sig(
        matches[0][1], run_dir, campaign_dir, matches[0][0]
    )
    for fb, cand in matches[1:]:
        if _metric_sig(cand) != first_sig:
            return "ambiguous", None
        cand_struct = _record_struct_sig(cand, run_dir, campaign_dir, fb)
        if first_struct and cand_struct and cand_struct != first_struct:
            return "ambiguous", None
    return "ok", matches[0]


def _load_hq_index(
    campaign_dir: Path, run_dir: Path
) -> dict[tuple[str, str, str], dict[str, Any] | None]:
    by_seq: dict[tuple[str, str, str], dict[str, Any] | None] = {}
    hq_path = campaign_dir / "high_quality_designs.csv"
    if not hq_path.is_file():
        return by_seq
    with hq_path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = tuple(
                (row.get(c) or "").strip() for c in ("run_id", "cycle", "binder_seq")
            )
            if not all(key):
                continue
            if key not in by_seq:
                by_seq[key] = row
            elif by_seq[key] is not None:
                prev = by_seq[key]
                prev_struct = _record_struct_sig(prev, run_dir, campaign_dir)
                row_struct = _record_struct_sig(row, run_dir, campaign_dir)
                if _metric_sig(prev) != _metric_sig(row) or (
                    prev_struct and row_struct and prev_struct != row_struct
                ):
                    by_seq[key] = None
    return by_seq


def _merge_metrics(rec: dict[str, Any], source: dict[str, Any]) -> None:
    for name in _METRIC_KEYS:
        if _metric_value(rec, name) is None:
            val = _metric_value(source, name)
            if val is not None:
                for out_key in _MERGE_TARGETS.get(name, (name,)):
                    rec[out_key] = val


def _find_cycle_candidate(
    cycle_dir: Path, target_seq: str, run_dir: Path, campaign_dir: Path
) -> tuple[str, Path | None, dict[str, Any] | None]:
    seq = target_seq
    cycle_data = _read_json_dict(cycle_dir / "cycle.json")
    if cycle_data is not None:
        seq = seq or str(cycle_data.get("selected_sequence") or "").strip()
        raw_cands = cycle_data.get("candidates")
        if isinstance(raw_cands, list):
            items = [
                (cycle_dir / f"candidate-{i:03d}" / "holo.cif", c)
                for i, c in enumerate(raw_cands)
                if isinstance(c, dict)
            ]
            status, hit = _match_candidates(
                items,
                seq,
                run_dir,
                campaign_dir,
                allow_sole_without_seq=True,
            )
            if status == "ok" and hit is not None:
                return seq or str(hit[1].get("seq") or "").strip(), hit[0], hit[1]
            if status == "ambiguous":
                return "", None, None
    if seq and cycle_dir.is_dir():
        items = [
            (mf.parent / "holo.cif", loaded)
            for mf in sorted(cycle_dir.glob("candidate-*/metrics.json"))
            if (loaded := _read_json_dict(mf)) is not None
        ]
        status, hit = _match_candidates(items, seq, run_dir, campaign_dir)
        if status == "ok" and hit is not None:
            return seq or str(hit[1].get("seq") or "").strip(), hit[0], hit[1]
        if status == "ambiguous":
            return "", None, None
    return seq, None, None


def _load_records(run_dir: Path) -> list[dict[str, Any]]:
    csv_path = run_dir / "campaign" / "summary_all_runs.csv"
    if not csv_path.is_file():
        csv_path = run_dir / "summary_all_runs.csv"
    if not csv_path.is_file():
        return []

    campaign_dir = csv_path.parent
    hq_by_seq = _load_hq_index(campaign_dir, run_dir)
    records: list[dict[str, Any]] = []
    with csv_path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rec: dict[str, Any] = dict(row)
            best_cyc: int | None = None
            if row.get("best_cycle") not in (None, ""):
                with contextlib.suppress(TypeError, ValueError):
                    best_cyc = int(row["best_cycle"])
            if best_cyc is None or best_cyc < 0:
                records.append(rec)
                continue

            best_seq = (row.get("best_sequence") or "").strip()
            cyc_seq = (row.get(f"cycle_{best_cyc}_sequence") or "").strip()
            seq_conflict = bool(best_seq and cyc_seq and best_seq != cyc_seq)
            if not seq_conflict:
                iptm_src = (
                    (f"cycle_{best_cyc}_iptm", "best_score")
                    if row.get("selection_metric") in (None, "", "iptm")
                    else (f"cycle_{best_cyc}_iptm",)
                )
                for field, src_keys in (
                    ("iptm", iptm_src),
                    ("plddt", (f"cycle_{best_cyc}_plddt",)),
                    ("ipsae", (f"cycle_{best_cyc}_ipsae",)),
                ):
                    if _metric_value(rec, field) is None:
                        val = _first_float(row, *src_keys)
                        if val is not None:
                            rec[field] = val

            run_id = (row.get("run_id") or "").strip()
            seq = best_seq or cyc_seq
            run_subdir = next(
                (
                    d
                    for n in (f"run_{run_id}", run_id)
                    if run_id and (d := campaign_dir / "0_design" / n).is_dir()
                ),
                None,
            )

            raw_structs: list[str] = []
            fallbacks: list[Path] = []
            if best_cyc == 0 and run_subdir is not None:
                init_dir = run_subdir / "initial"
                init_metrics = _read_json_dict(init_dir / "metrics.json")
                init_seq = (
                    str(
                        init_metrics.get("seq")
                        or init_metrics.get("binder_seq")
                        or init_metrics.get("sequence")
                        or ""
                    ).strip()
                    if init_metrics is not None
                    else ""
                )
                if init_metrics is not None and not (
                    seq and init_seq and init_seq != seq
                ):
                    _merge_metrics(rec, init_metrics)
                    raw_structs.extend(
                        _nonempty_strs(init_metrics, *_STRUCT_KEYS, "reused_fold")
                    )
                if not (seq and init_seq and init_seq != seq):
                    fallbacks.extend(
                        (
                            init_dir / "holo.cif",
                            run_subdir / f"benchmark_r{run_id}_c0.cif",
                        )
                    )
            elif best_cyc >= 1 and run_subdir is not None:
                seq, fb_cif, cand = _find_cycle_candidate(
                    run_subdir / f"cycle-{best_cyc:03d}", seq, run_dir, campaign_dir
                )
                if cand is not None:
                    _merge_metrics(rec, cand)
                    raw_structs.extend(
                        _nonempty_strs(cand, *_STRUCT_KEYS, "reused_fold")
                    )
                if fb_cif is not None:
                    fallbacks.append(fb_cif)

            if (
                run_id
                and seq
                and (hq_row := hq_by_seq.get((run_id, str(best_cyc), seq))) is not None
            ):
                _merge_metrics(rec, hq_row)
                raw_structs.extend(_nonempty_strs(hq_row, *_STRUCT_KEYS))

            explicit_structs = _nonempty_strs(rec, *_STRUCT_KEYS)
            has_valid_explicit = any(
                _resolve_existing_path(sp, run_dir, campaign_dir) is not None
                for sp in explicit_structs
            )
            if not has_valid_explicit:
                chosen = (
                    next(
                        (
                            str(p)
                            for r in raw_structs
                            if (p := _resolve_existing_path(r, run_dir, campaign_dir))
                        ),
                        None,
                    )
                    or next((str(fb) for fb in fallbacks if fb.is_file()), None)
                    or (
                        raw_structs[0]
                        if (raw_structs and not explicit_structs)
                        else None
                    )
                )
                if chosen is not None:
                    rec["structure_path"] = rec["cif"] = chosen

            records.append(rec)
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a ProteinHunters-CUDA run under multiple literature success-rate presets."
    )
    parser.add_argument(
        "run_dir",
        nargs="?",
        type=Path,
        help="Campaign output directory (omit to list presets)",
    )
    parser.add_argument(
        "--preset",
        action="append",
        choices=sorted(SUCCESS_PRESETS),
        help="Preset(s) to evaluate (default: all)",
    )
    parser.add_argument(
        "--cdr-positions",
        help="1-indexed CDR ranges (e.g. 26-33,51-58,97-109) to compute cdr_contact_fraction from holo.cif",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print machine-readable JSON"
    )
    args = parser.parse_args(argv)

    if args.run_dir is None:
        if args.json:
            print(
                json.dumps({k: asdict(v) for k, v in SUCCESS_PRESETS.items()}, indent=2)
            )
        else:
            print("Available success-rate presets:")
            for name, spec in SUCCESS_PRESETS.items():
                fields = ", ".join(
                    f"{k}={v}"
                    for k, v in asdict(spec).items()
                    if v is not None and k not in ("name", "reference")
                )
                print(f"  {name:20s} | {spec.reference}\n{'':22s}   ({fields})")
        return 0

    records = _load_records(args.run_dir)
    if args.cdr_positions:
        campaign_dir = (
            args.run_dir / "campaign"
            if (args.run_dir / "campaign").is_dir()
            else args.run_dir
        )
        for rec in records:
            for sp in _nonempty_strs(rec, *_STRUCT_KEYS):
                if (
                    resolved := _resolve_existing_path(sp, args.run_dir, campaign_dir)
                ) is not None:
                    rec.update(
                        measure_cdr_contact_fraction(resolved, args.cdr_positions)
                    )
                    break
    summary = summarize_presets(records, args.preset)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Success rates for {args.run_dir} (n={len(records)}):")
        for name, info in summary.items():
            pct = info["success_rate"] * 100.0
            print(
                f"  {name:20s} | {info['passed']:3d}/{info['total']:<3d} ({pct:5.1f}%)  — {info['reference']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
