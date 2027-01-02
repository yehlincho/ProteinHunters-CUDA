---
name: proteinhunters-cuda
description: Organized design skills, model capability gates, and CLI options for ProteinHunters-CUDA (Protein-Hunter cycling, Gumbel cycling, BoltzDesign1 hallucination, and open-model independent validation).
---

# ProteinHunters-CUDA: Organized Skills & Options

Use this guide as a quick reference for choosing a design workflow, picking a
supported designer model, running any design modality, and navigating
`proteinhunters-generate`, `proteinhunters-predict`, and `proteinhunters-doctor`.

## 1. Preflight & Discovery

Always check local prerequisites before launching a GPU campaign:

```sh
proteinhunters-doctor --model boltz2 --workflow cycling --gpu 0
proteinhunters-doctor --list-models
python examples/run_proteinhunters.py
python examples/run_proteinhunters.py --dry-run protein_binder
```

* `proteinhunters-generate --help` — grouped common options for everyday runs.
* `proteinhunters-generate --help-all` — every advanced, conditioning, acceptance, and path option.
* `proteinhunters-predict --help` — independent or self-refolding validation options.
* `proteinhunters-doctor --help` — installation and hardware prerequisite checks.

---

## 2. Choosing Method (`--workflow`) and Designer (`--model`)

Every generation run explicitly selects both `--workflow` (design method) and `--model` (structure model):

| `--workflow` | Method | Default budget | Best starting point |
|---|---|---|---|
| `cycling` *(default; alias `percent_x`)* | Protein-Hunter cycling starting from masked `X` sequence + MPNN | 8 cycles (draw 8 MPNN, refold top 2) | General binder cycling across all 11 open models |
| `gumbel` | Same cycling loop as `cycling`, differing only in initial state (Gumbel-softmax profile) | 8 cycles (draw 8 MPNN, refold top 2) | Supported on 8 open models (all except `chai1`) |
| `hallucination` | BoltzDesign1 distogram gradient search + MPNN + independent validation | 50 steps, LR `0.2` (`--hallucination-steps 125` for full BoltzDesign1 schedule) | Add `--hallucination-recipe panel-v1` for per-model presets |

### Model Capability Gates (`proteinhunters-doctor --list-models`)

| Model (`--model`) | `cycling` | `gumbel` | `hallucination` | `--cyclic` (wrapped relpos) | Nucleic targets |
|---|:---:|:---:|:---:|:---:|:---:|
| `boltz2` | Yes | Yes | Yes | Yes | Yes |
| `opendde` | Yes | Yes | Yes | Yes | Yes |
| `intellifold2` | Yes | Yes | Yes | Yes | Yes |
| `openbind0` | Yes | Yes | Yes | Yes | Yes |
| `rosettafold3` | Yes | Yes | Yes | — | Yes |
| `mol1` | Yes | Yes | Yes | — | Yes |
| `chai1` | Yes | — | Yes | — | Yes |
| `esmfold2` | Yes | Yes | Yes | — | — *(protein only)* |
| `esmfold2_fast` | Yes | Yes | Yes | — | — *(protein only)* |

---

## 3. Organized Design Skills (Recipes by Task)

### A. De Novo Target Modalities

* **Protein binder (cycling):** example `protein_binder`
  ```sh
  proteinhunters-generate --workflow cycling --model boltz2 \
    --target-seq "$TARGET" --binder-length 100 --designs 3 --gpu 0 --output runs/protein
  ```
* **Protein binder (hallucination with `panel-v1` preset):** example `hallucination`
  ```sh
  proteinhunters-generate --workflow hallucination --hallucination-recipe panel-v1 \
    --model boltz2 --target-seq "$TARGET" --binder-length 120 --designs 3 --gpu 0 --output runs/halluc
  ```
  *Full-length BoltzDesign1 schedule:* add `--hallucination-steps 125` (default is `50`; see [docs/performance.md](../../docs/performance.md)).
* **Multimer protein target:** repeat `--target-seq` or colon-separate (`CHAIN1:CHAIN2`); example `multimer_target`.
* **Small-molecule binder:** pass `--ligand-ccd SAM` or `--ligand-smiles "..."` (repeatable); example `small_molecule`.
  ```sh
  proteinhunters-generate --workflow hallucination --hallucination-recipe panel-v1 \
    --model boltz2 --ligand-ccd SAM --binder-length 150 --designs 3 --gpu 0 --output runs/sam
  ```
* **DNA or RNA target:** pass `--nucleic-seq` with `--nucleic-type dna` or `rna` (all-atom models only; `esmfold2` refuses nucleic targets); examples `dna_target`, `rna_target`.
* **DNA or RNA binder:** pass `--binder-type dna` or `rna` (requires native NAMPNN or `--nampnn-entrypoint`).

### B. Antibody, Cyclic Peptide & Binder Refinement

* **Antibody / VHH CDR redesign:** pass `--binder-type antibody`, `--binder-seq`, and `--framework-template` (with `--framework-template-chain` for multi-chain files). Supply 1-based `--cdr-positions`, or omit it to auto-number with ANARCI (`--cdr-definition imgt|kabat|chothia|martin|north`); example `antibody_cdr`.
  ```sh
  proteinhunters-generate --workflow cycling --model boltz2 \
    --target-seq "$TARGET" --binder-seq "$VHH" --binder-type antibody \
    --cdr-positions 27-34,52-59,98-118 \
    --framework-template examples/design/vhh-framework.cif --framework-template-chain A \
    --gpu 0 --output runs/antibody
  ```
* **Cyclic peptide binder:** add `--cyclic` with one of the 4 cyclic-qualified open models (`boltz2`, `opendde`, `intellifold2`, `openbind0`); example `cyclic`.
* **Refine an existing binder:** pass `--binder-seq` instead of `--binder-length`; example `refine_binder`.

### C. Constrained & Multi-Target Design

* **Motif scaffolding:** `--motif-structure`, `--motif-chain`, `--motif-residues`, optional `--motif-positions`, `--motif-rmsd-threshold`; example `motif_scaffold`.
* **Interface contacts & pockets:** repeatable `--contact A:10,B:25@8` and `--pocket B:20-25@8`, weighted by `--restraint-weight`.
* **Dual-target or bispecific binders:** pass multiple `--target-seq` chains with `--target-objective dual` or `bispecific` (plus optional `--target-groups` and `--interface-distance`); examples `dual_target`, `bispecific`.
* **Target structural template:** attach a target mmCIF via `--target-template` (and optional `--target-template-chain`).

### D. Independent Validation (`proteinhunters-predict`)

Re-score exported designs (`exports/design-000`) in holo and apo forms (default validator: `opendde`):

```sh
proteinhunters-predict --design runs/halluc/exports/design-000 \
  --model opendde --output runs/opendde-validation
```

* **Default evaluator:** `opendde` (OpenDDE 1.1.0, Apache 2.0, all-atom, cyclic + explicit bonds).
* **Fast protein-only backup & other open validators:** `--model esmfold2` / `esmfold2_fast` (fast protein-only), `--model openfold3` (`openbind0`, Apache 2.0, ~2× faster), or `--model boltz2` (MIT); override `panel-v1`'s post-MPNN validator with `--cycle-models`.
* Use `--exact` for FP32 scoring.

---

## 4. Organized CLI Option Groups (`proteinhunters-generate`)

`proteinhunters-generate --help` shows the common options across groups 1–6;
`proteinhunters-generate --help-all` reveals all 9 groups:

| Section | Visibility | Key Options |
|---|---|---|
| **1. `run and output`** | `--help` *(core)* / `--help-all` | `--workflow`, `--model`, `--output`, `--designs`, `--seed`, `--gpu`, `--exact`, `--retention`, `--fold-workers` |
| **2. `target and binder`** | `--help` | `--input`, `--target-seq`, `--ligand-ccd`, `--ligand-smiles`, `--nucleic-seq`, `--nucleic-type`, `--binder-length`, `--binder-seq`, `--binder-type`, `--cyclic` |
| **3. `target MSAs`** | `--help` (`--msa-mode`) / `--help-all` | `--msa-mode`, `--msa-cache`, `--no-msa-cache`, `--msa-refresh`, `--msa-server`, `--msa-timeout` |
| **4. `cycling (Protein-Hunter)`** | `--help` *(core)* / `--help-all` | `--cycles`, `--mpnn-draws`, `--mpnn-samples`, `--percent-x`, `--gumbel-scale`, `--generation-recycles`, `--cycle-models`, `--cycle-template`, `--apo-select` |
| **5. `hallucination (BoltzDesign1)`** | `--help` *(core)* / `--help-all` | `--hallucination-recipe`, `--hallucination-steps`, `--hallucination-lr`, `--hallucination-optimizer`, `--hallucination-precision`, `--hallucination-w-intra`, `--hallucination-w-inter`, `--hallucination-w-apo`, `--no-fix-interface` |
| **6. `antibody and CDRs`** | `--help` *(core)* / `--help-all` | `--cdr-positions`, `--cdr-definition`, `--cdr-percent-x`, `--framework-template`, `--framework-template-chain`, `--no-framework-template`, `--framework-msa` |
| **7. `target objectives and structural requirements`** | `--help-all` | `--target-objective`, `--target-groups`, `--contact`, `--pocket`, `--motif-structure`, `--motif-residues`, `--target-template` |
| **8. `sequence design`** | `--help-all` | `--mpnn-model`, `--mpnn-temperature`, `--omit-AA`, `--exclude-P`, `--high-iptm-threshold`, `--high-plddt-threshold`, `--apo-check`, `--apo-rmsd-threshold`, `--apo-plddt-threshold`, `--binder-rg-threshold` |
| **9. `binaries and paths`** | `--help-all` | `--binary`, `--weights-root`, `--mpnn-native`, `--no-mpnn-native`, `--mpnn-python`, `--mpnn-entrypoint`, `--gradient-binary`, `--featurizer` |
