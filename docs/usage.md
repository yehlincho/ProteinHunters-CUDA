# Usage

The existing `proteinhunters-generate` and `proteinhunters-predict` command names,
Python import namespace `proteinhunters`, option aliases, score meanings, and
results CSV column order are retained. Run `proteinhunters-generate --help` for
the common grouped options and `proteinhunters-generate --help-all` for every
advanced, conditioning, and path flag. See
[skills/proteinhunters-cuda/SKILL.md](../skills/proteinhunters-cuda/SKILL.md) for
an organized quick reference by design task.

For motif scaffolding, portable contacts/pockets, dual/bispecific optimization and
automatic target MSA search with a shared cache, see the
[conditioning guide](conditioning.md). These interfaces apply to protein binders
across all 11 open models; existing model modality gates still apply.

Inputs use standard colabfold-cuda JSON: binder chain A first, followed by target components.
Supported routes include protein, antibody, DNA, and RNA binders. Unsupported
conditioning/model combinations fail validation rather than ignoring inputs.
Nucleic binders use native NAMPNN when its converted checkpoint is configured.
Otherwise supply a separate NAMPNN entrypoint through `--nampnn-entrypoint`, with
its `models/design_model/s_19137.pt` checkpoint. LigandMPNN setup does not supply
NAMPNN. A native run does not require an unused Python NAMPNN checkout.

Targets may be protein, ligand (`--ligand-ccd`/`--ligand-smiles`), DNA or RNA
(`--nucleic-seq` with `--nucleic-type`). A DNA or RNA target is read by the
cycling workflows and by hallucination, where it contributes one token per base;
ESMFold2 is the exception, reading protein chains only, and refuses one rather
than dropping it. Every design is conditioned on a target: there is no
unconditional mode.

A bonded job, such as a cyclic binder carrying `bondedAtomPairs`, is accepted
only by the hallucination workflow and only for a model measured to condition on
the bond (`BONDED_FEATURE` in `gradients.py`). Other models leave the bond out of
the features their gradient worker reads, so the design would be folded as a
linear chain under a cyclic label; those combinations fail validation instead.
The cycling workflows score through the fold binary, where the same measurement
has not been made, so they refuse a bonded job.

Modified residues are not supported anywhere; a job carrying `modifications`
fails validation.

For antibody design, supply the framework sequence and
`--binder-type antibody` with `--cdr-positions`. Positions are 1-based
inclusive indices **into the sequence you passed**, so they are not
transferable between sequences: the bundled VHH in
`examples/run_proteinhunters.py` uses `27-34,52-59,98-118`, and those numbers
are right for that chain and wrong for another one. Take them from ANARCI
(below) rather than copying an example, and
`python examples/run_proteinhunters.py --dry-run antibody_cdr` prints the whole
command without running it. Fixed identities are preserved through
optimization and redesign. Automatic CDR detection is optional and requires an
ANARCI installation; explicit ranges do not.

Antibody PercentX defaults to single-sequence antibody input with a framework
template. Supply `--framework-template parent.pdb --framework-template-chain H`;
CDR coordinates are withheld. Use `--no-framework-template` for an explicit
untemplated run, or `--framework-msa` for an explicit MSA-based alternative.
The default preserves the template
across cycles and refuses unsupported backends.

Omit `--cdr-positions` and ANARCI numbers the chain and returns the loops as
sequence indices, printed before the run starts. `--cdr-definition` selects which
CDR definition is applied: `imgt` (default), `kabat`, `chothia`, `martin` or
`north`. `--cdr-scheme` is accepted as the former name of the same flag.

The definitions disagree about where a loop ends, and the choice decides which
residues are redesigned, so it is a design choice rather than a formatting one.
On trastuzumab's heavy chain, CDR1 is `GFNIKDTY` under IMGT, `DTYIH` under Kabat,
`GFNIKDT` under Chothia and `AASGFNIKDTYIH` under North. North is drawn from
structural contacts rather than sequence variability, which makes its loops the
widest; that is usually what interface work wants.

A definition is written in a numbering, which is not always its own name: North's
boundaries are Chothia positions, so detection numbers in Chothia and cuts with
the North table. Everything else is read in the numbering it is named for. The
ranges returned are sequence indices either way, so the numbering is an internal
step and never reaches the command line.

ANARCI itself publishes no CDR boundaries - it numbers only - so these tables are
this project's own. They are checked against AbNumber and RFantibody, and against
Germinal's declared nanobody layout, in `tests/test_antibody_crossref.py`.

ANARCI runs `hmmscan`, so HMMER must be on `PATH`; when it is absent, or the
sequence is not recognised as an antibody domain, the run stops with the reason
rather than guessing ranges.
For positive-cycle antibody runs on protein-only targets (ligand and nucleic
targets take precedence for `ligand_mpnn`), `--mpnn-model auto` uses
ABMPNN when a non-empty converted native checkpoint (`abmpnn.bin` alongside its
native startup blob) or `abmpnn.pt` in LigandMPNN's `model_params/` directory is
present; otherwise it warns on `stderr` and falls back to `soluble_mpnn`.
Passing `--mpnn-model abmpnn` explicitly with `--cycles > 0` requires those
weights and fails fast before starting GPU workers if neither is installed.

Model identifiers include `boltz2`, `rosettafold3`, `opendde`,
`intellifold2`, `openbind0`, `mol1`, `chai1`, `esmfold2`, and
`esmfold2_fast`. ESMFold2 uses `cf-ef2`; the others use `cf-af3`, and the CLI picks
between them from the model, so `--binary` is only needed for a binary that sits
outside the checkout. The same applies to `--weights-root`, `--mpnn-python`,
`--mpnn-entrypoint`, `--featurizer` and `--gradient-binary`: an explicit flag wins,
then the environment variable, then the checkout's own layout. Model recognition
is separate from support for each design workflow. The CLIs enforce current model
restrictions, required language-model dependencies, and supported conditioning.

By default, prediction uses the native mixed-precision path. `--exact` selects
FP32 scoring. Workflow budgets, optimizer schedules, seeds, and quality thresholds
are explicit options; changing them changes the experiment.

`--retention standard` avoids redundant structure copies. `--retention debug`
retains diagnostic artifacts. `PH_KEEP_CONFIDENCES=1` retains native per-token
confidence arrays for later rescoring. Neither retention setting changes acceptance.

Native MPNN is used automatically when its binary and converted startup checkpoint
are present. Set paths with `--mpnn-native` and `--mpnn-native-weights`, or select
Torch explicitly with `--no-mpnn-native`.
Separately obtained ABMPNN and NAMPNN checkpoints can be converted with the
native source's `mpnn/convert_weights.py`; use checkpoint-specific blob names.
When the required native checkpoint is absent, the configured resident Torch
worker is the fallback. Model weights are not bundled with the package.

`tools/setup_mpnn.sh` now prepares native ProteinMPNN, SolubleMPNN and LigandMPNN
checkpoints and the periodic table when the native source is available. To repeat
the verified conversion for an existing setup:

```sh
.venv-mpnn/bin/python tools/convert_mpnn.py
```

Use `--designs 10` in one generation command to share predictor and MPNN startup
across ten designs. Separate commands start new workers. Hallucination loads a
gradient worker per design; compatible ESMFold2 feature updates retain its weights.

Treat accepted designs as computational candidates requiring independent validation.
Failed attempts and rejected designs remain part of the reported campaign denominator.
