# Scripts reference

What each script does and what it takes. See the [root README](../README.md)
for an overview and setup; see `scripts/archive/README.md` and
`scripts/data_processing/archive/README.md` for retired scripts.

Each `.sh` is a SLURM wrapper that runs the matching `.py` inside a Singularity
container. **The wrappers carry absolute cluster paths and SLURM account names
that you will need to edit.** The Python scripts take ordinary arguments and
can be run directly.

---

## Generation

### `scripts/generate_thor.py` — generate variants from a FASTA
The main entry point for using a trained model. Self-contained: it computes
ESM-1v per-position likelihoods inline, so no TFRecord preprocessing is needed.
Writes a FASTA of variants plus per-variant metrics (generator NLL, ESM NLL,
predicted temperature), and optionally a JSONL of softmax distributions.

| Argument | |
|---|---|
| `--run_dir` | **required.** Trained run directory, containing `config.yaml` and `weights/epoch_<n>/` |
| `--fasta` *or* `--sequence` | input sequences, or a single raw sequence |
| `--weights` | weights directory *relative to `--run_dir`* — `weights_85` for a downloaded model, or `weights/epoch_39` for one of your own runs. The generator is loaded from `<run_dir>/<weights>/generator_G.h5` |
| `--replicates` | variants per input sequence (default 1) |
| `--temperature` | sampling temperature (default 1.0) |
| `--esm_filter_threshold` | drop variants whose ESM NLL exceeds this |
| `--filter_opt_cycles` | rounds of ESM-guided argmax optimisation |
| `--store_softmax` | also write the generator's per-position probabilities as JSONL |
| `--store_scoring_probs` | also write the scoring models' per-position probabilities as JSONL: the ESM distribution behind each emitted sequence's metrics, plus the ProteinMPNN backbone distribution when `--structure` is given. Columns are in AA20 order |
| `--skip_ogt` | skip temperature prediction |
| `--output_dir`, `--name`, `--gpu`, `--device`, `--batch_tokens` | |

Every run also writes `<name>_run_metadata.json`: the full command line, every
argument, the generator and model versions, and the structure's name, chain and
sha256. ESM and ProteinMPNN appear twice in it, under `feature_models` and
`scoring_models`, because each is used in both capacities — once to build the
generator's input and once to score what came out. `*_scoring_probs.jsonl` is
only ever the scoring side, and names its key `Scoring_Model` to say so.

Wrapper: `generate_thor.sh`. Notebook: `generate_thor_colab.ipynb`.

#### Structure input (optional, ProteinMPNN)

Given a backbone, ProteinMPNN can contribute structure-derived features and a
per-variant score. Clone it first — it is not a pip package, and its weights
ship with the checkout. It is a separate tool rather than a dependency of this
repo, so it can live anywhere; outside the clone keeps it out of `git status`:

```
git clone https://github.com/dauparas/ProteinMPNN ~/ProteinMPNN
```

Point `--mpnn_dir` at it. The job scripts take it from `MPNN_DIR`, and with
that unset they look beside the repo and in `$HOME` before giving up with the
clone command.

| Argument | |
|---|---|
| `--structure` | PDB or mmCIF file (`.pdb`, `.cif`; AlphaFold and Boltz output included). Use with `--sequence`, or alone to take the sequence from the chain |
| `--mpnn_chain` | chain to use (default: the first chain with CA atoms) |
| `--mpnn_dir` | path to the ProteinMPNN checkout (default `ProteinMPNN`) |
| `--mpnn_weight` | blend weight for generator features: `0` = ESM only, `1` = ProteinMPNN only |
| `--skip_mpnn_score` | compute features but skip per-variant scoring |
| `--mpnn_model`, `--mpnn_soluble`, `--mpnn_backbone_noise`, `--mpnn_seed` | |

The features are *unconditional* ProteinMPNN probabilities — they depend on the
backbone, not on the sequence threaded through it — so they are computed once
and reused for the wildtype and every variant. `--mpnn_weight` mixes them with
the ESM features as `(1-w)*ESM + w*MPNN`.

> **`--mpnn_weight > 0` is experimental.** The generator was trained on ESM-1v
> masked marginals; blending in ProteinMPNN feeds it a distribution it never saw
> in training. Compare against `--mpnn_weight 0` before trusting the output.

Only the ESM features are blended. ESM metrics and the `--esm_filter_threshold`
filter keep their original meaning, and the ProteinMPNN score is reported
separately as `MPNN_nll` in the FASTA header (lower = fits the fold better).

Positions must line up with the structure, so a `--sequence` that disagrees with
the chain is rejected rather than silently misaligned. Structures with unresolved
residues are reported: positions then refer to the resolved residues only.

### `scripts/inspect_variant_scores.ipynb` — residue-level scores (prototype)
The same viewer is built into `generate_thor_colab.ipynb` (section 3b), reading
the files the run just wrote; an optional cell there saves a small selection of
the figures into the downloaded zip under `figures/`. This notebook is for
looking at a bundle later, away from Colab. Point it at a `*_thor_outputs.zip` or any output directory and,
for each variant, it draws
one figure per score (ESM, Generator, ProteinMPNN): a heatmap of the full
distribution over the 20 residues at every position, with the residue actually
present boxed and the wildtype residue marked, plus a track above it showing how
much probability that residue got — a short bar under a high wildtype mark is a
substitution the model dislikes.

Rows are grouped by side-chain chemistry rather than alphabetically, and the view
is windowed with a slider plus a jump-to-substitution control, since whole
sequences do not fit on a screen. A **substitutions only** toggle drops every
position that did not change, which is usually the view you want.

Needs `--store_scoring_probs` for the ESM and ProteinMPNN panels and
`--store_softmax` for the generator panel; a missing file is reported and that
figure skipped. An optional cell recomputes the ProteinMPNN probabilities from a
structure and writes them back into `*_scoring_probs.jsonl`, for bundles made
before those were stored — they depend only on the backbone, so the values match
what the run would have written. It defaults to the structure bundled with the
run, so for a recent bundle there is nothing to fill in.

Bundles written before the `Scoring_Model` rename, whose key is `model`, are read
unchanged.

### `scripts/variant_ranking.py` — which variants to keep, and why
Generation gives you more variants than you want to order. This ranks them on
the three things a run measures: the predicted temperature shift, and how
plausible ESM and ProteinMPNN find the residues that were put in.

Each substituted position gets a log-likelihood ratio against the wildtype
residue, `log p(variant) - log p(wildtype)`, under each model. Negative means the
model would rather have kept the wildtype. The mean over a variant's
substitutions says whether it beats the wildtype overall — but a mean hides the
case that matters, a variant that looks fine because thirty harmless
substitutions outvote three ruinous ones. So the penalty shifts as the variant
improves:

**A substitution is bad on either of two grounds**, because the ratio alone is
not enough. It is scale-free by design, so `0.9 → 0.45` and `0.02 → 0.01` both
read as `−0.69` although only one of them puts an implausible residue into the
protein. A substitution therefore counts as bad under a model when it is either

- **worse than the wildtype**: ratio below `--bad_llr` (default −2.0), or
- **implausible**: less likely than the `--implausible_percentile` (default 5th)
  percentile of that model's probabilities for the *wildtype's own residues*.
  The wildtype is a sequence that demonstrably folds and works, so its weakest
  positions set the bar. Across three proteins that lands at p ≈ 0.016–0.021 for
  ESM and 0.019–0.032 for ProteinMPNN.

The second ground matters most for ProteinMPNN, which ranks the wildtype residue
seventh on average and never first — "better than wildtype" is a much lower bar
for it than for ESM. On one run the ratio alone flagged 40 substitutions as
rejected by both models; with the floor it flags 117, and of ProteinMPNN's own
objections 183 are visible only to the floor and none to the ratio alone.


```
m     = mean llr over substitutions, averaged across the models (nats)
w     = 1 / (1 + exp(-m / softness))          0 when far worse than wildtype, 1 when better
risk  = (1 - w) * max(0, -m)  +  w * (n_bad_both + 0.35 * n_bad_one)
score = delta_T - penalty * risk
```

While the variant is worse than the wildtype on average the average is the
complaint; once it reaches parity the count of individually bad positions takes
over, and positions *both* models reject count hardest.

`penalty` is not a constant. Predicted shifts range over tens of degrees while
risk ranges over a handful of substitutions, so a fixed factor would let one term
decide the ranking by itself. It is set from the run's own spread in each via
`--tradeoff`: the share of the temperature spread that the whole risk spread is
worth. `0` ranks on temperature alone, `1` weighs the two equally.

```
python variant_ranking.py OUTPUT_DIR --top 5 --tradeoff 0.5
```

| Argument | |
|---|---|
| `--top` | how many of the best-scoring variants to save |
| `--only` | save these labels instead |
| `--tradeoff` | temperature against plausibility (default 0.5) |
| `--bad_llr` | nats below which a substitution counts as worse than the wildtype (default −2.0, about sevenfold) |
| `--implausible_percentile` | percentile of the wildtype's own residue probabilities below which a substitution counts as implausible (default 5) |
| `--no_delta_t`, `--no_esm`, `--no_mpnn` | drop a signal from the ranking |
| `--penalty_per_risk` | a fixed degrees-per-risk factor, for comparing runs on one scale |

It writes three files: `<name>_ranking.csv` (per variant), `<name>_selected.fasta`
(the chosen sequences plus the wildtype) and `<name>_substitutions.csv`, one row
per substituted position with each model's probability for the wildtype and the
variant residue, both log-ratios, where the variant residue ranks among the 20,
an `esm_flag`/`mpnn_flag` column reading `ok`, `worse_than_wt`, `implausible` or
`worse+implausible`, and a `disagrees_with` column reading `ok`, `esm`,
`proteinmpnn` or `both`. The CSVs cover every variant and carry a
`selected` column, so a choice can be revisited without re-running anything.

Without a structure there is no second model, `n_bad_both` stays 0, and the
notebooks say so.

Both notebooks have this built in, with checkboxes for picking variants by hand:
`generate_thor_colab.ipynb` section 3c, `inspect_variant_scores.ipynb` section 4.

### `scripts/repair_variants.py` — fix the positions both models reject

The risk term counts hardest the positions ESM *and* ProteinMPNN object to:
residues with no support from the sequence side or the structure side. There are
usually only a handful of them in an otherwise good variant, so this changes
just those and leaves the rest alone.

Two rules for what to put there. `model_best` takes the residue the two models
jointly like best at that position, scored as the mean of their
log-probabilities over all 20; the wildtype residue is among the candidates, so
this reverts wherever reverting is what the models want. `wildtype` always
reverts, which is what `generate_thor.py --esm_filter_threshold` already does on
ESM alone.

The candidate is chosen from the probabilities of the *unrepaired* sequence, so
it is a proposal: changing a residue changes the context its neighbours are
judged in. Each repaired sequence is therefore run through ESM and the
temperature predictor again and ranked beside its parent — the comparison, not
the proposal, says whether the repair helped. ProteinMPNN is not re-run, because
its probabilities belong to the backbone rather than to the sequence threaded
through it, so one matrix scores parent and repair alike.

```
python repair_variants.py OUTPUT_DIR --scope top --top 5 \
    --ogt_config config/Classifier/config_classifier1.yaml \
    --ogt_weights m1.h5 m2.h5 m3.h5
```

| Argument | |
|---|---|
| `--scope` | `none`, `top` (the best `--top` by score) or `all` |
| `--labels` | repair these labels instead of choosing by scope |
| `--mode` | `model_best` (default) or `wildtype` |
| `--bad_llr`, `--implausible_percentile`, `--tradeoff` | as in `variant_ranking.py`, so the flagged positions match what the notebooks show |
| ESM and OGT flags | the same names as `generate_thor.py` |

It writes `<name>_repaired.fasta`, `<name>_repaired_scoring_probs.jsonl` (ESM
distributions for the repaired sequences, under the same `_scoring_probs.jsonl`
suffix so a bundle reader picks them up with the originals), `<name>_repairs.csv`
(one row per position changed) and `<name>_repair_comparison.csv` (each repair
beside its parent). Without a structure nothing can be rejected by both models,
and it falls back to ESM's own objections, saying so.

Colab notebook section 3d, with a `none` / `selected` / `all` choice — the
re-scoring is the slow part, roughly one scoring pass per sequence.

### `scripts/variant_plots.py` — the two scoring figures

`substitution_plane(rows, label, ...)` draws one variant's substitutions as
p(wildtype residue) against p(substituted residue) on log axes, one panel per
model. In that plane the log-likelihood ratio is a diagonal and the plausibility
floor is a horizontal, so the two grounds for rejecting a substitution are two
different cuts and the gap between them is visible. Positions both models reject
are ringed. `save_planes` writes one per label.

`score_overview(metrics, ...)` draws the whole run instead: the crossfade on the
left, and on the right the temperature-against-risk plane, where equal score is
a line of slope lambda and the selection is a cut parallel to those lines.

Colab notebook section 3e. The slide versions of the same two figures, with the
equations, are `figures/plot_scoring_explainer.py`, which is standalone.

### `scripts/score_sequences.py` — score variants that already exist

The scoring half of `generate_thor.py` applied to sequences someone else made:
ESM, ProteinMPNN and the temperature predictor, then the ranking — no
generator, no weights, no run directory. Written for benchmarking a scoring
setting against experimental outcomes.

The input FASTA holds several unrelated wildtypes and their variants, so the
work is organised by **family**: one wildtype, its structure, and every variant
built on it. A variant joins the wildtype whose label is the longest prefix of
its own (`IsPETase_119_ThermalGAN` → `IsPETase`), and the structure is
`<structures>/<wildtype>.cif`. The plausibility floors are per family by
construction — they come from each family's own wildtype — while the
temperature/risk weight is drawn once from the whole run (`--lambda_scope run`),
so a score means the same thing in every family. Header format:

    >IsPETase                 | wt  | 25    | Active
    >IsPETase_119_ThermalGAN  | var | 35.35 | Inactive

that is label, `wt`/`var`, a reported temperature (carried through, never
scored on), and an optional experimental outcome used only in the evaluation
tables.

Two stages, because they cost very differently:

    score_sequences.py sequences.fasta --structures Structures --out_dir runs/test
    score_sequences.py runs/test --stage rank --tradeoff 1.0
    score_sequences.py runs/test --stage rank --sweep_tradeoff 0,0.25,0.5,1,1.5,2

`score` is the GPU half — ESM once over every sequence, ProteinMPNN once per
structure, the OGT ensemble once. It writes one self-contained THOR bundle per
family, in the layout `generate_thor.py` writes, so the Colab notebook,
`variant_ranking.py` and `repair_variants.py` all read a family directory
unchanged. `rank` is everything downstream of those probabilities and takes
seconds, which is what makes a sweep over settings cheap: the probabilities do
not depend on `--tradeoff`, `--bad_llr` or `--implausible_percentile`.

Output, zipped at the end: `families/<wildtype>/` (FASTA, scoring
probabilities, `_ranking.csv`, `_substitutions.csv`, figures) and `summary/`
(`sequences.csv` — one row per sequence, every family, input annotations beside
the scores; `ranking_all.csv`; `substitutions_all.csv`; `families.csv`;
`wildtypes.csv`; `evaluation.csv`; `settings_sweep.csv`).

`wildtypes.csv` answers what a wildtype can be scored on at all. Nearly
everything the ranking produces is measured *against* the wildtype — `delta_T`,
both llrs, the bad-substitution counts, `risk`, `identity_to_wt` — so for the
wildtype itself they are zero or undefined, and its row in `sequences.csv` is
mostly blank. Three quantities are absolute and it has them too: `predicted_OGT`
from the regressor, `esm_global_nll` (mean `−ln p(residue)` under the sequence's
own ESM distribution) and `mpnn_global_nll` (the same reading against the
family's backbone). Within a family all three are directly comparable, since
every sequence there is the same length and is read against the same structure;
across families only `predicted_OGT` really is. Beside each sits how many of the
family's variants beat the wildtype on it. Expect ProteinMPNN to favour the
wildtype nearly everywhere — it is the sequence the backbone was solved from —
so a family where several variants beat it is worth a look. Deliberately absent
is any count of implausible positions: the plausibility floor is the Nth
percentile of the wildtype's own residues, so the wildtype scores exactly N% of
its positions implausible whatever its sequence.

`evaluation.csv` reports each quantity's AUROC against Active/Inactive at three
levels. `variant` pools every variant, which treats sequences from one family
as independent observations; they are not, so where an outcome is recorded per
family a quantity that merely recognises the family will look predictive.
`family` takes the median within each family and compares families, which is
the honest unit in that case. `within_family` uses only the families that hold
*both* outcomes, comparing each Active against each Inactive inside its own
family and pooling those comparisons weighted by how many pairs each family
contributes — the one level the family confound cannot reach, and the one to
read first when it has any data. It stays empty until some family is mixed, and
one mixed family is worth more here than any number of pure ones.
`settings_sweep.csv` repeats all three
numbers over a grid of settings. The sweep lists need `=` for negative values
(`--sweep_bad_llr=-1,-2`), or argparse reads the leading minus as a flag.

`score_sequences.sh` submits the GPU half, the same shape as the other job
scripts. Each location is a single sub-path at the top — `FASTA_SUBPATH` and
`STRUCTURE_SUBPATH` under `data/`, `OUTPUT_NAME` under `results/` — and the
script derives two forms from each: the host path it checks before submitting,
and the path the container sees, since the binds rename `data/` to `/data`.
A host path passed straight through comes back as "No such FASTA". ProteinMPNN
is the exception: it is bind-mounted at its own location, so the same string
works on both sides.

### `scripts/validating_scores.ipynb` — did the scores match the experiments?
The other direction from `score_sequences.py`: given outcomes you already have,
does the score track them, and at which trade-off? Point it at an output
directory or at the zip, and it checks the run is complete, plots the score
against the outcome family by family, ranks every quantity by AUROC at each
level the data supports, recomputes the whole trade-off curve from
`sequences.csv` — exactly as `variant_ranking.score_metrics` does it, so the
cluster's own sweep points land on the recomputed lines — and puts each
wildtype on the absolute axes beside its own variants.

Only the trade-off is free in the notebook. `bad_llr` and
`implausible_percentile` change `risk` itself, which means re-walking the
substitutions; that is the rank stage's job, and it needs no GPU. Running that
stage also backfills columns a newer version of the script writes, so a notebook
section that reports a missing column is usually one `--stage rank` away from
having it.

Read `within_family` first where it has data, then `family`. Where every family
records a single outcome, the per-variant AUROC is between-family and
confounded, and the notebook says so beside every number. The figures work on
runs made before any of these levels or columns existed; what is missing is
named rather than silently dropped.

### `scripts/generate_thor_structures.py` — a FASTA plus a directory of structures
`generate_thor.py` takes one backbone at a time, because ProteinMPNN features
describe a single chain — so `--structure` and `--fasta` cannot be combined.
This driver closes that gap: it runs `generate_thor.py` once per FASTA record,
pairing each with the structure of the same name, optionally repairs what the
two models reject, then writes the per-run tables and figures plus one combined
CSV. It is the whole Colab notebook as a batch job, and the generating
counterpart of `score_sequences.py`: the same two inputs, a FASTA and a
directory of structures.

```
python generate_thor_structures.py \
    --run_dir RUN --fasta seqs.fasta --structure_dir structures/ \
    --output_dir out/ --mpnn_dir ProteinMPNN --mpnn_weight 0.3 \
    --repair top --repair_top 5 \
    -- --replicates 10 --esm_filter_threshold 3.0
```

| Argument | |
|---|---|
| `--fasta` | **required.** A record id must match its structure's filename stem |
| `--structure_dir` | structures named `<record_id>.cif`/`.pdb`/`.mmcif`/`.ent`. Omit to run ESM-only |
| `--output_dir` | **required.** Each record gets a subdirectory; `all_variants.csv` collects them |
| `--seq_source` | `fasta` (default) fails if sequence and chain disagree; `structure` generates from the resolved chain |
| `--require_structure` | fail a record with no structure instead of running it ESM-only |
| `--repair` | `none` (default), `top` or `all` — run `repair_variants.py` on each record |
| `--repair_top`, `--repair_mode` | how many per record; `model_best` (default) or `wildtype` |
| `--tradeoff`, `--bad_llr`, `--implausible_percentile` | which variants are worth repairing is a ranking question, so these are the ranking settings |
| `--zip`, `--only`, `--dry_run`, `--no_summary` | |
| *after `--`* | passed straight to `generate_thor.py`, so every flag it takes is available |

Repair runs the same two models as the generator and names their flags
identically, so it inherits `--device`, `--gpu`, `--batch_tokens`, `--max_length`,
`--hf_model`, `--esm_bf16`, `--ogt_config`, `--ogt_weights` and `--skip_ogt`
from the passthrough rather than restating them — one place to set them, and no
way for the two halves to disagree. It needs the scoring probabilities, so
`generate_thor.py` must have had `--store_scoring_probs`; a record without them
is reported rather than silently left unrepaired, and a repair that fails leaves
the generation intact instead of failing the record. Every changed position
across every record lands in `all_repairs.csv`. Budget roughly one scoring pass
per repaired sequence, which is why `top` is the sensible default rather than
`all`.

A record with no structure runs ESM-only with a warning, and a record whose run
fails is reported and skipped so the rest still finish — the exit status is
non-zero if any failed. ESM is loaded once per record, about a minute each:
fine for tens of proteins, worth rethinking for hundreds.

Wrapper: `generate_thor_structures.sh` (SLURM + Singularity), built on the same
sub-path scheme as `score_sequences.sh`. `FASTA_SUBPATH` and `STRUCTURE_SUBPATH`
are read under `data/`, `RUN_SUBPATH` and `OUTPUT_NAME` under `results/`, and
the script derives from each both the host path it checks before submitting and
the path the container sees — a host path passed straight through comes back as
"No such file" from inside the container. ProteinMPNN is the exception: it is
bind-mounted at its own location, so the same string works on both sides, and
the script searches for a checkout in the repo, beside it and in `$HOME` before
giving up with the clone command.

```
FASTA_SUBPATH=my_set/wildtypes.fasta \
STRUCTURE_SUBPATH=my_set/Structures sbatch generate_thor_structures.sh
```

The generator comes from Hugging Face by default, so a fresh clone needs no
weights of its own: `MODEL` names one of the published models (`weights_70`
through `weights_95`, by target sequence identity; `weights_80` is the default
and what the Colab notebook uses) and the job fetches it into
`weights/pretrained/` if it is not there. To use a model you trained instead,
set `RUN_SUBPATH` to its directory under `results/` and `EPOCH` to the epoch to
load — then nothing is downloaded, and a missing generator is an error rather
than a fetch. Both scripts also check the temperature predictor's weights on
the host before starting, since it is loaded *after* the ESM pass and a missing
file would otherwise waste the whole job; `SKIP_OGT=1` runs without it.

### `scripts/fetch_thor_weights.sh` — pull the pretrained generator
```
src/scripts/fetch_thor_weights.sh              # weights_80
src/scripts/fetch_thor_weights.sh weights_85 weights_95
```

Fetches `config.yaml` and `generator_G.h5` into `weights/pretrained/<model>/` —
the only two of the eleven files in a published model directory that generating
reads. The rest are the discriminators and optimiser state, about 3.4 GB per
model that matters for resuming training and for nothing else.

It needs nothing but `curl`: the repo is public, so no token, no
`huggingface_hub`, no python. Every file is checked against the size the Hub
reports and downloaded to a `.partial` that is moved into place only when it
matches, so an interrupted download never passes for a finished one and a
re-run resumes it. Already-complete files are skipped, which makes the script
safe to call on every job.

**Compute nodes usually have no network.** `generate_thor_structures.sh` calls
this for you, which works where the job itself can reach the internet; where it
cannot, run it once on a login node and the job will find the weights already
there.

### `scripts/summarise_variants.py` — tables and figures from a variant FASTA
The Colab notebook's post-processing as a script, so a cluster run and a
notebook run produce the same CSV columns and the same plot. Writes
`<id>_variants.csv` and `<id>_variants.png` beside each input FASTA, and with
`--combined` one CSV with every run stacked and keyed by `input_id`. Importable
as `parse_variant_fasta` / `plot_variants`. Called automatically by
`generate_thor_structures.py`.

### `scripts/generate_thor_batch.py` — generate across a whole dataset
Dataset-scale generation from **pre-built TFRecords**, used for the large-scale
experiments. Loads the full CycleGAN (with PID controllers) rather than the
generator alone, and writes 50 replicates per sequence.

| Argument | |
|---|---|
| `-i/--input` | **required.** Run directory holding `config.yaml` and `weights/` |
| `--epoch` | epoch to load |
| `--store_softmax` | also dump softmax probabilities |
| `-g/--gpu`, `-v/--verbose` | |

> Its input TFRecord glob and the ET weight paths are hardcoded in the body of
> the script (around line 110) and must be edited to point at your data.

Wrapper: `generate_thor_batch.sh`, which sweeps epochs 3–39.

---

## Training

### `scripts/train_thor.py` — train the THOR generator
CycleGAN training with mixed `bfloat16`, TF32 and multi-GPU support.
Everything is driven by the config file; the run writes weights, `config.yaml`
and `history.csv` into a timestamped results directory.

| Argument | |
|---|---|
| `-c/--config` | YAML config (see `config/Cycle_gan/`) |
| `-g/--gpu` | comma-separated GPU ids |
| `-v/--verbose` | |

Start from **`config/Cycle_gan/Reference_config.yaml`**, the current reference —
it is the only config in that directory that matches the present schema; the
rest are archived under `config/Cycle_gan/archive/`.

Config sections: `CycleGan` (architecture, `Losses`, `Optimizers`,
`LR_Schedule`, PID settings, `Fractional_training`), `Classifier` (the ET
critic), `Data_meso` / `Data_thermo` (TFRecord locations, `records_type: ESM`),
`Log`, `Results`.

Wrapper: `train_thor.sh` — 4×A100, 3-day limit, picks a config by
`$SLURM_ARRAY_TASK_ID`.

#### Fine-tuning on a specific family

To continue from an existing model rather than training from scratch — the
family-specific fine-tuning step — point `saved` at a previous run's results
directory in the config:

```yaml
CycleGan:
    saved: "/data/pretrained"      # the downloaded Hugging Face repo
    saved_weights: "weights_85"    # published models: 70, 75, 80, 85, 90, 95
    lambda_self: 0.85              # must match: weights_NN <-> 0.NN
```

The six published models share one architecture and differ only in
`lambda_self`, the PID setpoint that holds generated variants near the target
sequence identity. Loading one while leaving `lambda_self` at another value
pulls the model away from what it was trained for.

`saved_weights` names a directory inside `saved` holding the four `.h5` files
for G, F and both discriminators, plus optional `PID_G.pkl` / `PID_F.pkl`.

For continuing one of your own runs, `saved_epoch: 39` is shorthand for
`saved_weights: "weights/epoch_39"`, matching the layout training writes. With
`saved` set but neither key, the end-of-run checkpoint
`<saved>/weights/cycle_gan_model_final` is used instead. Set `saved` to
`"none"` or leave it out to train from scratch.

Fine-tuning restores weights and PID controller state; optimizers start fresh,
so give the run a learning-rate warmup.

Point `Data_meso` / `Data_thermo` at the family's records, and everything else
proceeds as a normal training run.

### `scripts/train_et_regressor.py` — train the temperature regressor
Trains the environmental-temperature (ET) model used as THOR's critic and to
score variants. Despite the `Classifier` naming kept in the config schema, this
is a **regression** model: MSE loss, R² metric. Three independently trained
copies form the ensemble.

| Argument | |
|---|---|
| `-c/--config` | YAML config (see `config/Classifier/`) |
| `-g/--gpu`, `-o/--output`, `-v/--verbose` | |

Wrapper: `train_et_regressor.sh`.

### `scripts/finetune_ESM.py` — fine-tune ESM-1v (exploratory)
Masked-LM fine-tuning of ESM-1v on your own sequences, so the likelihoods
guiding generation reflect the target family. Multi-GPU via `torchrun` (DDP).

> **Not used for the published results.** This was tried and made no
> appreciable difference, so THOR uses stock `facebook/esm1v_t33_650M_UR90S_1`
> throughout. The script is kept because the experiment is part of the record,
> and because fine-tuning may help on families further from ESM's training
> distribution. Nothing else in the pipeline depends on it.

| Argument | |
|---|---|
| `--data_path` | **required.** FASTA, or a text file with one sequence per line |
| `--output_dir` | **required.** |
| `--model_name` | default `facebook/esm1v_t33_650M_UR90S_1` |
| `--val_path`, `--epochs`, `--per_device_batch`, `--accum`, `--lr`, `--warmup_steps`, `--max_length` | |
| `--bf16`, `--resume auto` | |

Wrapper: `finetune_ESM.sh` — 4×A100 via `torchrun`.

---

## Prediction

### `scripts/predict_et.py` — predict temperature for a FASTA
Runs the trained ET ensemble over a FASTA and writes a new FASTA with the
predicted temperature appended to each header.

```sh
python predict_et.py <in.fasta> <out.fasta>
```

`--config`, `--weights`, `--batch-size` and `--max-len` default to the
container layout and can be overridden. Wrapper: `predict_et.sh`.

### `scripts/convert_ogt_savedmodel_to_h5.py` — checkpoint conversion
Converts legacy ET SavedModel checkpoints (`variables/variables`) into `.h5`.
Takes `--config`, `--ogt_dir`, `--output_dir`, `--models`.

---

## Data processing — `scripts/data_processing/`

### `compute_MLM_features.py` — the one feature step
Runs ESM-1v over a FASTA, quantizes the per-position probability
distributions, and shards the result straight to disk. **This both computes
features and writes the model-ready records** — there is no separate
record-building stage.

| Argument | |
|---|---|
| `-i/--input` | **required.** FASTA (temperature may be the last header token) |
| `-o/--output` | **required.** output directory |
| `--format` | `tfrecord` (default, gzip) or `pickle` |
| `--model` | ESM model: a HF id (default `facebook/esm1v_t33_650M_UR90S_1`, as used for the published results) or a local directory |
| `--mode` | `single` or random-partition masking |
| `--quantize` | `none` / `uint8` |
| `--max_entries` | records per shard |
| `--batch_tokens`, `--max_length`, `--bf16`, `--name` | |
| `--min_quality`, `--quality_metric` | drop low-confidence sequences |

Wrappers: `compute_MLM_features_tfrecord.sh` (SLURM array, the production run)
and `compute_MLM_features_pickle.sh` (same script, `--format pickle`).

### `compute_mpnn_features.py` — structure features and scores
A library, not a CLI: helpers that `generate_thor.py` uses when `--structure` is
given. Extracts a single chain from a PDB, runs ProteinMPNN for per-position
backbone probabilities in the same `(L, 20)` AA20 layout the generator expects,
scores sequences against the backbone, and blends structure with ESM features.

ProteinMPNN's alphabet is `ACDEFGHIKLMNPQRSTVWYX`, so its first 20 columns are
already in AA20 order. As with the ESM features, the non-amino-acid column is
dropped without renormalising, so rows sum to slightly under 1.

Needs a ProteinMPNN checkout: `git clone https://github.com/dauparas/ProteinMPNN`.

### Record handling
| Script | Purpose |
|---|---|
| `filter_records.py` | Drops records whose id hash appears in `--id_hashes_npy`; used to remove test-set overlap. Takes `--input_dir`, `--out_dir`, `--shard_size_mb`. |
| `filter_records_entropy.py` | Filters by per-position entropy (`--entropy_min` / `--entropy_max`), removing low-information sequences. Takes `--input_dir`, `--feature_name`, `--out_dir`. |
| `check_record_lengths.py` | Scans shards and reports the sequence-length distribution. Takes `-d/--directory`. |
| `combine_tfrecords.py` | Merges shards into one file. **Takes no arguments** — edit the `pattern` and `out_path` in the call at the bottom. Wrapper: `combine_tfrecords.sh`. |

### Other
| Script | Purpose |
|---|---|
| `make_embeddings.py` | Average ESM embeddings per sequence, written as a pickle. Takes `-i/--input`, `-o/--output`, `--batch_size`, `--max_entries`. Wrapper: `make_embeddings.sh`. |
| `cluster.sh` | mmseqs `easy-cluster` at 70/60/50/40% identity, extracting the top 100 clusters at each threshold. This is how redundancy between train and test was controlled. Edit `FASTA_FILE` at the top. |

### `data_processing/dataset_construction/`
How the training data was built from raw IMG downloads — kept as a provenance
trail rather than a pipeline you need to re-run. See the README there for the
step order.

---

## `utils/`

Model and data definitions imported by the scripts above.

| Module | Contents |
|---|---|
| `models_cyclegan_self_loss.py` | The CycleGAN used by `train_thor.py` and `generate_thor_batch.py`: training steps, PID-controlled loss weighting, checkpointing |
| `models_gan_atte.py` | The generator architecture. `generate_thor.py` builds this directly to load G alone |
| `models_generator.py`, `models_discriminator.py` | Generator and discriminator components |
| `models_classifyer.py` | The ET regressor (`get_classifier`) — note the spelling and the classifier-era naming |
| `layers_new.py`, `layers_residual.py` | Self-attention, Gumbel-softmax, spectral normalisation, residual blocks |
| `preprocessing.py` | TFRecord parsing and dataset assembly |
| `loaders.py`, `losses.py`, `metrics.py`, `callbacks.py` | Losses, optimizers and metrics resolved from config |
