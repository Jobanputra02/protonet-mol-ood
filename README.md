# Few-Shot Molecular Property Prediction

Episodic few-shot models for molecular activity prediction, benchmarked on FS-Mol and on
two antimicrobial (MIC) datasets. Two model families are compared under an identical
training and evaluation protocol:

* **PTN** (`model.py`) is a prototypical network. Each molecule is encoded independently,
  the support set is reduced to one prototype per class, and a query is scored by its
  distance to those prototypes.
* **CrossAttentionProtoNet** (`context_model.py`) is an in-context model. Support
  molecules are embedded together with their labels, attend to each other, and queries
  cross-attend to that labelled support set before the same prototype head is applied.
  The motivation is that a support molecule should be interpreted in the context of the
  others, not in isolation.

Encoders are interchangeable: a 10-layer PNA-style GNN with ECFP and descriptor fusion
(`FSMolGNNEncoder`), or an MLP over 2048-bit ECFP4 fingerprints (`ECFPEncoder`).

The primary metric is **delta AUPRC**: AUPRC minus the active ratio of the query set, so
that assays with different class balance can be averaged.

## Results

The full grid is {PTN, cross-attention} x {ECFP, GNN} x {random, scaffold, similarity
training split} = 12 runs, seed 0, trained at n_support 64 on the 4,938-task FS-Mol
benchmark pool. Each run is evaluated on 154 FS-Mol test assays x 6 support sizes x 5
repeats x 4 heads = 47,349 rows. Row counts are identical across runs and the support and
query indices are seeded identically, so every comparison is paired per (assay, support
size). Significance is a Wilcoxon signed-rank test.

Two reporting rules apply throughout:

- **The two prototype heads are reported separately and never averaged.** PN-E (Euclidean)
  and PN-M (Mahalanobis, the FS-Mol evaluation protocol) are different estimators, so a
  mean of them is not a quantity anything measures. LogReg and kNN were ablation heads and
  are omitted here.
- **Support sizes are restricted to 16-128.** The assay set is stable there
  (154/154/153/148) but collapses to 29 and 11 at n=256 and n=512, so those columns cannot
  be averaged with the others.

### PTN versus attention

Mean delta AUPRC, sizes 16-128:

| model | encoder | training split | PN-E | PN-M | head gap |
|---|---|---|---|---|---|
| PTN | ECFP | random | 0.1298 | 0.1284 | -0.0014 |
| PTN | ECFP | scaffold | 0.1313 | 0.1312 | -0.0001 |
| PTN | ECFP | similarity | 0.1342 | 0.1338 | -0.0004 |
| PTN | GNN | random | 0.1556 | 0.1509 | -0.0046 |
| PTN | GNN | scaffold | 0.1530 | 0.1489 | -0.0041 |
| PTN | GNN | similarity | **0.1574** | 0.1495 | -0.0079 |
| Attention | ECFP | random | 0.1141 | 0.0574 | -0.0567 |
| Attention | ECFP | scaffold | 0.1065 | 0.1123 | +0.0059 |
| Attention | ECFP | similarity | 0.1030 | 0.0947 | -0.0083 |
| Attention | GNN | random | 0.1239 | 0.1041 | -0.0199 |
| Attention | GNN | scaffold | 0.1280 | 0.1007 | -0.0272 |
| Attention | GNN | similarity | 0.1247 | 0.1112 | -0.0135 |

Paired head-to-head, attention minus PTN, in every cell:

```
                        PN-E                           PN-M
ECFP random         -0.0155  p=1.9e-09      ECFP random         -0.0713  p=1.8e-61
ECFP scaffold       -0.0256  p=3.7e-24      ECFP scaffold       -0.0198  p=3.7e-09
ECFP similarity     -0.0319  p=7.0e-36      ECFP similarity     -0.0403  p=5.1e-23
GNN  random         -0.0328  p=2.4e-45      GNN  random         -0.0503  p=1.3e-51
GNN  scaffold       -0.0267  p=4.8e-38      GNN  scaffold       -0.0521  p=1.3e-51
GNN  similarity     -0.0344  p=1.2e-49      GNN  similarity     -0.0416  p=1.9e-43
```

**PTN outperforms the attention model in all 12 cells, on both heads.** Four candidate
explanations were tested and rejected:

1. *Training budget.* An earlier 100-epoch grid stopped while attention validation was
   still climbing. Re-running to convergence moved the test metric by +0.0012 for PTN and
   -0.0008 for attention. Longer training does not close the gap.
2. *Metric-space dimension.* PTN computes distances in the encoder's 512-d output while
   the attention model projects to `d_attn=256`. Matching it at 512 (with `mlp_f_hidden`
   raised to 512, otherwise the output is confined to a lower-dimensional subspace) made
   results worse, not better. On PN-E alone the two are a tie (p=0.18); the whole d512
   penalty falls on PN-M.
3. *Procedure asymmetry.* Encoder, task pool, sampler, batch size, query size, episodes
   per epoch, learning rate, seed, split, loss, gradient clipping and evaluation splits
   and heads were verified identical in code. Evaluation does not bypass attention:
   `evaluate.py` routes embeddings through MLP_F and both attention stages before every
   head.
4. *Label-channel scale.* Measured, and real but not sufficient. See `label_balance`.

### Why: cross-attention collapses the support set

The head gap above is the signature. PTN is head-insensitive (-0.0001 to -0.0079);
attention is not (-0.0083 to -0.0567). Measuring the support representations directly, on
matched checkpoints with identical support indices (10 assays x 2 repeats, effective rank
= participation ratio of the singular spectrum):

```
n_support    PTN rank    Attn rank    PTN cond    Attn cond
16              11.0          4.9       12.94        183.2
32              17.4          5.4       11.26        178.0
64              23.9          5.9       10.53        157.9
128             30.3          6.2        9.44        146.5
256             34.2          6.2        9.37        155.1
```

Over a 16x increase in support size PTN's effective rank grows 3.1x, while attention's
moves 27% and saturates near 6 dimensions. Each enriched embedding is a mixture of the
others, and mixing N vectors can only preserve or shrink their span, never enlarge it, so
extra support molecules add almost no new directions.

This matters because PN-M inverts a per-class covariance estimated from those same
embeddings. The consequence is visible in the support-size scaling:

```
n_support    PTN head gap    Attn head gap
16              -0.0069          -0.0095
64              -0.0059          -0.0279
128             +0.0060          -0.0226
512             +0.0236          -0.0136
```

Mahalanobis starts **helping** PTN once the support set is large enough, and never helps
attention at any size. PTN converts extra support molecules into covariance rank; the
attention model does not.

### Limitations

- Every run is **seed 0**. The p-values above are across assays, not across seeds.
- The attention block's capacity hyperparameters (`n_heads`, `n_self`, `n_cross`,
  `d_label`, `mlp_f_hidden`) were never swept. The optimizer and encoder geometry are
  inherited from the FS-Mol paper so that the PTN baseline stays comparable to published
  FS-Mol numbers.
- **This PTN scores below the published FS-Mol ProtoNet.** At n_support 16 on a random
  evaluation split it reaches 0.1284 (PN-E), against 0.207 reported for ProtoNet by
  Stanley et al. (2021). The gap exceeds the effect sizes compared above, so the
  cross-model comparisons here should be read as internal to this codebase until that
  difference is reconciled. Likely contributors: training at n_support 64 and evaluating
  at 16, one seed rather than averaging several training reruns, and any difference in
  encoder pretraining.

### Design-choice screening

One run per design choice, one flag changed, everything else identical. `diff` is variant
minus default. The noise floor at one seed is about 0.005.

| Design choice | Default | Variant | diff | p | Decision |
|---|---|---|---|---|---|
| DC-1 query label | `unknown_token` | `mask` | -0.0040 | 5e-07 | keep default |
| DC-2 nested tensors | `nested` | `dense` | -0.0006 | 0.39 | keep default (tie) |
| DC-3 norm position | `pre` | `post` | -0.0023 | 0.094 | keep default |
| DC-4 MLP_F | `separate` | `shared` | +0.0011 | 0.021 | tie, inside noise |
| DC-5 FFN block | none | `use_ffn` | -0.0040 | 4e-05 | keep default |
| DC-6 attention order | `sequential` | `interleaved` | +0.0005 | 0.033 | tie, inside noise |
| DC-10 softmax | `standard` | `ssmax` | +0.0016 | 2e-05 | variant better |
| DC-10 softmax | `standard` | `qassmax` | +0.0018 | 9e-05 | variant better |
| DC-12 final norm | `shared` | `split` | -0.0041 | 3e-07 | keep default |
| DC-13 logit scale | `sqrt_d` | `none` | -0.0080 | 0.73 | keep default, see below |

Scalable softmax (DC-10) is the only single flag that helps, and only slightly. The best
attention configuration found is **shared MLP_F combined with interleaved attention**
(+0.0060, p = 4e-15, 56.4% of assays), even though each of those flags alone is null.
That is an interaction effect, not an additive gain.

DC-13 needs care. The mean favours `sqrt_d` by 0.0080, but the median favours `none` by
0.0020 and `none` wins 53.4% of assays. Removing the logit temperature is fine on most
assays and catastrophic on a few, so `sqrt_d` is selected for stability rather than for
mean performance.

### Caveats

* One seed. Differences below about 0.005 are not resolvable.
* Mean delta AUPRC per support size is **not** comparable across support sizes: the
  number of qualifying test assays falls from 154 at n=16 to 29 at n=256 and 11 at n=512.
  Comparisons across support sizes must be restricted to a common assay set.
* MIC results from earlier runs are provisional until label binarization is finalised.

## Repository structure

```
model.py              PTN, encoders (ECFPEncoder, FSMolGNNEncoder), prototype heads
context_model.py      CrossAttentionProtoNet and all its configurable design choices
train.py              episodic training loop, early stopping, checkpointing
evaluate.py           FS-Mol test grid and DrugOOD evaluation, head registry
data.py               assay loading, episode sampling, support and query splits
featurize.py          SMILES to graph and fingerprint featurization
mic_loader.py         loaders for the two MIC datasets
config.py             paths and defaults, driven by environment variables
main_ptn.py           entry point for PTN
main_attention.py     entry point for the attention model
Analysis/             figure and measurement scripts (no model required for Analysis/data)
tests/                verification suite, see below
condor/               HTCondor job files for the university GPU cluster
outputs/              generated figures and per-run CSVs (CSVs are not committed)
```

### condor/

Job submission files for the HTCondor scheduler on the university GPU cluster. These are
specific to that cluster and are not needed to run anything locally.

```
setup_env.sub/.sh     builds the virtualenv on the cluster once, before any training
run_job.sh            wrapper every job executes: activates the venv, sets thread
                      environment variables, runs the given python script
convergence.sub       the PTN versus attention convergence runs
gnn_ablation.sub      the 16-arm design-choice screening grid
tests_cpu.sub         verification layers that need no GPU
tests_gpu.sub         verification layers that need a GPU
tests.sub             both, in one job
```

Submit with `condor_submit condor/<file>.sub`. Validate a grid first with
`python tests/validate_condor_grid.py condor/<file>.sub`, which dry-runs every row and
asserts each one resolves to its own output folder. Job logs are written to
`condor/logs/` on the cluster and are not committed.

## Setup

```bash
pip install -r requirements.txt
```

**FS-Mol.** Download from [microsoft/FS-Mol](https://github.com/microsoft/FS-Mol) and
extract to `data/fsmol/`. One file per ChEMBL assay; the loader reads the precomputed
ECFP fingerprints and log-transformed labels directly.

**DrugOOD.** Place the three IC50 files under `data/drugood/`:
`lbap_core_ic50_scaffold.json`, `lbap_core_ic50_size.json`, `lbap_core_ic50_assay.json`.

Paths and a few defaults come from environment variables, so no file needs editing:

| Variable | Default | Purpose |
|---|---|---|
| `PTN_ROOT` | the repository directory | repository root |
| `PTN_DATA` | `$PTN_ROOT/data` | dataset location |
| `PTN_NUM_WORKERS` | auto | DataLoader workers. Set to `0` on Windows, see note below |
| `PTN_SUPPORT_SAMPLING` | `proportional` | `proportional` or `balanced` support class mix |

On Windows, spawn-based DataLoader workers each load torch and the CUDA libraries and can
exhaust the paging file. Set `PTN_NUM_WORKERS=0` there. On a cluster, match it to the
number of CPUs requested.

## Splits: two independent levels

Both are always in effect. They are not alternatives, and conflating them is the most
common way to misread a result here. Full semantics are in `config.py`.

`--task_level_split` decides which ASSAYS are train / val / test.

| value | meaning | datasets |
|---|---|---|
| `default` | the dataset's own prescribed task split. For FS-Mol this is the official `fsmol-0.1.json` folds (4,938 / 40 / 157). It is the only legal value for FS-Mol, because changing it breaks comparability with published FS-Mol baselines. | fsmol |
| `random` | assays assigned at random (legacy split A) | MIC |
| `document` | held out by source document, so train and test share no publication (B) | MIC |
| `time` | train on older assays, test on newer ones (C) | MIC |
| `organism` | held out by target organism (D) | MIC |
| `gram` | held out by gram stain (E) | MIC |

The five named options are MIC-only. FS-Mol ships its task split already fixed; the MIC
datasets are ours, so the task split had to be constructed. That is why one dataset has
five options and the other has none. An incompatible pairing raises instead of silently
falling back.

`--molecule_level_split` decides how support and query molecules are drawn from WITHIN a
single assay. It applies to every dataset, and it is the shift-aware training knob.

| value | meaning |
|---|---|
| `random` | support and query drawn i.i.d. from the assay (in-distribution control) |
| `scaffold` | query holds out whole Bemis-Murcko scaffolds absent from the support set |
| `similarity` | query holds out Butina clusters at `SCAFFOLD_OOD_CUTOFF` absent from support |

This is training-time episode construction only. Evaluation independently sweeps four
eval splits (random, scaffold, similarity, size) whatever the model trained on, so one
run produces the full evaluation table. Note `size` is an evaluation split only.

The older `--mic_split` and `--training_split` flags still work as hidden aliases, so
submit files written before the rename keep running.

## Running

```bash
# PTN on FS-Mol, train then evaluate
python main_ptn.py --dataset fsmol --fsmol_tasks benchmark --encoder gnn \
    --molecule_level_split random --n_support 64 --seed 0

# attention model, same protocol
python main_attention.py --dataset fsmol --fsmol_tasks benchmark --encoder gnn \
    --molecule_level_split random --n_support 64 --seed 0

# run to convergence instead of a fixed 100 epochs (early stopping decides the length)
python main_attention.py --n_epochs 300 ...

# a design-choice variant. Each distinct configuration writes to its own
# outputs/<run_tag>/ folder, so runs cannot overwrite each other
python main_attention.py --softmax_mode ssmax ...
python main_attention.py --no-separate_mlp_f --attn_order interleaved ...
python main_attention.py --d_attn 512 --mlp_f_hidden 512 ...

# multi-size support schedule
python main_attention.py --n_support 16+32+64 ...

# resolve and print a configuration without touching data or the GPU
python main_attention.py --dry_run ...
```

`--n_support` accepts a single integer or several joined with `+`. An assay that cannot
supply the requested support size plus two query molecules, with both classes present in
both folds, is skipped rather than shrunk, so the support size is exact.

## Tests

```bash
python tests/run_all.py              # everything
python tests/run_all.py --fast       # skip the layers that train
python tests/run_all.py --cpu-only   # only layers that never touch CUDA
```

The layers, cheapest first: static source invariants; path and configuration resolution;
an attention mechanism audit that asserts there is no query-to-query information flow, no
label leakage into the query side, no leakage across episodes within a batch, a shared
metric space for support and query, and exact support sizes; Condor grid validation; unit
and numerical tests for every configurable design choice; and an end-to-end run on real
data.

## References

* Stanley et al., *FS-Mol: A Few-Shot Learning Dataset of Molecules*, NeurIPS 2021
  Datasets and Benchmarks.
* Snell et al., *Prototypical Networks for Few-shot Learning*, NeurIPS 2017.
* Ji et al., *DrugOOD: Out-of-Distribution Dataset Curator and Benchmark for
  AI-aided Drug Discovery*, 2022.
* Nakanishi et al., *Scalable-Softmax Is Superior for Attention*, 2025.
