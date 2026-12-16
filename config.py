"""
Central path configuration. Paths are derived from this file's own location, so the
same code runs on any machine without editing; all other modules import their paths
from here rather than hard-coding them.

Environment overrides (set these in the Condor submit file if needed):
    PTN_ROOT          repo root            (default: the directory holding this file)
    PTN_DATA          data directory       (default: <repo>/data)
    PTN_NUM_WORKERS   DataLoader workers   (see train.py; match request_cpus on Condor)

Run tag format  (use make_run_tag() to build):
    {enc}_{head}_{split}_{distance}_{nsup}_seed{seed}

    enc:      "gnn" | "ecfp"   (use exactly these strings - no "fsmol_gnn")
    head:     "classification" | "regression"
    split:    "random" | "scaffold" | "similarity"
    distance: "euclidean" | "mahalanobis"
    nsup:     "16" | "64" | "163264"  (list[int] -> digits joined, e.g. [16,32,64] -> "163264")
    seed:     "seed0" | "seed1" | "seed2"

    Example: gnn_classification_similarity_mahalanobis_64_seed1

Output layout (per run_tag):
    outputs/<run_tag>/checkpoints/model.pt   trained model
    outputs/<run_tag>/csvs/fsmol_test.csv    FS-Mol test results
    outputs/<run_tag>/csvs/drugood.csv       DrugOOD results
    outputs/baselines/csvs/fsmol_test.csv    model-free ECFP baselines (shared)
    outputs/data_analysis/figures|csvs/      dataset-audit outputs
"""
import os

# ---------------------------------------------------------------------------
# Repo root resolution
# ---------------------------------------------------------------------------
# Resolved from this file's own location, so the same code runs unchanged on any
# machine. This replaced a probe for "/netscratch", which was specific to the old
# Pegasus cluster: on conduit2 that path does not exist, so the probe silently fell
# through to the hardcoded Windows paths and every job failed with a confusing
# "D:/Thesis/..." not-found error.
# Override with PTN_ROOT when code and data live in different trees (e.g. code in
# $HOME, data on fast scratch). Condor submit files should set it explicitly.
_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.environ.get("PTN_ROOT", _HERE)

# Data may sit outside the repo (scratch space); PTN_DATA points at the directory
# that holds fsmol/ and drugood/. Defaults to <repo>/data.
DATA_ROOT = os.environ.get("PTN_DATA", os.path.join(REPO_ROOT, "data"))

FSMOL_DIR   = os.path.join(DATA_ROOT, "fsmol")
# FS-Mol ships a LARGER raw pool than the benchmark uses. Its README:
#   "we specify which tasks are to be used with the file datasets/fsmol-0.1.json,
#    a default list of tasks for each data fold. We note that the complete dataset
#    contains many more tasks."
# Verified 2026-11-18: fsmol-0.1.json = 4,938 train tasks; entire_train_set.json =
# 26,868, which is exactly what data/fsmol/train contains. valid (40) and test (157)
# are identical in both. Training on all 26,868 is a legitimate FS-Mol option but the
# numbers are then NOT comparable to published FS-Mol baselines.
FSMOL_TASK_LIST = os.path.join(DATA_ROOT, "fsmol_meta", "fsmol-0.1.json")
DRUGOOD_DIR = os.path.join(DATA_ROOT, "drugood")
CUSTOM_DIR  = os.path.join(DATA_ROOT, "custom")
FSMOL_TRAIN = os.path.join(FSMOL_DIR, "train")
FSMOL_VAL   = os.path.join(FSMOL_DIR, "valid")
FSMOL_TEST  = os.path.join(FSMOL_DIR, "test")

# Design choice: Butina@0.70 sphere-exclusion (justified by split_ood_characterization -
# NN-Tanimoto ~0.26 with 95.5% assay retention, best OOD/retention trade-off).
# Both training (shift-aware episodes) and evaluation use this cutoff.
SCAFFOLD_OOD_CUTOFF  = 0.70
SCAFFOLD_OOD_VARIANT = "butina_c70"   # filename tag for CSVs

# ---------------------------------------------------------------------------
# Support-set class composition
# ---------------------------------------------------------------------------
# How the active/inactive composition of a support (context) set is chosen.
#   "proportional"  keep the assay's natural active fraction, guaranteeing >=1 of the
#                   minority class. This is what episodic TRAINING does
#                   (StratifiedShuffleSplit in EpisodeSampler), what the FS-Mol paper
#                   does, and what MHNfs inherits from it. It is also the only option
#                   that is realistic at deployment: on a new target you cannot build a
#                   50/50 support set without already knowing the labels you are trying
#                   to predict.
#   "balanced"      aim for 50/50, capped by class availability. Defensible on DrugOOD,
#                   whose train pool is 78-94% active, because a proportional context of
#                   16 leaves the inactive prototype built from ~1-3 molecules and the
#                   ranking metrics then measure prototype noise rather than the
#                   representation. Keep it as a reported ABLATION, not the default.
# Why this is a single central knob: DrugOOD evaluation previously hardcoded 50/50 while
# training sampled proportionally, and the code comment claimed the two matched. They did
# not, so every DrugOOD number was produced under a support distribution the model had
# never trained on. Train and eval must read the same setting.
# Override per run with PTN_SUPPORT_SAMPLING so the ablation needs no code edit.
SUPPORT_SAMPLING = os.environ.get("PTN_SUPPORT_SAMPLING", "proportional")
if SUPPORT_SAMPLING not in ("proportional", "balanced"):
    raise ValueError(
        f"PTN_SUPPORT_SAMPLING must be 'proportional' or 'balanced', "
        f"got {SUPPORT_SAMPLING!r}")

# ---------------------------------------------------------------------------
# Splits: TWO INDEPENDENT LEVELS, both always in effect
# ---------------------------------------------------------------------------
# These were previously named `mic_split` and `training_split`, which hid the fact that
# they operate at different levels and are not alternatives to each other. Every run
# chooses one value of each.
#   TASK-LEVEL SPLIT      which ASSAYS are train / val / test
#   MOLECULE-LEVEL SPLIT  how support and query molecules are drawn WITHIN one assay
# ---------------------------------------------------------------------------
# TASK_LEVEL_SPLIT - which assays the model may train on
# ---------------------------------------------------------------------------
# A model never sees a test assay during training; this split is what makes the
# benchmark few-shot in the first place.
#   "default"    Use the dataset's own prescribed task split.
#                FS-Mol: the official fsmol-0.1.json folds (4,938 train / 40 valid /
#                157 test). This is the ONLY legal value for dataset="fsmol" - FS-Mol
#                ships its task split already fixed, and changing it would break
#                comparability with every published FS-Mol baseline.
#   "random"     (= legacy split A) assays assigned at random
#   "document"   (= legacy split B) held out by source document, so train and test
#                share no publication
#   "time"       (= legacy split C) held out by time: train on older assays, test on
#                newer ones
#   "organism"   (= legacy split D) held out by target organism
#   "gram"       (= legacy split E) held out by gram stain (gram-positive vs negative)
# The five named options are MIC-ONLY (curated_mic / chembl36_mic). Those datasets are
# ours, so we had to construct the task split ourselves, which is why they have five
# options and FS-Mol has none. There is no FS-Mol equivalent of "organism" or "gram".
TASK_LEVEL_SPLITS = ("default", "random", "document", "time", "organism", "gram")

# Named option -> the single-letter code stored in mic_splits.json and used in output
# paths (outputs/<dataset>_split<LETTER>/...). Kept as letters so checkpoints and CSVs
# written before this rename stay findable.
TASK_LEVEL_SPLIT_CODES = {
    "random":   "A",
    "document": "B",
    "time":     "C",
    "organism": "D",
    "gram":     "E",
}

# ---------------------------------------------------------------------------
# MOLECULE_LEVEL_SPLIT - how one assay's molecules become support and query
# ---------------------------------------------------------------------------
# Applies to EVERY dataset, orthogonally to TASK_LEVEL_SPLIT. This is the "shift-aware
# training" knob: it decides whether the query molecules in a training
# episode are drawn from the same chemical region as the support or a held-out one.
#   "random"      support and query drawn i.i.d. from the assay - the in-distribution
#                 control condition
#   "scaffold"    query holds out whole Bemis-Murcko scaffolds that are absent from the
#                 support set
#   "similarity"  query holds out Butina clusters at the SCAFFOLD_OOD_CUTOFF above that
#                 are absent from the support set
# Note this is the TRAINING-time episode construction. Evaluation independently sweeps
# four eval splits (random / scaffold / similarity / size) regardless of what was used
# for training, so a single run yields the full evaluation table.
MOLECULE_LEVEL_SPLITS = ("random", "scaffold", "similarity")


def resolve_task_level_split(dataset: str, task_level_split: str) -> str:
    """Map a TASK_LEVEL_SPLIT name to its letter code, enforcing dataset compatibility.

    Returns the letter used in mic_splits.json and in output paths. For dataset="fsmol"
    the return value is unused (FS-Mol reads its folds from FSMOL_TASK_LIST) but is
    still defined so callers can print it unconditionally.

    Raises ValueError on a dataset/split pairing that cannot mean anything, which is the
    point of this function: before the rename, running a MIC dataset without naming a
    split silently fell through to letter "A" (the random split) and produced a run that
    looked like an OOD experiment but was not one.
    """
    if task_level_split not in TASK_LEVEL_SPLITS:
        raise ValueError(
            f"task_level_split must be one of {TASK_LEVEL_SPLITS}, "
            f"got {task_level_split!r}")
    if dataset == "fsmol":
        if task_level_split != "default":
            raise ValueError(
                f"task_level_split={task_level_split!r} is MIC-only. FS-Mol's task split "
                f"is fixed by fsmol-0.1.json; use task_level_split='default'.")
        return "A"   # unused for fsmol
    if task_level_split == "default":
        raise ValueError(
            f"dataset={dataset!r} has no prescribed task split, so 'default' is not "
            f"meaningful. Choose one of {sorted(TASK_LEVEL_SPLIT_CODES)}.")
    return TASK_LEVEL_SPLIT_CODES[task_level_split]


OUTPUT_DIR       = os.path.join(REPO_ROOT, "outputs")
BASELINE_CSV_DIR = os.path.join(OUTPUT_DIR, "baselines", "csvs")

# Dataset-audit scripts (Analysis/data) write here.
DATA_ANALYSIS_FIGURES_DIR = os.path.join(OUTPUT_DIR, "data_analysis", "figures")
DATA_ANALYSIS_RESULTS_DIR = os.path.join(OUTPUT_DIR, "data_analysis", "csvs")


def run_ckpt_dir(run_tag: str) -> str:
    """outputs/<run_tag>/checkpoints - holds model.pt for this run."""
    return os.path.join(OUTPUT_DIR, run_tag, "checkpoints")


def run_csv_dir(run_tag: str) -> str:
    """outputs/<run_tag>/csvs - holds this run's result CSVs."""
    return os.path.join(OUTPUT_DIR, run_tag, "csvs")


def run_fig_dir(run_tag: str) -> str:
    """outputs/<run_tag>/figures - holds this run's figures."""
    return os.path.join(OUTPUT_DIR, run_tag, "figures")


def make_run_tag(encoder: str, head: str, training_split: str,
                 train_distance: str, n_support, seed: int) -> str:
    """
    Build the canonical run identifier used as the output folder name.
    Format: {enc}_{head}_{split}_{distance}_{nsup}_seed{seed}

    encoder:   "gnn" | "ecfp"
    n_support: int -> str(int); list[int] -> digits joined ("163264" for [16,32,64])
    """
    if isinstance(n_support, (list, tuple)):
        nsup = "".join(str(x) for x in sorted(n_support))
    else:
        nsup = str(int(n_support))
    return f"{encoder}_{head}_{training_split}_{train_distance}_{nsup}_seed{seed}"
