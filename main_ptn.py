#!/usr/bin/env python
"""
Prototypical Network training and evaluation on FS-Mol / DrugOOD.

Edit the CONFIG block, then: python main_ptn.py

    SKIP_TRAINING | ECFP_HEADS | EMB_HEADS | action
    --------------+------------+-----------+----------------------------------
      False       |  (any)     |  (any)    | train, then evaluate heads
      False       | commented  | commented | train only
      True        |  present   |  present  | evaluate existing checkpoint
      True        |  present   | commented | model-free ECFP baselines only
"""
import os
import torch

from config import (
    TASK_LEVEL_SPLITS, MOLECULE_LEVEL_SPLITS, TASK_LEVEL_SPLIT_CODES,
    resolve_task_level_split,FSMOL_TRAIN, FSMOL_VAL, FSMOL_TEST, DRUGOOD_DIR,
                    BASELINE_CSV_DIR, run_ckpt_dir, run_csv_dir, make_run_tag)
from data import load_fsmol_split, load_drugood_split
from model import ECFPEncoder, FSMolGNNEncoder
from featurize import FSMOL_NODE_FEAT_DIM, compute_fsmol_degree_histogram, compute_mic_degree_histogram
from train import pretrain_classification, pretrain_regression
from evaluate import (evaluate_fsmol_test_grid, evaluate_drugood_multiscale,
                      _load_model_from_checkpoint)


# =============================================================================
# CONFIG
# =============================================================================
MODEL_HEAD     = "classification"   # "classification" | "regression"
ENCODER        = "gnn"              # "ecfp" | "gnn"
TRAIN_DISTANCE = "euclidean"        # "euclidean" | "mahalanobis"
N_SUPPORT      = 64                 # int  OR  list[int] e.g. [16, 32, 64]
SEED           = 0
SKIP_TRAINING  = False
N_EPOCHS       = 100                # max epochs; early stopping decides actual length
# Which head's val delta AUPRC drives checkpointing / early stopping. "mahalanobis" = PN-M, the FS-Mol protocol head and the head that
# discriminates between configurations. "euclidean" = PN-E, the pre-2026-11-26
# behaviour. Both are logged every epoch; they are never averaged.
VAL_SELECT_HEAD = "mahalanobis"     # "mahalanobis" | "euclidean"

# -- Dataset -------------------------------------------------------------------
# "fsmol"       : 26,868 train assays from FS-Mol (established benchmark)
# "curated_mic" : curated_mic_assays_balanced.csv  (~1,400 assays, pre-labeled)
# "chembl36_mic": chembl36_curated.csv MIC subset  (~8,400 assays, larger/noisier)
DATASET   = "fsmol"   # "fsmol" | "curated_mic" | "chembl36_mic"

# -- Splits: two independent levels, both always in effect ---------------------
# Full semantics, option lists and the dataset compatibility rule are documented in
# config.py. In short:
#   TASK_LEVEL_SPLIT      which ASSAYS are train/val/test.
#                         "default" (FS-Mol only, the official fsmol-0.1.json folds)
#                         | "random" | "document" | "time" | "organism" | "gram"
#                           (MIC only - those five are legacy splits A-E)
#   MOLECULE_LEVEL_SPLIT  how support and query are drawn WITHIN one assay; the
#                         shift-aware training knob. "random" | "scaffold" | "similarity"
TASK_LEVEL_SPLIT     = "default"
MOLECULE_LEVEL_SPLIT = "random"

# Paths and column configs for MIC datasets (relative to PTN root)
_MIC_CSVS = {
    "curated_mic":  "data/custom/curated_mic_assays_balanced.csv",
    "chembl36_mic": "data/custom/chembl36_curated.csv",
}
_MIC_SPLITS_JSONS = {
    "curated_mic":  "data/custom/mic_splits.json",
    "chembl36_mic": "data/custom/mic_splits_chembl36.json",
}
# Column configs passed to MicAssayStore - keys match MicAssayStore.__init__ kwargs
_MIC_STORE_CONFIGS = {
    "curated_mic": {
        "assay_col": "assay_chembl_id",
        "smiles_col": "canonical_smiles",
        "label_col": "is_potent",
        "label_threshold": None,
        "filter_col": None,
        "filter_val": None,
    },
    "chembl36_mic": {
        "assay_col": "group",
        "smiles_col": "canonical_smiles",
        "label_col": "target_transformed",
        "label_threshold": 6.0,      # pMIC >= 6  ->  MIC <= 1 µM (potent)
        "filter_col": "standard_type",
        "filter_val": "MIC",
    },
}

# Model-free ECFP baseline heads (comment all to skip):
ECFP_HEADS = [
    # "ecfp_proto_euclid",
    # "ecfp_proto_tanimoto",
    # "ecfp_gp_tanimoto",
    # "ecfp_logreg",
    # "ecfp_rf",
]

# Learned-embedding heads (comment all to skip model evaluation):
EMB_HEADS = [
    "emb_proto_euclid",
    "emb_proto_mahalanobis",
    "emb_logreg",
    "emb_knn",
]

BENCHMARKS    = ("fsmol_test", "drugood")
SPLITS        = ("random", "scaffold", "similarity", "size")
SUPPORT_SIZES = (16, 32, 64, 128, 256, 512)
N_REPEATS     = 5
# =============================================================================


FSMOL_TASKS = "benchmark"   # "benchmark" (4,938 official) | "all" (26,868 raw pool)


def _assay_files(split_dir, split_name=None):
    """List assay files, restricted to the official FS-Mol task list by default.

    FS-Mol ships 26,868 train tasks but the benchmark defines 4,938 (config.py).
    Using all of them is a documented FS-Mol option, but the extra 21,930 are
    unfiltered and the results are not comparable to published FS-Mol baselines.
    """
    files = sorted(os.path.join(split_dir, f)
                   for f in os.listdir(split_dir) if f.endswith(".jsonl.gz"))
    if FSMOL_TASKS == "benchmark" and split_name:
        from data import filter_to_benchmark
        files = filter_to_benchmark(files, split_name)
    return files


def _build_encoder(train_data):
    if ENCODER == "gnn":
        if DATASET == "fsmol":
            deg = compute_fsmol_degree_histogram(train_data, n_sample=500)
        else:
            deg = compute_mic_degree_histogram(train_data.store, n_sample=500)
        return FSMolGNNEncoder(node_feat_dim=FSMOL_NODE_FEAT_DIM, hidden_channels=128,
                               num_layers=10, embedding_dim=512, deg=deg, dropout=0.0)
    return ECFPEncoder(input_dim=2048, hidden_dim=512, embedding_dim=256)


def _get_train_val_data():
    """Return (train_data, val_data) - either file lists (FS-Mol) or MicEpisodeDatsets."""
    if DATASET == "fsmol":
        return _assay_files(FSMOL_TRAIN, "train"), _assay_files(FSMOL_VAL, "valid")
    # MIC path
    from mic_loader import MicAssayStore, MicEpisodeDataset, MicGraphEpisodeDataset, load_mic_split
    splits_json = _MIC_SPLITS_JSONS[DATASET]
    if not os.path.exists(splits_json):
        raise FileNotFoundError(
            f"Splits file not found: {splits_json}. "
            f"Run data/custom/mic_splits.py first."
        )
    store = MicAssayStore(_MIC_CSVS[DATASET], **_MIC_STORE_CONFIGS[DATASET])
    train_ids, val_ids, _ = load_mic_split(splits_json, MIC_SPLIT)
    DatasetCls = MicGraphEpisodeDataset if ENCODER == "gnn" else MicEpisodeDataset
    train_ds = DatasetCls(store, train_ids, n_episodes_per_epoch=1600,
                          n_support=N_SUPPORT, n_query=256,
                          training_split=TRAINING_SPLIT, use_binary_labels=True)
    val_ds   = DatasetCls(store, val_ids,   n_episodes_per_epoch=200,
                          n_support=N_SUPPORT, n_query=256,
                          training_split=TRAINING_SPLIT, use_binary_labels=True)
    return train_ds, val_ds


def _print_summary(df, label):
    print(f"\n=== FS-Mol test summary [{label}] ===")
    for split in sorted(df["split_type"].unique()):
        sub = df[df["split_type"] == split]
        tab = sub.groupby(["head", "support_size"]).agg(
            dAUPRC=("delta_auprc", "mean"), AUROC=("auroc", "mean"),
            n_assays=("assay_id", "nunique")).round(3)
        print(f"\n-- split = {split} --")
        print(tab.to_string())


if __name__ == "__main__":
    import argparse
    _p = argparse.ArgumentParser()
    _p.add_argument("--dataset",        default=DATASET,        choices=["fsmol","curated_mic","chembl36_mic"])
    _p.add_argument("--encoder",        default=ENCODER,        choices=["ecfp","gnn"])
    # The two split levels. See the CONFIG block above and config.py for semantics.
    _p.add_argument("--task_level_split",     default=TASK_LEVEL_SPLIT,
                    choices=list(TASK_LEVEL_SPLITS),
                    help="which ASSAYS are train/val/test: 'default' for fsmol, one of "
                         "random/document/time/organism/gram for MIC")
    _p.add_argument("--molecule_level_split", default=MOLECULE_LEVEL_SPLIT,
                    choices=list(MOLECULE_LEVEL_SPLITS),
                    help="how support/query are drawn WITHIN an assay (shift-aware "
                         "training): random/scaffold/similarity")
    # Deprecated aliases, hidden from --help. condor/*.sub files already written and
    # submitted pass these names; renaming without them would silently change the
    # meaning of an in-flight submit file. Default None so an explicit pass is
    # distinguishable from the new flags' defaults.
    _p.add_argument("--mic_split",      default=None, choices=["A","B","C","D","E"],
                    help=argparse.SUPPRESS)
    _p.add_argument("--training_split", default=None,
                    choices=["random","scaffold","similarity"], help=argparse.SUPPRESS)
    def _n_support(v):
        for sep in ("+", ","):          # "+" avoids embedding a comma in a
            if sep in v:               # comma-delimited Condor queue row
                return [int(x) for x in v.split(sep)]
        return int(v)

    _p.add_argument("--n_support",      default=N_SUPPORT,      type=_n_support,
                    help='int, or a comma list such as "16,32,64"')
    _p.add_argument("--seed",           default=SEED,           type=int)
    # Max epochs. train.py early-stops on val dAUPRC (patience 50 for fsmol+GNN) and
    # keeps the best-val checkpoint, so this is a CAP, not a target.
    _p.add_argument("--n_epochs",       default=N_EPOCHS,       type=int)
    _p.add_argument("--val_select_head", default=VAL_SELECT_HEAD,
                    choices=["mahalanobis", "euclidean"],
                    help="head whose val dAUPRC drives model selection "
                         "; both are always logged")
    _p.add_argument("--skip_training",  action="store_true",    default=SKIP_TRAINING)
    _p.add_argument("--fsmol_tasks",    default=FSMOL_TASKS, choices=["benchmark", "all"],
                    help="benchmark = the official 4,938-task list (see config.py)")
    _p.add_argument("--dry_run", action="store_true",
                    help="print the resolved configuration and exit, touching no data")
    _a = _p.parse_args()
    DATASET        = _a.dataset
    ENCODER        = _a.encoder
    if _a.mic_split is not None:        # deprecated alias -> named option
        _by_code = {v: k for k, v in TASK_LEVEL_SPLIT_CODES.items()}
        TASK_LEVEL_SPLIT = _by_code[_a.mic_split]
    else:
        TASK_LEVEL_SPLIT = _a.task_level_split
    MOLECULE_LEVEL_SPLIT = _a.training_split or _a.molecule_level_split
    # Letter code for mic_splits.json and output paths; also validates the pairing.
    MIC_SPLIT      = resolve_task_level_split(DATASET, TASK_LEVEL_SPLIT)
    TRAINING_SPLIT = MOLECULE_LEVEL_SPLIT
    N_EPOCHS       = _a.n_epochs
    N_SUPPORT      = _a.n_support
    SEED           = _a.seed
    SKIP_TRAINING  = _a.skip_training
    VAL_SELECT_HEAD = _a.val_select_head
    FSMOL_TASKS    = _a.fsmol_tasks

    ecfp_heads = list(ECFP_HEADS)
    emb_heads  = list(EMB_HEADS)
    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_tag    = make_run_tag(ENCODER, MODEL_HEAD, TRAINING_SPLIT, TRAIN_DISTANCE, N_SUPPORT, SEED)
    # A different epoch cap is a different experiment and must not overwrite the
    # 100-epoch screening results. Appended rather than folded into
    # make_run_tag so the default tag stays byte-identical for Analysis/model/*.py.
    if N_EPOCHS != 100:
        run_tag += f"_ep{N_EPOCHS}"
    # Selecting on PN-M picks a different epoch's weights than selecting on PN-E, so it
    # is a different experiment and must not overwrite the euclidean-selected folders
    # written before 2026-11-26. Suffix on the NEW behaviour keeps old tags valid.
    if VAL_SELECT_HEAD == "mahalanobis":
        run_tag += "_valm"
    if DATASET == "fsmol":
        ckpt_dir = run_ckpt_dir(run_tag)
    else:
        ckpt_dir = run_ckpt_dir(f"{DATASET}_split{MIC_SPLIT}/{run_tag}")
    save_path  = os.path.join(ckpt_dir, "model.pt")

    print(f"main_ptn.py | dataset={DATASET}  task_level_split={TASK_LEVEL_SPLIT}"
          f"  molecule_level_split={MOLECULE_LEVEL_SPLIT}  {run_tag}")
    print(f"  fsmol_tasks={FSMOL_TASKS}")
    print(f"  checkpoint -> {save_path}")

    if _a.dry_run:
        # Validate the configuration without touching data or the GPU, so a Condor
        # grid row can be checked before submission (tests/validate_condor_grid.py).
        print("dry run OK - configuration is valid, nothing was trained")
        raise SystemExit(0)

    test_assays = None
    if DATASET == "fsmol" and "fsmol_test" in BENCHMARKS and (emb_heads or ecfp_heads):
        test_assays = load_fsmol_split(FSMOL_TEST, max_assays=None)

    model = None
    if not SKIP_TRAINING:
        train_data, val_data = _get_train_val_data()
        encoder  = _build_encoder(train_data)
        lr       = 1e-4 if ENCODER == "gnn" else 1e-3
        pretrain_fn = pretrain_classification if MODEL_HEAD == "classification" else pretrain_regression
        os.makedirs(ckpt_dir, exist_ok=True)
        model = pretrain_fn(
            encoder, train_assays=train_data, val_assays=val_data,
            n_epochs=N_EPOCHS, tasks_per_batch=16, n_support=N_SUPPORT, n_query=256,
            n_episodes_train=1600, n_episodes_val=200, lr=lr,
            save_path=save_path, training_split=TRAINING_SPLIT, seed=SEED,
            train_distance=TRAIN_DISTANCE, val_select_head=VAL_SELECT_HEAD,
        )
        model.eval()

    if emb_heads:
        if model is None:
            model, _ = _load_model_from_checkpoint(save_path, device)
            model.eval()
        csv_dir = run_csv_dir(run_tag)
        os.makedirs(csv_dir, exist_ok=True)

        if "fsmol_test" in BENCHMARKS and DATASET == "fsmol":
            df = evaluate_fsmol_test_grid(
                model, test_assays, device, splits=SPLITS, support_sizes=SUPPORT_SIZES,
                n_repeats=N_REPEATS, head_names=emb_heads)
            fsmol_csv = os.path.join(csv_dir, "fsmol_test.csv")
            df.to_csv(fsmol_csv, index=False)
            _print_summary(df, f"{run_tag} | emb")
            print(f"  saved -> {fsmol_csv}")

        if "drugood" in BENCHMARKS and DATASET == "fsmol":
            datasets = [
                load_drugood_split(os.path.join(DRUGOOD_DIR, f"lbap_core_ic50_{s}.json"),
                                   split_type=f"lbap_core_ic50_{s}")
                for s in ("scaffold", "size", "assay")
            ]
            ddf = evaluate_drugood_multiscale(
                model, datasets, device,
                context_sizes=list(SUPPORT_SIZES), seeds=list(range(N_REPEATS)))
            ddf.to_csv(os.path.join(csv_dir, "drugood.csv"), index=False)
            print("\n=== DrugOOD summary (ood_test, mean over context sizes) ===")
            print(ddf[ddf["query_set"] == "ood_test"]
                  .groupby("split_type")[["auroc", "delta_auprc"]].mean().round(3).to_string())

    if ecfp_heads and "fsmol_test" in BENCHMARKS:
        bdf = evaluate_fsmol_test_grid(
            None, test_assays, device, splits=SPLITS, support_sizes=SUPPORT_SIZES,
            n_repeats=N_REPEATS, head_names=ecfp_heads)
        os.makedirs(BASELINE_CSV_DIR, exist_ok=True)
        base_csv = os.path.join(BASELINE_CSV_DIR, "fsmol_test.csv")
        bdf.to_csv(base_csv, index=False)
        _print_summary(bdf, "baselines")
        print(f"  saved -> {base_csv}")
