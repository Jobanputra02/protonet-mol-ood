"""
Training Loop: FS-Mol Pretraining
==================================
Epoch-based training with gradient accumulation matching the FS-Mol paper protocol:
  - n_epochs outer loop; validates and saves at end of each epoch
  - tasks_per_batch: how many episodes are accumulated per optimizer step (default 16)
  - Streams from ALL training files - no pool size limit
  - Constant LR (FS-Mol paper default; no scheduler)

Both GNN and ECFP use batch_size=1 and accumulate tasks_per_batch forward passes
per optimizer step. Streaming over all 26k assays produces variable query sizes
(small assays may have fewer molecules than n_query), so batching > 1 episode
would fail collation. Gradient accumulation over tasks_per_batch passes produces
the same effective gradient as a single batched forward pass over tasks_per_batch.
"""

import os
import random
from typing import Union
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from model import (PrototypicalNetworkRegression, PrototypicalNetworkClassification,
                   ECFPEncoder, FSMolGNNEncoder, _encode_many)
from sklearn.metrics import average_precision_score
from data import FSMolEpisodeDataset, FSMolGraphEpisodeDataset, graph_episode_collate


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _encoder_config(encoder) -> dict:
    """Serialisable config dict for a given encoder - stored inside each checkpoint."""
    if isinstance(encoder, FSMolGNNEncoder):
        deg = encoder.deg
        return {
            "encoder_type":    "gnn",
            "hidden_channels": encoder.node_emb.out_features,
            "num_layers":      len(encoder.gnn_layers),
            "embedding_dim":   encoder.fc[-1].out_features,
            "deg":             deg.tolist() if deg is not None else None,
        }
    else:  # ECFPEncoder
        return {
            "encoder_type":  "ecfp",
            "hidden_dim":    encoder.network[0].out_features,
            "embedding_dim": encoder.network[-1].out_features,
        }


def _num_workers(default: int) -> int:
    """DataLoader worker count, overridable with the PTN_NUM_WORKERS env var.

    Defaults are unchanged (6 train / 2 val for the streaming FS-Mol path, 0 for a
    pre-built in-RAM dataset). Two reasons to override:
      - On Condor, set it to match `request_cpus`; oversubscribing starves the job.
      - On Windows, multiprocessing uses spawn rather than fork, so each worker loads
        its own copy of torch and its CUDA DLLs; six of them exhaust the paging file
        and die on startup. PTN_NUM_WORKERS=0 is the only way to run locally.

    A pre-built in-RAM dataset (the MIC path) always stays at 0 workers regardless of
    the override: spawn would copy the whole assay store into every worker.
    """
    if default == 0:
        return 0
    v = os.environ.get("PTN_NUM_WORKERS")
    if v is None or not v.strip():
        return default
    try:
        return max(0, int(v))
    except ValueError:
        print(f"  [warn] PTN_NUM_WORKERS={v!r} is not an integer - using {default}")
        return default


def _worker_init_fn(worker_id: int) -> None:
    """Give each DataLoader worker a different random seed so episodes don't correlate."""
    seed = int(torch.initial_seed()) % (2 ** 32) + worker_id
    np.random.seed(seed)
    random.seed(seed)


def _make_loaders(encoder, train_files, val_files,
                  n_episodes_train, n_episodes_val,
                  n_support, n_query, training_split,
                  use_binary_labels: bool = False):
    """Return (train_loader, val_loader).

    train_files / val_files can be:
      - list[str]  : .jsonl.gz file paths (FS-Mol path, builds FSMolEpisodeDataset)
      - torch Dataset : pre-built dataset e.g. MicEpisodeDataset (used as-is)
    """
    from torch.utils.data import Dataset as _Dataset
    is_prebuilt = isinstance(train_files, _Dataset)
    is_gnn      = isinstance(encoder, FSMolGNNEncoder)

    if is_prebuilt:
        train_dataset = train_files
        val_dataset   = val_files
        collate_fn    = graph_episode_collate if is_gnn else None
    else:
        is_fsmol_gnn = is_gnn
        DatasetCls   = FSMolGraphEpisodeDataset if is_gnn else FSMolEpisodeDataset
        collate_fn   = graph_episode_collate if is_gnn else None
        gnn_kwargs   = {"fsmol_style": is_fsmol_gnn} if is_gnn else {}
        train_dataset = DatasetCls(
            train_files, n_episodes_train, n_support, n_query,
            training_split=training_split, use_binary_labels=use_binary_labels, **gnn_kwargs,
        )
        # Validation uses the same training_split so scaffold/similarity models are
        # early-stopped on OOD val episodes, matching the training objective.
        val_dataset = DatasetCls(
            val_files, n_episodes_val, n_support, n_query,
            training_split=training_split, use_binary_labels=use_binary_labels, **gnn_kwargs,
        )

    # batch_size=1 for all encoders - variable query sizes prevent larger batches.
    # Gradient accumulation over tasks_per_batch passes gives same effective gradient.
    n_tr = _num_workers(0 if is_prebuilt else 6)
    n_va = _num_workers(0 if is_prebuilt else 2)
    train_loader = DataLoader(
        train_dataset, batch_size=1, shuffle=False,
        num_workers=n_tr,
        pin_memory=not is_gnn,
        prefetch_factor=None if n_tr == 0 else 4,
        collate_fn=collate_fn, worker_init_fn=_worker_init_fn,
        persistent_workers=n_tr > 0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False,
        num_workers=n_va,
        pin_memory=not is_gnn,
        prefetch_factor=None if n_va == 0 else 2,
        collate_fn=collate_fn, worker_init_fn=_worker_init_fn,
        persistent_workers=n_va > 0,
    )
    return train_loader, val_loader


def _batch_to_device(batch, device):
    """Move (support_input, support_labels, query_input, query_labels) to device."""
    s_in, s_lbl, q_in, q_lbl = batch
    return s_in.to(device), s_lbl.to(device), q_in.to(device), q_lbl.to(device)


# =============================================================================
# CLASSIFICATION TRAINING
# =============================================================================

def _val_dauprc_mahalanobis(model, sup_in, sup_lbl, qry_in, qry_lbl) -> list[float]:
    """Per-episode PN-M delta AUPRC, matching the FS-Mol evaluation protocol.

    The batched training head is Euclidean-only (model._pn_head_batched), so PN-M has to
    be computed per episode. The encoder runs ONCE per batch via _encode_many and the
    per-episode loop then works on embeddings, which keeps the cost to a 2x matrix
    inverse per episode: negligible against the 200 val episodes per epoch.

    Works for both model types because PrototypicalNetworkClassification and
    CrossAttentionProtoNet expose the same predict_from_embeddings(distance=...) API.
    For the context model this correctly re-runs MLP_F + attention, since labels are
    needed at attention time and cannot be factored out.
    """
    core = model.module if hasattr(model, "module") else model
    B, n_sup = sup_lbl.shape
    n_qry = qry_lbl.shape[1]
    sup_enc = _encode_many(core.encoder, sup_in, B, n_sup)
    qry_enc = _encode_many(core.encoder, qry_in, B, n_qry)
    out: list[float] = []
    for b in range(B):
        yb = (qry_lbl[b] > 0.5).long().detach().cpu().numpy()
        # Degenerate episodes have no defined AUPRC.
        if not 0 < int(yb.sum()) < len(yb):
            continue
        sl = sup_lbl[b]
        if not (0 < int((sl > 0.5).sum()) < sl.numel()):
            continue
        p = core.predict_from_embeddings(sup_enc[b].float(), sl,
                                        qry_enc[b].float(), distance="mahalanobis")
        pn = p.float().detach().cpu().numpy()
        if not np.all(np.isfinite(pn)):
            continue
        out.append(float(average_precision_score(yb, pn)) - float(yb.mean()))
    return out


def pretrain_classification(
    encoder,
    train_assays,          # list[str] file paths OR pre-built Dataset (e.g. MicEpisodeDataset)
    val_assays,            # list[str] file paths OR pre-built Dataset
    n_epochs: int = 100,
    tasks_per_batch: int = 16,        # episodes accumulated per optimizer step
    n_support: Union[int, list] = 64,  # fixed int or list[int] drawn per episode
    n_query: int = 256,               # FS-Mol paper episode size
    n_episodes_train: int = 1000,     # episodes per epoch
    n_episodes_val: int = 200,        # val episodes per epoch (~5 per val assay)
    lr: float = 1e-4,                 # FS-Mol paper default (GNN); 1e-3 for ECFP
    save_path: str = "ptn_ecfp_classification.pt",
    training_split: str = "random",   # "random" | "scaffold" | "similarity"
    seed: int = 42,
    train_distance: str = "euclidean",  # "euclidean" | "mahalanobis" (FS-Mol paper default)
    model=None,                        # if None, build PrototypicalNetworkClassification(encoder)
    model_config: dict | None = None,  # extra config saved in checkpoint (e.g. context model args)
    # -- Optimisation stability --------------------------------
    # Defaults reproduce the previous behaviour exactly: no warmup, clip at 10.0,
    # one LR for every parameter. Attention models are the reason these exist -
    # CrossAttentionProtoNet diverged (BCE ≈ 6.4) on curated_mic splits C and D at
    # lr=1e-3 while the plain PTN trained fine on the same episodes.
    warmup_steps: int = 0,             # linear LR warmup over this many optimizer steps
    grad_clip: float = 10.0,           # max grad-norm; <= 0 disables clipping
    lr_attn: float | None = None,      # separate LR for non-encoder params (attention,
                                       # MLP_F, label embeddings); None = use `lr`
    # -- Model selection head -------------------------------
    # Which head's val delta AUPRC drives checkpointing and early stopping.
    #   "mahalanobis"  PN-M, the FS-Mol evaluation protocol head and the head that
    #                  discriminates between configurations. The default.
    #   "euclidean"    PN-E, matching the training distance. Legacy behaviour; this is
    #                  what every run before 2026-11-26 used.
    # Both are logged every epoch regardless. They are NEVER averaged: PN-E and PN-M are
    # different estimators, so a mean of them is not a quantity anything measures.
    val_select_head: str = "mahalanobis",
):
    if val_select_head not in ("euclidean", "mahalanobis"):
        raise ValueError(
            f"val_select_head must be 'euclidean' or 'mahalanobis'; got {val_select_head!r}")
    """
    Epoch-based episodic training for PrototypicalNetworkClassification (BCE loss).
    Gradient accumulation over tasks_per_batch=16 episodes per optimizer step.
    Streams from ALL training files each epoch. Validates and saves per epoch.
    """
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    is_gnn  = isinstance(encoder, FSMolGNNEncoder)
    n_accum = tasks_per_batch

    train_loader, val_loader = _make_loaders(
        encoder, train_assays, val_assays,
        n_episodes_train, n_episodes_val,
        n_support, n_query, training_split,
        use_binary_labels=True,   # classification always trains with pre-binarised ChEMBL labels
    )

    if model is None:
        model = PrototypicalNetworkClassification(encoder).to(device)
    else:
        model = model.to(device)

    # Optimizer: optionally a lower LR for the encoder than for the attention stack.
    if lr_attn is not None and hasattr(model, "encoder"):
        enc_ids     = {id(p) for p in model.encoder.parameters()}
        enc_params  = [p for p in model.parameters()
                       if p.requires_grad and id(p) in enc_ids]
        head_params = [p for p in model.parameters()
                       if p.requires_grad and id(p) not in enc_ids]
        optimizer   = optim.Adam([{"params": enc_params,  "lr": lr},
                                  {"params": head_params, "lr": lr_attn}])
        print(f"  Param groups: encoder lr={lr}  |  attention/MLP lr={lr_attn}")
    else:
        optimizer = optim.Adam(model.parameters(), lr=lr)

    # Linear warmup. Pre-norm residual blocks tolerate a cold start better than
    # post-norm ones, so warmup matters most with norm_position="post".
    if warmup_steps > 0:
        scheduler = optim.lr_scheduler.LambdaLR(
            optimizer, lambda s: min(1.0, float(s + 1) / float(warmup_steps)))
        print(f"  LR warmup: linear over {warmup_steps} optimizer steps")
    else:
        scheduler = None

    use_amp   = (device.type == "cuda")
    amp_dtype = (torch.bfloat16
                 if use_amp and torch.cuda.is_bf16_supported()
                 else torch.float16)
    print(f"  AMP dtype: {amp_dtype} (bf16 supported: {torch.cuda.is_bf16_supported() if use_amp else 'N/A'})")

    encoder_cfg         = _encoder_config(encoder)
    best_val_dauprc     = -float("inf")
    no_improve          = 0
    is_prebuilt_ds      = not isinstance(train_assays, list)
    # MIC (prebuilt) always uses patience=25; fsmol+GNN uses 50 (large dataset, slow convergence)
    early_stop_patience = 25 if is_prebuilt_ds else (50 if is_gnn else 25)

    print(f"  Epochs: {n_epochs}  |  Tasks/step: {tasks_per_batch}  |  LR: {lr}  |  "
          f"training_split: {training_split}  |  train_distance: {train_distance}  |  "
          f"grad_clip: {grad_clip}")
    _tr_desc = f"{len(train_assays)} files" if isinstance(train_assays, list) else f"{len(train_assays)} episodes/epoch"
    _va_desc = f"{len(val_assays)} files"   if isinstance(val_assays,   list) else f"{len(val_assays)} episodes/epoch"
    print(f"  Train: {_tr_desc}  |  Val: {_va_desc}")
    print(f"  Episodes/epoch: {n_episodes_train}  |  Steps/epoch: ~{n_episodes_train // tasks_per_batch}")

    for epoch in range(1, n_epochs + 1):
        # ------------------------------------------------------------------
        # Training
        # ------------------------------------------------------------------
        model.train()
        optimizer.zero_grad()
        accum_count    = 0
        step           = 0
        epoch_loss_buf:   list[float] = []
        epoch_dauprc_buf: list[float] = []

        for batch in train_loader:
            s_in, s_lbl, q_in, q_lbl = _batch_to_device(batch, device)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss, metrics = model.compute_loss_batched(s_in, s_lbl, q_in, q_lbl,
                                                           train_distance=train_distance)

            (loss / n_accum).backward()
            accum_count += 1
            epoch_loss_buf.append(loss.item())
            if not np.isnan(metrics["delta_auprc"]):
                epoch_dauprc_buf.append(metrics["delta_auprc"])

            if accum_count == n_accum:
                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad()
                accum_count = 0
                step += 1

        # discard any partial accumulated batch at epoch end
        if accum_count > 0:
            optimizer.zero_grad()

        # ------------------------------------------------------------------
        # Validation
        # ------------------------------------------------------------------
        model.eval()
        val_dauprc_buf: list[float] = []
        val_pnm_buf:    list[float] = []
        val_bce_buf:    list[float] = []
        with torch.no_grad():
            for vbatch in val_loader:
                vs_in, vs_lbl, vq_in, vq_lbl = _batch_to_device(vbatch, device)
                with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                    enabled=use_amp):
                    vloss, vmet = model.compute_loss_batched(vs_in, vs_lbl, vq_in, vq_lbl,
                                                             train_distance=train_distance)
                val_bce_buf.append(vloss.item())
                if not np.isnan(vmet["delta_auprc"]):
                    val_dauprc_buf.append(vmet["delta_auprc"])
                # PN-M, outside autocast: the covariance inverse runs in float32.
                val_pnm_buf.extend(
                    _val_dauprc_mahalanobis(model, vs_in, vs_lbl, vq_in, vq_lbl))

        train_dauprc = float(np.nanmean(epoch_dauprc_buf)) if epoch_dauprc_buf else float("nan")
        train_loss   = float(np.mean(epoch_loss_buf))       if epoch_loss_buf   else float("nan")
        val_dauprc   = float(np.mean(val_dauprc_buf))       if val_dauprc_buf   else float("nan")
        val_pnm      = float(np.mean(val_pnm_buf))          if val_pnm_buf      else float("nan")
        # Selection scalar. One head, never a blend of the two.
        val_select   = val_pnm if val_select_head == "mahalanobis" else val_dauprc

        print(
            f"Epoch {epoch:3d}/{n_epochs} | Steps: {step} | "
            f"Train BCE: {train_loss:.4f} | Train dAUPRC: {train_dauprc:+.4f} | "
            f"Val PN-E: {val_dauprc:+.4f} | Val PN-M: {val_pnm:+.4f} "
            f"(selecting on {'PN-M' if val_select_head == 'mahalanobis' else 'PN-E'})"
        )

        # ------------------------------------------------------------------
        # Checkpoint + early stopping
        # ------------------------------------------------------------------
        if val_select > best_val_dauprc:
            best_val_dauprc = val_select
            no_improve      = 0
            saved_model_type = (model_config or {}).get("model_type", "classification")
            torch.save({
                "epoch":               epoch,
                "model_state_dict":    model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_delta_auprc":     best_val_dauprc,
                "val_select_head":     val_select_head,
                "val_delta_auprc_pne": val_dauprc,
                "val_delta_auprc_pnm": val_pnm,
                "config": {
                    "model_type":      saved_model_type,
                    "n_support":       n_support,
                    "training_split":  training_split,
                    "train_distance":  train_distance,
                    **encoder_cfg,
                    **(model_config or {}),
                },
            }, save_path)
            print(f"  -> Saved best model (Val dAUPRC: {best_val_dauprc:+.4f})")
        else:
            no_improve += 1
            if no_improve >= early_stop_patience:
                print(f"\nEarly stopping at epoch {epoch} "
                      f"(no improvement for {early_stop_patience} epochs).")
                break

    print(f"\nPretraining complete. Best Val dAUPRC: {best_val_dauprc:+.4f}")
    return model


# =============================================================================
# REGRESSION TRAINING
# =============================================================================

def pretrain_regression(
    encoder,
    train_assays,   # list[str] file paths OR pre-built Dataset
    val_assays,     # list[str] file paths OR pre-built Dataset
    n_epochs: int = 100,
    tasks_per_batch: int = 16,
    n_support: Union[int, list] = 64,  # fixed int or list[int] drawn per episode
    n_query: int = 256,
    n_episodes_train: int = 1000,
    n_episodes_val: int = 200,
    lr: float = 1e-4,
    save_path: str = "ptn_ecfp_regression.pt",
    training_split: str = "random",   # "random" | "scaffold" | "similarity"
    seed: int = 42,
):
    """
    Epoch-based episodic training for PrototypicalNetworkRegression (MSE loss).
    Same protocol as pretrain_classification but minimises RMSE.
    """
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    is_gnn  = isinstance(encoder, FSMolGNNEncoder)
    n_accum = tasks_per_batch

    train_loader, val_loader = _make_loaders(
        encoder, train_assays, val_assays,
        n_episodes_train, n_episodes_val,
        n_support, n_query, training_split,
    )

    model     = PrototypicalNetworkRegression(encoder).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    use_amp   = (device.type == "cuda")
    amp_dtype = (torch.bfloat16
                 if use_amp and torch.cuda.is_bf16_supported()
                 else torch.float16)
    print(f"  AMP dtype: {amp_dtype} (bf16 supported: {torch.cuda.is_bf16_supported() if use_amp else 'N/A'})")

    encoder_cfg         = _encoder_config(encoder)
    best_val_rmse       = float("inf")
    no_improve          = 0
    is_prebuilt_ds      = not isinstance(train_assays, list)
    early_stop_patience = 25 if is_prebuilt_ds else (50 if is_gnn else 25)

    print(f"  Epochs: {n_epochs}  |  Tasks/step: {tasks_per_batch}  |  LR: {lr}  |  training_split: {training_split}")
    _tr_desc = f"{len(train_assays)} files" if isinstance(train_assays, list) else f"{len(train_assays)} episodes/epoch"
    _va_desc = f"{len(val_assays)} files"   if isinstance(val_assays,   list) else f"{len(val_assays)} episodes/epoch"
    print(f"  Train: {_tr_desc}  |  Val: {_va_desc}")

    for epoch in range(1, n_epochs + 1):
        # ------------------------------------------------------------------
        # Training
        # ------------------------------------------------------------------
        model.train()
        optimizer.zero_grad()
        accum_count   = 0
        step          = 0
        epoch_loss_buf: list[float] = []
        epoch_rmse_buf: list[float] = []

        for batch in train_loader:
            s_in, s_lbl, q_in, q_lbl = _batch_to_device(batch, device)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss, metrics = model.compute_loss_batched(s_in, s_lbl, q_in, q_lbl)

            (loss / n_accum).backward()
            accum_count += 1
            epoch_loss_buf.append(loss.item())
            epoch_rmse_buf.append(metrics["rmse"])

            if accum_count == n_accum:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
                optimizer.zero_grad()
                accum_count = 0
                step += 1

        if accum_count > 0:
            optimizer.zero_grad()

        # ------------------------------------------------------------------
        # Validation
        # ------------------------------------------------------------------
        model.eval()
        val_rmse_buf: list[float] = []
        val_mae_buf:  list[float] = []
        with torch.no_grad():
            for vbatch in val_loader:
                vs_in, vs_lbl, vq_in, vq_lbl = _batch_to_device(vbatch, device)
                with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                    enabled=use_amp):
                    _, vmet = model.compute_loss_batched(vs_in, vs_lbl, vq_in, vq_lbl)
                val_rmse_buf.append(vmet["rmse"])
                val_mae_buf.append(vmet["mae"])

        train_rmse = float(np.mean(epoch_rmse_buf)) if epoch_rmse_buf else float("nan")
        train_loss = float(np.mean(epoch_loss_buf)) if epoch_loss_buf else float("nan")
        val_rmse   = float(np.mean(val_rmse_buf))   if val_rmse_buf   else float("nan")
        val_mae    = float(np.mean(val_mae_buf))     if val_mae_buf    else float("nan")

        print(
            f"Epoch {epoch:3d}/{n_epochs} | Steps: {step} | "
            f"Train Loss: {train_loss:.4f} | Train RMSE: {train_rmse:.4f} | "
            f"Val RMSE: {val_rmse:.4f} | Val MAE: {val_mae:.4f}"
        )

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            no_improve    = 0
            torch.save({
                "epoch":               epoch,
                "model_state_dict":    model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_rmse":            best_val_rmse,
                "config": {
                    "model_type":     "regression",
                    "n_support":      n_support,
                    "training_split": training_split,
                    **encoder_cfg,
                },
            }, save_path)
            print(f"  -> Saved best model (Val RMSE: {best_val_rmse:.4f})")
        else:
            no_improve += 1
            if no_improve >= early_stop_patience:
                print(f"\nEarly stopping at epoch {epoch} "
                      f"(no improvement for {early_stop_patience} epochs).")
                break

    print(f"\nPretraining complete. Best Val RMSE: {best_val_rmse:.4f}")
    return model
