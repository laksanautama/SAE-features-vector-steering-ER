#!/usr/bin/env python3
# %% [markdown]
# # Layer Probing Validation — Full SP2 Per Layer
#
# This notebook runs the **exact same SP2 pipeline** as `run_sp2_optimization.py`
# in single-layer mode, but loops over pre-selected validation layers
# (early, middle, late) to validate that probing-selected layers produce
# better steering.
#
# **Key guarantee**: Running this for layer X produces **identical** results
# to `run_sp2_optimization.py --mode single` at layer X, because it uses:
# - Same 2D alpha `(n_emo, n_cand)` — emotion-conditioned
# - Same `MultiLayerSteeringContext`
# - Same `ReduceLROnPlateau` scheduler
# - Same train/eval split handling
# - Same hyperparameters from `datasets.yaml`
#
# Supports running multiple languages in one go — the model stays loaded
# across languages, only the data and SP1 candidates change.

# %% [markdown]
# ## 0. Configuration
# Modify these parameters for your experiment.

# %%
# ──────────────────────────────────────────────────
# USER CONFIG — change these
# ──────────────────────────────────────────────────
LANGUAGES       = ["indonesia", "javanese", "sundanese", "swahili", "yoruba", "isizulu"]
MODEL_ID        = "google/gemma-2-2b"
WIDTH           = "16k"

# Validation layers: set to None for automatic 9-layer sampling,
# or provide a list like [0, 8, 12, 18, 24, 35]
VALIDATION_LAYERS = None

# %% [markdown]
# ## 1. Imports & shared setup

# %%
import gc
import json
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from pathlib import Path
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import f1_score
from sentence_transformers import SentenceTransformer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

import sys; sys.path.insert(0, str(Path(".").resolve()))
from src.config import (load_experiment_config, load_dataset_registry,
                         get_model_config, get_width_config, get_sae_id,
                         model_slug, resolve_output_dir, resolve_sae_explns_dir,
                         hf_login)
from src.data import load_binary_pairs
from src.model import load_model_and_tokenizer, free_model, get_token_ids, DEVICE, clear_hf_cache
from src.sae import load_pretrained_sae_decoder
from src.steering import MultiLayerSteeringContext
from src.evaluation import threshold_sweep
from src.prompt import build_binary_prompt
from src.utils import save_json, ensure_dir, plot_training_curves

# %%
hf_login()

exp_config = load_experiment_config()
ds_reg     = load_dataset_registry()
sp1_cfg    = ds_reg.get("sp1", {})
sp2_cfg    = ds_reg.get("sp2", {})

# Resolve validation layers (model-dependent, not language-dependent)
model_cfg = get_model_config(MODEL_ID)
N = model_cfg["n_layers"]

if VALIDATION_LAYERS is None:
    third  = N // 3
    early  = [0, third // 2, third - 1]
    middle = [third, N // 2, 2 * third - 1]
    late   = [2 * third, N - N // 6, N - 2]
    VALIDATION_LAYERS = sorted(set(early + middle + late))

BASE_VALIDATION_LAYERS = sorted(VALIDATION_LAYERS)   # shared base; per-language best layer added later

print(f"Model: {MODEL_ID}, N_layers: {N}")
print(f"Languages: {LANGUAGES}")
print(f"Base validation layers ({len(BASE_VALIDATION_LAYERS)}): {BASE_VALIDATION_LAYERS}")

# %% [markdown]
# ## 2. Shared helper functions
# These are copied verbatim from `run_sp2_optimization.py` and `run_sp1_semantic.py`.

# %%
# ═══════════════════════════════════════════════════════════════
# SP1 Semantic helpers
# ═══════════════════════════════════════════════════════════════

def build_task_prompt(language, emotion_classes):
    emotions_str = ", ".join(emotion_classes)
    return (
        f"Detecting and recognising human emotions expressed in {language} text. "
        f"The target emotions are: {emotions_str}. "
        f"Cultural norms, social context, idiomatic expressions, politeness strategies, "
        f"indirect speech, and community-specific emotional displays in {language} "
        f"are important for correctly interpreting emotional cues."
    )


def load_sae_repo(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"SAE explanations not found: {path}")
    with open(path) as f:
        ch = f.read(1); f.seek(0)
        repo = json.load(f) if ch == "[" else [json.loads(l) for l in f if l.strip()]
    for feat in repo:
        if "index" not in feat:
            feat["index"] = int(feat["id"].split(":")[-1])
        else:
            feat["index"] = int(feat["index"])
        feat["description"] = feat.get("description") or feat.get("explanationText", "")
    total = len(repo)
    repo = [f for f in repo if f["description"].strip()]
    print(f"    Loaded: {total} total, {len(repo)} with descriptions")
    return repo


def candidate_retrieval(repo, e_task, encoder, epsilon):
    descriptions = [feat["description"] for feat in repo]
    e_feats = encoder.encode(descriptions, normalize_embeddings=True, show_progress_bar=False)
    all_scores = (e_feats @ e_task.T).squeeze()
    result_df = pd.DataFrame(repo).copy()
    result_df["similarity"] = all_scores
    result_df = result_df.sort_values("similarity", ascending=False)
    f_cand_df = result_df[result_df["similarity"] >= epsilon].reset_index(drop=True)
    print(f"    |F|={len(repo)}, |F_cand|={len(f_cand_df)}, eps={epsilon}")
    return f_cand_df


# ═══════════════════════════════════════════════════════════════
# SP2 helpers — identical to run_sp2_optimization.py
# ═══════════════════════════════════════════════════════════════

def prepare_batches(df, tokenizer, emotion_to_idx, unique_layers, emo_to_layer,
                    batch_size, max_seq_len):
    """Identical to run_sp2_optimization.py::prepare_batches"""
    prompts = [build_binary_prompt(r["text"], r["emotion_query"]) for _, r in df.iterrows()]
    labels  = torch.tensor(df["label"].values, dtype=torch.float32)
    emo_ids = torch.tensor([emotion_to_idx[e] for e in df["emotion_query"]], dtype=torch.long)

    emo_to_layer_idx = {e: unique_layers.index(emo_to_layer[e])
                        for e in emotion_to_idx if e in emo_to_layer}
    layer_ids = torch.tensor([emo_to_layer_idx.get(e, 0) for e in df["emotion_query"]],
                             dtype=torch.long)

    batches = []
    for i in range(0, len(prompts), batch_size):
        enc = tokenizer(prompts[i:i + batch_size], return_tensors="pt", padding=True,
                        truncation=True, max_length=max_seq_len).to(DEVICE)
        batches.append((
            enc.input_ids, enc.attention_mask,
            labels[i:i + batch_size].to(DEVICE),
            emo_ids[i:i + batch_size].to(DEVICE),
            layer_ids[i:i + batch_size].to(DEVICE),
        ))
    return batches


def forward_unsteered(ids, mask, model, yes_id, no_id):
    """Identical to run_sp2_optimization.py::forward_unsteered"""
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out = model(input_ids=ids, attention_mask=mask)
    sl = mask.sum(dim=1) - 1
    bi = torch.arange(ids.size(0), device=ids.device)
    return (out.logits[bi, sl, yes_id] - out.logits[bi, sl, no_id]).float()


def forward_steered(ids, mask, model, alpha_dict, V_dict, unique_layers,
                    layer_emotion_map, emotion_to_idx, n_layers,
                    yes_id, no_id, emo_ids):
    """Identical to run_sp2_optimization.py::forward_steered"""
    with MultiLayerSteeringContext(model, alpha_dict, V_dict, unique_layers,
                                    layer_emotion_map, emotion_to_idx, n_layers,
                                    emo_ids=emo_ids):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(input_ids=ids, attention_mask=mask)
    sl = mask.sum(dim=1) - 1
    bi = torch.arange(ids.size(0), device=ids.device)
    return (out.logits[bi, sl, yes_id] - out.logits[bi, sl, no_id]).float()


def train_sp2(model, V_CAND, train_batches, eval_batches, unique_layers,
              layer_emotion_map, emotion_to_idx, n_layers, yes_id, no_id, config):
    """
    Identical to run_sp2_optimization.py::train_sp2.
    Builds 2D alpha (n_emo_at_layer, n_cand) per layer,
    uses ReduceLROnPlateau, pos_weight, etc.
    """

    def _hook_target_device(model, layer_j, n_layers):
        nxt = layer_j + 1
        target = (model.model.layers[nxt] if nxt < n_layers
                  else model.model.norm)
        try:
            return next(target.parameters()).device
        except StopIteration:
            return DEVICE

    # Build alpha: 2D (n_emo_at_layer, n_cand) — emotion-conditioned
    alpha_dict = {}
    V_dict = {}
    for ul_idx, layer in enumerate(unique_layers):
        target_dev = _hook_target_device(model, layer, n_layers)
        n_emo  = len(layer_emotion_map[layer])
        n_cand = V_CAND[layer].shape[0]
        alpha_dict[ul_idx] = nn.Parameter(torch.full((n_emo, n_cand), 0.01, device=target_dev))
        V_dict[ul_idx] = V_CAND[layer].to(target_dev)
        print(f"  Layer {layer:>2}: alpha ({n_emo}, {n_cand}) on {target_dev} "
              f"for {layer_emotion_map[layer]}")

    all_params = list(alpha_dict.values())
    optimizer = Adam([{"params": all_params, "lr": config["lr"]}])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5
    )

    n_pos = sum(int((l > 0.5).sum()) for _, _, l, _, _ in train_batches)
    n_neg = sum(int((l <= 0.5).sum()) for _, _, l, _, _ in train_batches)
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    lam    = config["lambda_l1"]
    epochs = config["n_epochs"]
    pat    = config.get("patience", 10)
    tau    = config.get("tau", 0.01)

    history = {"train_loss": [], "eval_loss": [], "alpha_nnz": [], "alpha_l1": []}
    best_loss  = float("inf")
    best_alpha = {k: v.detach().cpu().clone() for k, v in alpha_dict.items()}
    best_ep    = 0
    no_imp     = 0

    total_params = sum(a.numel() for a in all_params)
    print(f"\n  Training: {epochs} epochs, lr={config['lr']}, lam={lam}")
    print(f"  Total alpha params: {total_params}")
    print(f"  pos_weight: {pos_weight.item():.2f}, patience: {pat}")

    for ep in range(epochs):
        ep_loss = 0.0
        nb = 0
        for ids, mask, labels, emo_ids, layer_ids in train_batches:
            optimizer.zero_grad()
            scores = forward_steered(ids, mask, model, alpha_dict, V_dict,
                                     unique_layers, layer_emotion_map,
                                     emotion_to_idx, n_layers, yes_id, no_id,
                                     emo_ids)
            l1 = sum(F.softplus(a).sum() for a in all_params)
            loss = loss_fn(scores, labels) + lam * l1
            loss.backward()
            optimizer.step()
            ep_loss += loss.item()
            nb += 1
        tl = ep_loss / max(nb, 1)

        el = 0.0
        ne = 0
        with torch.no_grad():
            for ids, mask, labels, emo_ids, layer_ids in eval_batches:
                scores = forward_steered(ids, mask, model, alpha_dict, V_dict,
                                         unique_layers, layer_emotion_map,
                                         emotion_to_idx, n_layers, yes_id, no_id,
                                         emo_ids)
                el += loss_fn(scores, labels).item()
                ne += 1
        el = el / max(ne, 1)

        with torch.no_grad():
            all_sp = torch.cat([F.softplus(a).flatten() for a in all_params])
            nnz = int((all_sp > tau).sum())
            l1v = float(all_sp.sum())

        history["train_loss"].append(tl)
        history["eval_loss"].append(el)
        history["alpha_nnz"].append(nnz)
        history["alpha_l1"].append(l1v)

        if el < best_loss:
            best_loss  = el
            best_alpha = {k: v.detach().cpu().clone() for k, v in alpha_dict.items()}
            best_ep    = ep + 1
            no_imp     = 0
            mk = " * best"
        else:
            no_imp += 1
            mk = f" ({no_imp}/{pat})"

        scheduler.step(el)
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"  Epoch {ep + 1:>3}/{epochs}  train={tl:.4f}  eval={el:.4f}  "
              f"nnz={nnz:>5}  L1={l1v:.4f}  lr={current_lr:.6f}{mk}")

        if no_imp >= pat:
            print(f"\n  Early stopping at epoch {ep + 1}")
            break

    print(f"\n  Restoring best from epoch {best_ep} (eval_loss={best_loss:.4f})")
    return best_alpha, V_dict, history


# ═══════════════════════════════════════════════════════════════
# Visualization
# ═══════════════════════════════════════════════════════════════

def plot_validation(valid_layers, probe_vals, steer_vals, delta_vals,
                    baseline_f1, r_f1, p_f1, save_path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    labels_x = [f"L{l}" for l in valid_layers]
    x = np.arange(len(valid_layers))

    # Plot 1: Grouped bar chart
    w = 0.35
    axes[0].bar(x - w/2, probe_vals, w, label="Probing F1", color="#7F77DD")
    axes[0].bar(x + w/2, steer_vals, w, label="Steering F1", color="#2ECC71")
    axes[0].axhline(baseline_f1, color="black", linestyle="--", alpha=0.5, label="Unsteered")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels_x)
    axes[0].set_ylabel("Macro F1"); axes[0].set_title("Probing F1 vs Steering F1")
    axes[0].legend(fontsize=8)

    # Plot 2: Delta per layer
    colors = ["#2ECC71" if d > 0 else "#E74C3C" for d in delta_vals]
    axes[1].bar(x, delta_vals, color=colors)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels_x)
    axes[1].set_ylabel("Delta F1 vs Unsteered"); axes[1].set_title("Steering Improvement per Layer")

    # Plot 3: Scatter with regression
    axes[2].scatter(probe_vals, steer_vals, s=80, color="#7F77DD", zorder=5)
    for j, layer in enumerate(valid_layers):
        axes[2].annotate(f"L{layer}", (probe_vals[j], steer_vals[j]),
                         textcoords="offset points", xytext=(5, 5), fontsize=9)
    if len(valid_layers) >= 3:
        z = np.polyfit(probe_vals, steer_vals, 1)
        p = np.poly1d(z)
        x_line = np.linspace(probe_vals.min() - 0.01, probe_vals.max() + 0.01, 50)
        axes[2].plot(x_line, p(x_line), "--", color="#E74C3C", alpha=0.7)
        if r_f1 is not None:
            axes[2].set_title(f"Correlation: rho={r_f1:.3f}, p={p_f1:.3f}")
        else:
            axes[2].set_title("Probing vs Steering (few points)")
    axes[2].axhline(baseline_f1, color="gray", linestyle=":", alpha=0.5)
    axes[2].set_xlabel("Probing F1"); axes[2].set_ylabel("Steering F1")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved plot: {save_path}")

# %% [markdown]
# ## 3. Load model (shared across all languages)

# %%
model, tokenizer = load_model_and_tokenizer(MODEL_ID)
n_layers = model.config.num_hidden_layers
yes_id, no_id = get_token_ids(tokenizer)

# %% [markdown]
# ## 4. Run validation for each language
# The model stays loaded. For each language we:
# 1. Run SP1 semantic (language-specific task prompt → different candidates)
# 2. Load language-specific train/eval data
# 3. Compute unsteered baseline
# 4. Train & evaluate SP2 at each validation layer
# 5. Save results & plots

# %%
for lang_idx, LANGUAGE in enumerate(LANGUAGES):
    print(f"\n{'#'*70}")
    print(f"#  LANGUAGE {lang_idx+1}/{len(LANGUAGES)}: {LANGUAGE}")
    print(f"{'#'*70}")

    data_config     = ds_reg["languages"][LANGUAGE]
    emotion_classes = data_config["emotion_classes"]
    emotion_to_idx  = {e: i for i, e in enumerate(emotion_classes)}

    # Output directory (per language)
    base_dir  = resolve_output_dir(exp_config["output_dir"], MODEL_ID, WIDTH, LANGUAGE)
    out_dir   = ensure_dir(base_dir / "layer_validation")
    plots_dir = ensure_dir(out_dir / "plots")
    print(f"  Output: {out_dir}")

    # ── Load probing results & find best layer for this language ──
    probing_dir = resolve_output_dir(exp_config["output_dir"], MODEL_ID, "probing", LANGUAGE)
    probe_csv   = probing_dir / "probe_results.csv"
    probing_f1  = {}
    best_probe_layer = None

    if probe_csv.exists():
        probe_df = pd.read_csv(probe_csv)
        # Find this language's best probing layer
        best_probe_layer = int(probe_df.loc[probe_df["macro_f1"].idxmax(), "actual_layer"])
        print(f"  Best probing layer for {LANGUAGE}: L{best_probe_layer}")
    else:
        print(f"  WARNING: {probe_csv} not found — proceeding without probing comparison")

    # Build per-language validation layers: base + this language's best probing layer
    VALIDATION_LAYERS = sorted(set(BASE_VALIDATION_LAYERS) | ({best_probe_layer} if best_probe_layer is not None else set()))
    if best_probe_layer is not None and best_probe_layer not in BASE_VALIDATION_LAYERS:
        print(f"  Added best probing layer L{best_probe_layer} → "
              f"validation layers ({len(VALIDATION_LAYERS)}): {VALIDATION_LAYERS}")
    else:
        print(f"  Validation layers ({len(VALIDATION_LAYERS)}): {VALIDATION_LAYERS}")

    # Now populate probing_f1 for all validation layers
    if probe_csv.exists():
        for layer in VALIDATION_LAYERS:
            row = probe_df[probe_df["actual_layer"] == layer]
            probing_f1[layer] = float(row.iloc[0]["macro_f1"]) if len(row) > 0 else 0.0
        print(f"  Probing F1 loaded from {probe_csv}")
    else:
        for l in VALIDATION_LAYERS:
            probing_f1[l] = 0.0

    # ── SP1: Load or compute feature candidates per layer ──
    # Best probe layer: f_cand.json already exists from prior SP1 run → load it
    # Other validation layers: run SP1 inline from explanations.jsonl
    print(f"\n== SP1: Feature Candidates ({LANGUAGE}) ==\n")

    sae_expl_dir = resolve_sae_explns_dir(exp_config["output_dir"], MODEL_ID, WIDTH)
    SP1_RESULTS = {}

    # Try loading f_cand.json for the best probe layer first
    if best_probe_layer is not None:
        f_cand_path = base_dir / f"layer_{best_probe_layer}" / "f_cand.json"
        if f_cand_path.exists():
            from src.sae import load_candidates
            cands = load_candidates(f_cand_path)
            cand_indices = [int(c["index"]) for c in cands]
            SP1_RESULTS[best_probe_layer] = {"cand_indices": cand_indices,
                                              "n_cand": len(cand_indices)}
            print(f"  L{best_probe_layer} (best probe): loaded {len(cand_indices)} "
                  f"candidates from {f_cand_path}")
        else:
            print(f"  L{best_probe_layer} (best probe): f_cand.json not found, "
                  f"will run SP1 inline")

    # Run SP1 inline for remaining layers that don't have candidates yet
    remaining = [l for l in VALIDATION_LAYERS if l not in SP1_RESULTS]
    if remaining:
        task_prompt = build_task_prompt(LANGUAGE, emotion_classes)
        encoder     = SentenceTransformer(sp1_cfg.get("encoder_model", "all-MiniLM-L6-v2"))
        e_task      = encoder.encode([task_prompt], normalize_embeddings=True)
        epsilon     = sp1_cfg.get("epsilon", 0.30)

        for layer in remaining:
            print(f"  -- Layer {layer} (inline SP1) --")
            expl_path = sae_expl_dir / f"layer_{layer}_explanations.jsonl"
            if not expl_path.exists():
                print(f"    SKIPPED: no explanations at {expl_path}")
                continue
            repo = load_sae_repo(expl_path)
            f_cand_df = candidate_retrieval(repo, e_task, encoder, epsilon)
            cand_indices = [int(r["index"]) for r in f_cand_df.to_dict(orient="records")]
            SP1_RESULTS[layer] = {"cand_indices": cand_indices, "n_cand": len(cand_indices)}

        del encoder, e_task
        gc.collect()

    print(f"\n  SP1 done for {len(SP1_RESULTS)}/{len(VALIDATION_LAYERS)} layers")

    # ── Load language-specific data ──
    print(f"\n== Loading Data ({LANGUAGE}) ==\n")

    train_df, _ = load_binary_pairs(data_config, sp2_cfg.get("max_train_samples", 500),
                                     split_name="train")
    eval_df, _  = load_binary_pairs(data_config, sp2_cfg.get("max_eval_samples", 100))
    print(f"  Train: {len(train_df)} pairs, Eval: {len(eval_df)} pairs")

    # ── Compute unsteered baseline ──
    print(f"\n== Unsteered Baseline ({LANGUAGE}) ==")

    _layer0 = VALIDATION_LAYERS[0]
    _emo_to_layer_0 = {e: _layer0 for e in emotion_classes}

    eval_batches_bl = prepare_batches(
        eval_df, tokenizer, emotion_to_idx, [_layer0], _emo_to_layer_0,
        sp2_cfg.get("batch_size", 4), sp2_cfg.get("max_seq_len", 128))

    all_su, all_lb = [], []
    with torch.no_grad():
        for ids, mask, labels, emo_ids, layer_ids in eval_batches_bl:
            all_su.append(forward_unsteered(ids, mask, model, yes_id, no_id).cpu())
            all_lb.append(labels.cpu())
    all_su = torch.cat(all_su).numpy()
    all_lb = torch.cat(all_lb).numpy()

    best_t_u, best_f1_u, sweep_u = threshold_sweep(all_su, all_lb)
    print(f"  Unsteered: F1={best_f1_u:.4f} at t={best_t_u:+.1f}")
    del eval_batches_bl

    # ── SP2: Train & evaluate per layer ──
    print(f"\n{'='*60}")
    print(f"  RUNNING SP2 FOR EACH VALIDATION LAYER ({LANGUAGE})")
    print(f"{'='*60}")

    LAYER_RESULTS = {}

    for layer in VALIDATION_LAYERS:
        if layer not in SP1_RESULTS:
            print(f"\n  L{layer}: SKIPPED (no SP1 candidates)")
            LAYER_RESULTS[layer] = {"steer_f1": 0, "delta": 0, "n_cand": 0}
            continue

        cand_indices = SP1_RESULTS[layer]["cand_indices"]
        n_cand = len(cand_indices)

        print(f"\n  L{layer}: {n_cand} candidates — running full SP2")

        # Setup identical to run_sp2 single-layer mode
        unique_layers = [layer]
        emo_to_layer  = {e: layer for e in emotion_classes}
        lem           = {layer: emotion_classes}

        # Prepare batches (same as SP2)
        train_batches = prepare_batches(
            train_df, tokenizer, emotion_to_idx, unique_layers, emo_to_layer,
            sp2_cfg.get("batch_size", 4), sp2_cfg.get("max_seq_len", 128))
        eval_batches = prepare_batches(
            eval_df, tokenizer, emotion_to_idx, unique_layers, emo_to_layer,
            sp2_cfg.get("batch_size", 4), sp2_cfg.get("max_seq_len", 128))

        print(f"  Train: {len(train_batches)} batches, Eval: {len(eval_batches)} batches")

        # Load SAE decoder
        V_cand = load_pretrained_sae_decoder(
            MODEL_ID, WIDTH, layer, language=LANGUAGE, indices=cand_indices)
        V_CAND = {layer: V_cand}

        # Train (identical call to SP2)
        alpha_star, V_dict, train_history = train_sp2(
            model, V_CAND, train_batches, eval_batches,
            unique_layers, lem, emotion_to_idx, n_layers, yes_id, no_id, sp2_cfg)

        # Evaluate (identical to SP2)
        print("\n  Collecting scores ...")
        all_ss = []
        with torch.no_grad():
            alpha_dev = {k: v.to(DEVICE) for k, v in alpha_star.items()}
            for ids, mask, labels, emo_ids, layer_ids in eval_batches:
                all_ss.append(forward_steered(ids, mask, model, alpha_dev, V_dict,
                                              unique_layers, lem, emotion_to_idx,
                                              n_layers, yes_id, no_id, emo_ids).cpu())
        all_ss = torch.cat(all_ss).numpy()

        bts, f1s, sweep_s = threshold_sweep(all_ss, all_lb)
        delta = f1s - best_f1_u

        LAYER_RESULTS[layer] = {
            "steer_f1":  float(f1s),
            "delta":     float(delta),
            "threshold": float(bts),
            "n_cand":    n_cand,
        }

        print(f"\n  Steered:   t={bts:+.1f}  F1={f1s:.4f}")
        print(f"  Unsteered: t={best_t_u:+.1f}  F1={best_f1_u:.4f}")
        print(f"  Delta:     {delta:+.4f}")

        # Save per-layer alpha weights (for later eval-only distribution collection)
        layer_save_dir = ensure_dir(out_dir / f"layer_{layer}")
        save_json({
            "layer": layer,
            "alpha_per_layer": {str(layer): alpha_star[0].tolist()},
            "indices": cand_indices,
            "unique_layers": [layer],
            "layer_emotion_map": {str(layer): emotion_classes},
            "emotion_classes": emotion_classes,
            "model_id": MODEL_ID,
            "width": WIDTH,
            "language": LANGUAGE,
            "steered_f1": float(f1s),
            "threshold": float(bts),
        }, layer_save_dir / "alpha_star.json")

        # Save per-layer training curves
        plot_training_curves(train_history, plots_dir / f"training_curves_L{layer}.png",
                             title_prefix=f"{model_slug(MODEL_ID)}/{WIDTH}/L{layer} ")

        # Cleanup this layer's tensors
        del V_cand, V_CAND, alpha_star, alpha_dev, V_dict
        del train_batches, eval_batches, all_ss
        torch.cuda.empty_cache(); gc.collect()

    # ── Results table ──
    print(f"\n{'='*60}")
    print(f"  RESULTS ({LANGUAGE})")
    print(f"{'='*60}")

    rows = []
    for layer in VALIDATION_LAYERS:
        lr = LAYER_RESULTS.get(layer, {})
        region = "early" if layer < N // 3 else "middle" if layer < 2 * N // 3 else "late"
        is_best = "★" if layer == best_probe_layer else ""
        rows.append({
            "Layer":      f"L{layer}",
            "Region":     region,
            "Best":       is_best,
            "Probing F1": probing_f1.get(layer, 0),
            "Steer F1":   lr.get("steer_f1", 0),
            "Delta":      lr.get("delta", 0),
            "Threshold":  lr.get("threshold", 0),
            "|F_cand|":   lr.get("n_cand", 0),
        })

    results_df = pd.DataFrame(rows)
    print(results_df.to_string(index=False))

    print(f"\n  Baseline (unsteered): {best_f1_u:.4f}")
    best_row = results_df.loc[results_df["Steer F1"].idxmax()]
    print(f"  Best steering layer: {best_row['Layer']} "
          f"(F1={best_row['Steer F1']:.4f}, delta={best_row['Delta']:+.4f})")
    best_probe = results_df.loc[results_df["Probing F1"].idxmax()]
    print(f"  Best probing layer:  {best_probe['Layer']} "
          f"(probe F1={best_probe['Probing F1']:.4f})")

    # ── Correlation analysis ──
    valid_layers = [l for l in VALIDATION_LAYERS if l in SP1_RESULTS]
    probe_vals   = np.array([probing_f1[l] for l in valid_layers])
    steer_vals   = np.array([LAYER_RESULTS[l]["steer_f1"] for l in valid_layers])
    delta_vals   = np.array([LAYER_RESULTS[l]["delta"] for l in valid_layers])

    r_f1, p_f1, r_delta, p_delta, pearson_r, pearson_p = (None,)*6

    print(f"\n== Correlation ({LANGUAGE}) ==\n")

    if len(valid_layers) >= 4:
        r_f1, p_f1         = spearmanr(probe_vals, steer_vals)
        r_delta, p_delta   = spearmanr(probe_vals, delta_vals)
        pearson_r, pearson_p = pearsonr(probe_vals, steer_vals)

        print(f"  Spearman (probing vs steer F1):  rho={r_f1:.4f}  p={p_f1:.4f}")
        print(f"  Spearman (probing vs delta):     rho={r_delta:.4f}  p={p_delta:.4f}")
        print(f"  Pearson  (probing vs steer F1):  r={pearson_r:.4f}  p={pearson_p:.4f}")

        if p_f1 < 0.05:
            print(f"\n  SIGNIFICANT (p<0.05): Probing F1 predicts steering effectiveness.")
        elif p_f1 < 0.10:
            print(f"\n  MARGINALLY SIGNIFICANT (p<0.10): Suggestive correlation.")
        else:
            print(f"\n  NOT SIGNIFICANT (p={p_f1:.3f}): No strong correlation detected.")
    else:
        print(f"  Only {len(valid_layers)} valid layers — too few for correlation test.")

    # ── Plot ──
    if len(valid_layers) >= 3:
        plot_validation(valid_layers, probe_vals, steer_vals, delta_vals,
                        best_f1_u, r_f1, p_f1,
                        plots_dir / "layer_validation.png")

    # ── Save ──
    results_df.to_csv(out_dir / "layer_validation_results.csv", index=False)
    save_json({
        "model_id":           MODEL_ID,
        "width":              WIDTH,
        "language":           LANGUAGE,
        "baseline_f1":        float(best_f1_u),
        "baseline_threshold": float(best_t_u),
        "best_probe_layer":   best_probe_layer,
        "base_validation_layers": BASE_VALIDATION_LAYERS,
        "validation_layers":  VALIDATION_LAYERS,
        "per_layer": {str(l): LAYER_RESULTS.get(l, {}) for l in VALIDATION_LAYERS},
        "probing_f1": {str(l): float(probing_f1.get(l, 0)) for l in VALIDATION_LAYERS},
        "correlation": {
            "spearman_f1":    {"rho": r_f1,     "p": p_f1}     if r_f1     is not None else None,
            "spearman_delta": {"rho": r_delta,   "p": p_delta}  if r_delta  is not None else None,
            "pearson_f1":     {"r":   pearson_r, "p": pearson_p} if pearson_r is not None else None,
        },
        "sp2_config": {k: v for k, v in sp2_cfg.items()
                       if k in ["lr", "lambda_l1", "n_epochs", "patience", "tau",
                                "batch_size", "max_seq_len", "max_train_samples",
                                "max_eval_samples"]},
    }, out_dir / "layer_validation.json")

    print(f"\n  Results saved to {out_dir}")

    # Cleanup language-specific data (model stays loaded)
    del train_df, eval_df, all_su, all_lb
    gc.collect()

    print(f"\n  {LANGUAGE} complete.")

# %% [markdown]
# ## 5. Final cleanup

# %%
free_model(model, tokenizer)
del model, tokenizer
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
clear_hf_cache()

print("\nAll languages done.")