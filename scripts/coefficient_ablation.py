#!/usr/bin/env python3
# %% [markdown]
# # Coefficient Optimization Ablation Study
#
# Compares the SP2 gradient-optimized coefficients against simpler baselines:
#
# 1. **Optimized** (baseline) — the original per-feature α* from SP2
# 2. **Mean (per-emotion)** — uniform coefficient per emotion:
#    `c_e = mean(softplus(α*[e,:]))`, same weight for every candidate
# 3. **Mean (global)** — single scalar across all emotions and candidates:
#    `c = mean(softplus(α*))`, same weight everywhere
# 4. **Top-K** — keep only the K features with the largest softplus(α*)
#    per emotion (with their original optimized values), zero out the rest
#
# All methods use the same V_dec, layer, and threshold from the optimized
# run — only the coefficient vector changes.
#
# Reports both fixed-threshold F1 (primary) and swept-threshold F1.

# %% [markdown]
# ## 0. Configuration

# %%
# ──────────────────────────────────────────────────
# USER CONFIG — change these
# ──────────────────────────────────────────────────
LANGUAGES       = ["indonesia", "javanese", "sundanese", "yoruba", "swahili", "isizulu"]
MODEL_ID        = "google/gemma-2-2b"
WIDTH           = "16k"
CAND_METHOD     = "semantic-based"     # "semantic-based" or "classifier-based"

# Top-K values to test (will be capped at n_candidates)
TOP_K_VALUES    = [1, 3, 5, 10, 20]

# %% [markdown]
# ## 1. Imports & setup

# %%
import gc
import json
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

import sys; sys.path.insert(0, str(Path(".").resolve()))
from src.config import (load_experiment_config, load_dataset_registry,
                         get_model_config, model_slug, resolve_output_dir,
                         resolve_layers, hf_login)
from src.data import load_binary_pairs
from src.model import load_model_and_tokenizer, free_model, get_token_ids, DEVICE, clear_hf_cache
from src.sae import load_pretrained_sae_decoder
from src.steering import MultiLayerSteeringContext
from src.evaluation import threshold_sweep
from src.prompt import build_binary_prompt
from src.utils import save_json, ensure_dir

# %%
hf_login()

exp_config = load_experiment_config()
ds_reg     = load_dataset_registry()
sp2_cfg    = ds_reg.get("sp2", {})

model_cfg = get_model_config(MODEL_ID)
N = model_cfg["n_layers"]

print(f"Model: {MODEL_ID}, N_layers: {N}")
print(f"Languages: {LANGUAGES}")
print(f"Top-K values: {TOP_K_VALUES}")

# %% [markdown]
# ## 2. Helper functions

# %%

def prepare_batches(df, tokenizer, emotion_to_idx, unique_layers, emo_to_layer,
                    batch_size, max_seq_len):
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
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out = model(input_ids=ids, attention_mask=mask)
    sl = mask.sum(dim=1) - 1
    bi = torch.arange(ids.size(0), device=ids.device)
    return (out.logits[bi, sl, yes_id] - out.logits[bi, sl, no_id]).float()


def forward_steered(ids, mask, model, alpha_dict, V_dict,
                    layer, layer_emotion_map, emotion_to_idx,
                    n_layers, yes_id, no_id, emo_ids):
    with MultiLayerSteeringContext(model, alpha_dict, V_dict, [layer],
                                    layer_emotion_map, emotion_to_idx, n_layers,
                                    emo_ids=emo_ids):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(input_ids=ids, attention_mask=mask)
    sl = mask.sum(dim=1) - 1
    bi = torch.arange(ids.size(0), device=ids.device)
    return (out.logits[bi, sl, yes_id] - out.logits[bi, sl, no_id]).float()


def compute_f1_at_fixed_threshold(scores, labels, threshold):
    preds = (scores >= threshold).astype(int)
    from sklearn.metrics import f1_score
    return float(f1_score(labels, preds, average="macro", zero_division=0))


def _hook_target_device(model, layer_j, n_layers):
    nxt = layer_j + 1
    target = (model.model.layers[nxt] if nxt < n_layers
              else model.model.norm)
    try:
        return next(target.parameters()).device
    except StopIteration:
        return DEVICE


# ──────────────────────────────────────────────────
# Alpha modification methods
# ──────────────────────────────────────────────────

def make_alpha_mean_per_emotion(alpha_raw):
    """
    Per-emotion uniform coefficient.
    For each emotion e: c_e = mean(softplus(α*[e,:]))
    Returns new alpha_raw where softplus gives c_e for every candidate.
    """
    sp = F.softplus(alpha_raw)                      # (n_emo, n_cand)
    c_per_emo = sp.mean(dim=1, keepdim=True)        # (n_emo, 1)
    # inverse softplus: log(exp(c) - 1)
    c_per_emo = c_per_emo.clamp(min=1e-6)
    alpha_new = torch.log(torch.exp(c_per_emo) - 1.0 + 1e-8)
    alpha_new = alpha_new.expand_as(alpha_raw).clone()
    return alpha_new


def make_alpha_mean_global(alpha_raw):
    """
    Single global uniform coefficient.
    c = mean(softplus(α*)) across all emotions and candidates.
    """
    sp = F.softplus(alpha_raw)
    c = sp.mean()
    c = c.clamp(min=1e-6)
    alpha_new_val = torch.log(torch.exp(c) - 1.0 + 1e-8)
    alpha_new = torch.full_like(alpha_raw, alpha_new_val.item())
    return alpha_new


def make_alpha_top_k(alpha_raw, k):
    """
    Keep top-K features per emotion by softplus magnitude.
    Original values kept for top K, rest set to -100 (softplus → ~0).
    """
    n_emo, n_cand = alpha_raw.shape
    k = min(k, n_cand)

    sp = F.softplus(alpha_raw)                      # (n_emo, n_cand)
    # Per-emotion: find top-k indices
    _, top_indices = sp.topk(k, dim=1)              # (n_emo, k)

    # Build masked alpha: -100 everywhere, then fill top-k with originals
    alpha_new = torch.full_like(alpha_raw, -100.0)
    for e in range(n_emo):
        alpha_new[e, top_indices[e]] = alpha_raw[e, top_indices[e]]

    return alpha_new


# ──────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────

def evaluate_method(model, alpha_modified, V_dec, layer, emotion_classes,
                    emotion_to_idx, eval_batches, all_labels, n_layers,
                    yes_id, no_id, fixed_threshold, target_dev):
    """Evaluate a coefficient method. Returns dict with fixed/swept F1."""
    alpha_dict = {0: alpha_modified.to(target_dev)}
    V_dict     = {0: V_dec.to(target_dev)}
    lem        = {layer: emotion_classes}

    all_ss = []
    with torch.no_grad():
        for ids, mask, labels, emo_ids, layer_ids in eval_batches:
            all_ss.append(forward_steered(
                ids, mask, model, alpha_dict, V_dict,
                layer, lem, emotion_to_idx, n_layers,
                yes_id, no_id, emo_ids).cpu())
    all_ss = torch.cat(all_ss).numpy()

    # Swept threshold
    swept_t, swept_f1, _ = threshold_sweep(all_ss, all_labels)

    # Fixed threshold
    fixed_f1 = compute_f1_at_fixed_threshold(all_ss, all_labels, fixed_threshold)

    del alpha_dict, V_dict
    torch.cuda.empty_cache()

    return {
        "fixed_f1":      float(fixed_f1),
        "swept_f1":      float(swept_f1),
        "swept_threshold": float(swept_t),
        "recal_gap":     float(swept_f1 - fixed_f1),
    }


# ──────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────

def plot_ablation_results(results, baseline_f1, language, best_layer, save_path):
    """
    Three-panel plot:
    1. Bar chart: fixed-threshold F1 for each method
    2. Bar chart: swept-threshold F1 for each method
    3. Top-K curve: F1 vs K
    """
    methods = list(results.keys())
    topk_methods = [m for m in methods if m.startswith("top_")]
    non_topk     = [m for m in methods if not m.startswith("top_")]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # ── Panel 1: Fixed-threshold F1 (all methods) ──
    ax = axes[0]
    fixed_vals = [results[m]["fixed_f1"] for m in methods]
    colors = []
    for m in methods:
        if m == "optimized":
            colors.append("#E67E22")
        elif m.startswith("mean"):
            colors.append("#3498DB")
        else:
            colors.append("#7F77DD")

    x = np.arange(len(methods))
    bars = ax.bar(x, fixed_vals, color=colors, alpha=0.8)
    ax.axhline(baseline_f1, color="red", linestyle="--", alpha=0.5,
               label=f"Unsteered={baseline_f1:.4f}")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", "\n") for m in methods], fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("Macro F1")
    ax.set_title(f"Fixed-Threshold F1 ({language}, L{best_layer})")
    ax.legend(fontsize=8)
    # Value labels
    for bar, val in zip(bars, fixed_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{val:.3f}", ha="center", va="bottom", fontsize=7)

    # ── Panel 2: Swept-threshold F1 (all methods) ──
    ax = axes[1]
    swept_vals = [results[m]["swept_f1"] for m in methods]
    bars = ax.bar(x, swept_vals, color=colors, alpha=0.8)
    ax.axhline(baseline_f1, color="red", linestyle="--", alpha=0.5,
               label=f"Unsteered={baseline_f1:.4f}")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", "\n") for m in methods], fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("Macro F1")
    ax.set_title(f"Swept-Threshold F1 ({language}, L{best_layer})")
    ax.legend(fontsize=8)
    for bar, val in zip(bars, swept_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{val:.3f}", ha="center", va="bottom", fontsize=7)

    # ── Panel 3: Top-K curve ──
    ax = axes[2]
    if topk_methods:
        ks = [int(m.split("_")[1]) for m in topk_methods]
        topk_fixed  = [results[m]["fixed_f1"] for m in topk_methods]
        topk_swept  = [results[m]["swept_f1"] for m in topk_methods]

        ax.plot(ks, topk_fixed, "o-", color="#7F77DD", label="Fixed threshold", linewidth=2)
        ax.plot(ks, topk_swept, "s--", color="#AEB6BF", label="Swept threshold", linewidth=1.5)

        # Reference lines
        opt_fixed = results["optimized"]["fixed_f1"]
        opt_swept = results["optimized"]["swept_f1"]
        ax.axhline(opt_fixed, color="#E67E22", linestyle=":", alpha=0.7,
                    label=f"Optimized (fixed)={opt_fixed:.4f}")
        ax.axhline(baseline_f1, color="red", linestyle="--", alpha=0.5,
                    label=f"Unsteered={baseline_f1:.4f}")

        ax.set_xlabel("K (number of features kept)")
        ax.set_ylabel("Macro F1")
        ax.set_title(f"Top-K Feature Selection ({language})")
        ax.legend(fontsize=8)

        # Annotate each K
        for k, fv in zip(ks, topk_fixed):
            ax.annotate(f"K={k}", (k, fv), textcoords="offset points",
                        xytext=(5, 5), fontsize=8)
    else:
        ax.text(0.5, 0.5, "No Top-K results", ha="center", va="center",
                transform=ax.transAxes)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_coefficient_distribution(alpha_raw, emotion_classes, language,
                                  best_layer, save_path):
    """
    Visualize the learned coefficient distribution to contextualize
    the ablation — shows how concentrated/spread the weights are.
    """
    sp = F.softplus(alpha_raw).cpu().numpy()   # (n_emo, n_cand)
    n_emo, n_cand = sp.shape

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel 1: Sorted coefficients per emotion (overlaid)
    ax = axes[0]
    cmap = plt.cm.tab10
    for e in range(n_emo):
        sorted_vals = np.sort(sp[e])[::-1]
        ax.plot(range(n_cand), sorted_vals, alpha=0.6, linewidth=1.2,
                color=cmap(e % 10), label=emotion_classes[e] if n_emo <= 10 else None)
    ax.set_xlabel("Feature rank")
    ax.set_ylabel("softplus(α*)")
    ax.set_title(f"Sorted Coefficient Magnitudes ({language}, L{best_layer})")
    if n_emo <= 10:
        ax.legend(fontsize=7, ncol=2)

    # Panel 2: Concentration — what % of total weight is in top K?
    ax = axes[1]
    k_range = range(1, min(n_cand + 1, 51))
    concentration = []
    for k in k_range:
        fracs = []
        for e in range(n_emo):
            top_k_sum = np.sort(sp[e])[::-1][:k].sum()
            total_sum = sp[e].sum()
            fracs.append(top_k_sum / total_sum if total_sum > 0 else 0)
        concentration.append(np.mean(fracs))

    ax.plot(list(k_range), concentration, "o-", color="#7F77DD", markersize=3)
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5, label="50%")
    ax.axhline(0.9, color="gray", linestyle="--", alpha=0.5, label="90%")
    ax.set_xlabel("K (top features)")
    ax.set_ylabel("Fraction of total weight")
    ax.set_title(f"Weight Concentration ({language})\n"
                 f"avg across {n_emo} emotions")
    ax.legend(fontsize=9)

    # Find K for 50% and 90%
    conc_arr = np.array(concentration)
    k50 = next((k for k, c in zip(k_range, conc_arr) if c >= 0.5), n_cand)
    k90 = next((k for k, c in zip(k_range, conc_arr) if c >= 0.9), n_cand)
    ax.axvline(k50, color="#E67E22", linestyle=":", alpha=0.7)
    ax.axvline(k90, color="#E74C3C", linestyle=":", alpha=0.7)
    ax.annotate(f"K={k50}\n(50%)", (k50, 0.5), textcoords="offset points",
                xytext=(8, -15), fontsize=8, color="#E67E22")
    ax.annotate(f"K={k90}\n(90%)", (k90, 0.9), textcoords="offset points",
                xytext=(8, -15), fontsize=8, color="#E74C3C")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# %% [markdown]
# ## 3. Load model

# %%
model, tokenizer = load_model_and_tokenizer(MODEL_ID)
n_layers = model.config.num_hidden_layers
yes_id, no_id = get_token_ids(tokenizer)

# %% [markdown]
# ## 4. Run ablation per language

# %%
for lang_idx, LANGUAGE in enumerate(LANGUAGES):
    print(f"\n{'#'*70}")
    print(f"#  LANGUAGE {lang_idx+1}/{len(LANGUAGES)}: {LANGUAGE}")
    print(f"{'#'*70}")

    data_config     = ds_reg["languages"][LANGUAGE]
    emotion_classes = data_config["emotion_classes"]
    emotion_to_idx  = {e: i for i, e in enumerate(emotion_classes)}

    base_dir = resolve_output_dir(exp_config["output_dir"], MODEL_ID, WIDTH, LANGUAGE)

    # ── Load SP2 optimized weights from the best layer ──
    unique_layers_best, lem_best, emo_to_layer_best = resolve_layers(
        MODEL_ID, "single", language=LANGUAGE)
    best_layer = unique_layers_best[0]
    mode_tag = f"layer{best_layer}"

    sp2_dir = base_dir / CAND_METHOD / f"sp2_{mode_tag}"
    alpha_path = sp2_dir / "alpha_star.json"

    if not alpha_path.exists():
        alpha_path = base_dir / "layer_validation" / f"layer_{best_layer}" / "alpha_star.json"

    if not alpha_path.exists():
        print(f"  SKIPPED: no alpha weights found for L{best_layer}")
        continue

    print(f"  Loading alpha from: {alpha_path}")
    with open(alpha_path) as f:
        alpha_data = json.load(f)

    alpha_raw = torch.tensor(
        alpha_data["alpha_per_layer"][str(best_layer)],
        dtype=torch.float32, device=DEVICE)

    indices = (alpha_data.get("indices")
               or alpha_data.get("indices_per_layer", {}).get(str(best_layer)))
    if indices is None:
        print(f"  SKIPPED: no candidate indices")
        continue

    V_dec = load_pretrained_sae_decoder(
        MODEL_ID, WIDTH, best_layer, language=LANGUAGE, indices=indices)

    fixed_threshold = float(alpha_data.get("threshold", 0.0))
    n_emo, n_cand = alpha_raw.shape

    print(f"  Best layer: L{best_layer}")
    print(f"  Alpha shape: ({n_emo}, {n_cand})  |  {len(emotion_classes)} emotions × {n_cand} candidates")
    print(f"  Fixed threshold: {fixed_threshold:+.2f}")

    # Cap Top-K values at n_cand
    top_k_values = [k for k in TOP_K_VALUES if k <= n_cand]
    if n_cand not in top_k_values:
        top_k_values.append(n_cand)
    top_k_values = sorted(top_k_values)
    print(f"  Top-K values: {top_k_values}")

    # ── Output directory ──
    out_dir   = ensure_dir(base_dir / "coefficient_ablation")
    plots_dir = ensure_dir(out_dir / "plots")

    # ── Load eval data ──
    eval_df, _ = load_binary_pairs(data_config, sp2_cfg.get("max_eval_samples", 100))
    print(f"  Eval: {len(eval_df)} pairs")

    # ── Prepare eval batches ──
    target_dev = _hook_target_device(model, best_layer, n_layers)
    emo_to_layer = {e: best_layer for e in emotion_classes}
    eval_batches = prepare_batches(
        eval_df, tokenizer, emotion_to_idx, [best_layer], emo_to_layer,
        sp2_cfg.get("batch_size", 4), sp2_cfg.get("max_seq_len", 128))

    # ── Unsteered baseline ──
    all_su, all_lb = [], []
    with torch.no_grad():
        for ids, mask, labels, emo_ids, layer_ids in eval_batches:
            all_su.append(forward_unsteered(ids, mask, model, yes_id, no_id).cpu())
            all_lb.append(labels.cpu())
    all_su = torch.cat(all_su).numpy()
    all_lb = torch.cat(all_lb).numpy()

    best_t_u, baseline_f1, _ = threshold_sweep(all_su, all_lb)
    print(f"  Unsteered baseline: F1={baseline_f1:.4f}")

    # ── If no threshold in alpha_star, compute from optimized run ──
    if fixed_threshold == 0.0:
        print(f"  WARNING: threshold was 0.0, computing from optimized eval...")
        res_opt = evaluate_method(model, alpha_raw, V_dec, best_layer, emotion_classes,
                                   emotion_to_idx, eval_batches, all_lb, n_layers,
                                   yes_id, no_id, 0.0, target_dev)
        fixed_threshold = res_opt["swept_threshold"]
        print(f"  Computed threshold: {fixed_threshold:+.2f}")

    # ══════════════════════════════════════════════
    #  EVALUATE EACH METHOD
    # ══════════════════════════════════════════════

    RESULTS = {}

    print(f"\n{'='*60}")
    print(f"  COEFFICIENT ABLATION ({LANGUAGE})")
    print(f"{'='*60}")

    # ── 1. Optimized (baseline) ──
    print(f"\n  [1/3+] Optimized (original α*) ...")
    RESULTS["optimized"] = evaluate_method(
        model, alpha_raw, V_dec, best_layer, emotion_classes, emotion_to_idx,
        eval_batches, all_lb, n_layers, yes_id, no_id, fixed_threshold, target_dev)
    r = RESULTS["optimized"]
    print(f"    Fixed F1={r['fixed_f1']:.4f}  Swept F1={r['swept_f1']:.4f}  "
          f"gap={r['recal_gap']:+.4f}")

    # ── 2a. Mean per-emotion ──
    print(f"\n  [2a/3+] Mean (per-emotion) ...")
    alpha_mean_pe = make_alpha_mean_per_emotion(alpha_raw)
    RESULTS["mean_per_emo"] = evaluate_method(
        model, alpha_mean_pe, V_dec, best_layer, emotion_classes, emotion_to_idx,
        eval_batches, all_lb, n_layers, yes_id, no_id, fixed_threshold, target_dev)
    r = RESULTS["mean_per_emo"]
    print(f"    Fixed F1={r['fixed_f1']:.4f}  Swept F1={r['swept_f1']:.4f}  "
          f"gap={r['recal_gap']:+.4f}")

    # ── 2b. Mean global ──
    print(f"\n  [2b/3+] Mean (global) ...")
    alpha_mean_gl = make_alpha_mean_global(alpha_raw)
    RESULTS["mean_global"] = evaluate_method(
        model, alpha_mean_gl, V_dec, best_layer, emotion_classes, emotion_to_idx,
        eval_batches, all_lb, n_layers, yes_id, no_id, fixed_threshold, target_dev)
    r = RESULTS["mean_global"]
    print(f"    Fixed F1={r['fixed_f1']:.4f}  Swept F1={r['swept_f1']:.4f}  "
          f"gap={r['recal_gap']:+.4f}")

    # ── 3. Top-K for each K ──
    for k in top_k_values:
        method_name = f"top_{k}"
        label = f"all ({n_cand})" if k == n_cand else str(k)
        print(f"\n  [3/3+] Top-K (K={label}) ...")
        alpha_topk = make_alpha_top_k(alpha_raw, k)
        RESULTS[method_name] = evaluate_method(
            model, alpha_topk, V_dec, best_layer, emotion_classes, emotion_to_idx,
            eval_batches, all_lb, n_layers, yes_id, no_id, fixed_threshold, target_dev)
        r = RESULTS[method_name]
        print(f"    Fixed F1={r['fixed_f1']:.4f}  Swept F1={r['swept_f1']:.4f}  "
              f"gap={r['recal_gap']:+.4f}")

    # ── Results table ──
    print(f"\n{'='*60}")
    print(f"  RESULTS ({LANGUAGE})")
    print(f"{'='*60}")

    rows = []
    for method, res in RESULTS.items():
        rows.append({
            "Method":        method,
            "Fixed F1":      res["fixed_f1"],
            "Swept F1":      res["swept_f1"],
            "Recal Gap":     res["recal_gap"],
            "Delta (fixed)": res["fixed_f1"] - baseline_f1,
            "Delta (swept)": res["swept_f1"] - baseline_f1,
        })

    results_df = pd.DataFrame(rows)
    print(results_df.to_string(index=False, float_format="%.4f"))

    print(f"\n  Unsteered baseline: {baseline_f1:.4f}")

    # ── Ranking ──
    sorted_fixed = sorted(RESULTS.items(), key=lambda x: x[1]["fixed_f1"], reverse=True)
    print(f"\n  Ranking (fixed threshold):")
    for rank, (method, res) in enumerate(sorted_fixed, 1):
        marker = " ★" if method == "optimized" else ""
        print(f"    #{rank} {method:20s}  F1={res['fixed_f1']:.4f}{marker}")

    opt_rank = next(i+1 for i, (m, _) in enumerate(sorted_fixed) if m == "optimized")
    if opt_rank == 1:
        margin = sorted_fixed[0][1]["fixed_f1"] - sorted_fixed[1][1]["fixed_f1"]
        print(f"\n  ✓ Optimized is #1 (margin={margin:+.4f} over #{2} {sorted_fixed[1][0]})")
    else:
        print(f"\n  ✗ Optimized is #{opt_rank} — {sorted_fixed[0][0]} beats it by "
              f"{sorted_fixed[0][1]['fixed_f1'] - RESULTS['optimized']['fixed_f1']:+.4f}")

    # ── Coefficient statistics ──
    sp = F.softplus(alpha_raw).cpu().numpy()
    print(f"\n  Coefficient statistics (softplus(α*)):")
    print(f"    Global mean:  {sp.mean():.4f}")
    print(f"    Global std:   {sp.std():.4f}")
    print(f"    Global max:   {sp.max():.4f}")
    print(f"    Global min:   {sp.min():.4f}")
    print(f"    Sparsity (softplus < 0.01): {(sp < 0.01).mean()*100:.1f}%")

    # Weight concentration
    for pct_label, pct in [("50%", 0.5), ("90%", 0.9)]:
        ks_needed = []
        for e in range(n_emo):
            sorted_vals = np.sort(sp[e])[::-1]
            cumsum = np.cumsum(sorted_vals)
            total = sorted_vals.sum()
            if total > 0:
                k_need = np.searchsorted(cumsum, pct * total) + 1
                ks_needed.append(k_need)
        if ks_needed:
            print(f"    K for {pct_label} weight: mean={np.mean(ks_needed):.1f}, "
                  f"median={np.median(ks_needed):.0f} (of {n_cand} total)")

    # ── Plots ──
    plot_ablation_results(RESULTS, baseline_f1, LANGUAGE, best_layer,
                          plots_dir / f"ablation_results_{LANGUAGE}.png")
    plot_coefficient_distribution(alpha_raw, emotion_classes, LANGUAGE, best_layer,
                                  plots_dir / f"coefficient_distribution_{LANGUAGE}.png")

    # ── Save ──
    results_df.to_csv(out_dir / f"ablation_results_{LANGUAGE}.csv", index=False)
    save_json({
        "model_id":         MODEL_ID,
        "width":            WIDTH,
        "language":          LANGUAGE,
        "best_layer":       best_layer,
        "n_candidates":     n_cand,
        "n_emotions":       n_emo,
        "fixed_threshold":  float(fixed_threshold),
        "baseline_f1":      float(baseline_f1),
        "top_k_values":     top_k_values,
        "optimized_rank":   opt_rank,
        "per_method":       RESULTS,
        "coefficient_stats": {
            "global_mean": float(sp.mean()),
            "global_std":  float(sp.std()),
            "global_max":  float(sp.max()),
            "global_min":  float(sp.min()),
            "sparsity_pct": float((sp < 0.01).mean() * 100),
        },
    }, out_dir / f"ablation_results_{LANGUAGE}.json")

    print(f"\n  Results saved to {out_dir}")

    # Cleanup
    del eval_df, eval_batches, all_su, all_lb, V_dec
    gc.collect()
    torch.cuda.empty_cache()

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
