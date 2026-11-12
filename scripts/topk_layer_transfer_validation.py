#!/usr/bin/env python3
# %% [markdown]
# # Top-K Layer Transfer Validation
#
# Similar to `steering_transfer_validation.py`, but instead of random
# sample layers from early/mid/late sections, this script uses the
# **top-K best layers from the layer probing module** as test layers.
#
# The question: "Among the layers where emotion information is most
# linearly accessible (top probing F1), is the #1 layer also the best
# steering injection point — or would the #2 or #3 layer work just as
# well or better?"
#
# All params (alpha, V_dec, threshold) come from the #1 best probing
# layer. The only change is which layer's hidden representation receives
# the perturbation.
#
# Reports both fixed-threshold F1 (primary) and swept-threshold F1.

# %% [markdown]
# ## 0. Configuration

# %%
# ──────────────────────────────────────────────────
# USER CONFIG — change these
# ──────────────────────────────────────────────────
LANGUAGES       = ["indonesia", "javanese", "sundanese"]
MODEL_ID        = "google/gemma-2-2b"
WIDTH           = "16k"
CAND_METHOD     = "semantic-based"     # "semantic-based" or "classifier-based"

# Number of top probing layers to test
TOP_K           = 3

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
from scipy.stats import spearmanr, pearsonr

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
print(f"Top-K layers from probing: {TOP_K}")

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


def forward_steered_at_layer(ids, mask, model, alpha_dict, V_dict,
                              inject_layer, layer_emotion_map,
                              emotion_to_idx, n_layers,
                              yes_id, no_id, emo_ids):
    with MultiLayerSteeringContext(model, alpha_dict, V_dict, [inject_layer],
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


def get_top_k_probing_layers(probe_csv, k):
    """
    Read probe_results.csv and return the top-K layers by macro F1.
    Returns list of (layer, probing_f1) sorted by F1 descending.
    """
    probe_df = pd.read_csv(probe_csv)
    # Filter out the embedding layer (actual_layer == -1)
    probe_df = probe_df[probe_df["actual_layer"] >= 0].copy()
    probe_df = probe_df.sort_values("macro_f1", ascending=False)
    top_k = probe_df.head(k)
    return [(int(row["actual_layer"]), float(row["macro_f1"]))
            for _, row in top_k.iterrows()]


# ──────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────

def plot_topk_transfer(test_layers, probing_f1s, fixed_f1s, swept_f1s,
                        best_layer, baseline_f1, language, save_path):
    """
    Three-panel plot for top-K layer comparison:
    1. Grouped bar: probing F1 vs fixed steering F1 vs swept steering F1
    2. Delta: fixed steering F1 - unsteered baseline
    3. Scatter: probing F1 vs fixed steering F1 with rank annotations
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    labels_x = [f"L{l}" for l in test_layers]
    x = np.arange(len(test_layers))
    w = 0.25

    # Colors: #1 = orange, rest = purple shades
    bar_c_probe = ["#E67E22" if l == best_layer else "#3498DB" for l in test_layers]
    bar_c_fixed = ["#E67E22" if l == best_layer else "#7F77DD" for l in test_layers]
    bar_c_swept = ["#F5B041" if l == best_layer else "#AEB6BF" for l in test_layers]

    # Panel 1: Grouped bar — probing F1 vs fixed vs swept
    ax = axes[0]
    ax.bar(x - w, probing_f1s, w, color=bar_c_probe, alpha=0.7, label="Probing F1")
    ax.bar(x,     fixed_f1s,   w, color=bar_c_fixed, alpha=0.85, label="Steering F1 (fixed t)")
    ax.bar(x + w, swept_f1s,   w, color=bar_c_swept, alpha=0.65, label="Steering F1 (swept t)")
    ax.axhline(baseline_f1, color="red", linestyle="--", alpha=0.5,
               label=f"Unsteered={baseline_f1:.4f}")
    ax.set_xticks(x); ax.set_xticklabels(labels_x)
    ax.set_ylabel("Macro F1")
    ax.set_title(f"Top-{len(test_layers)} Probing Layers ({language})\n"
                 f"Params from L{best_layer} ★")
    ax.legend(fontsize=7, loc="lower left")
    # Rank annotations
    for j, layer in enumerate(test_layers):
        rank = j + 1  # layers are sorted by probing F1
        marker = "★" if layer == best_layer else f"#{rank}"
        ax.text(x[j], max(probing_f1s[j], fixed_f1s[j], swept_f1s[j]) + 0.005,
                marker, ha="center", fontsize=8, fontweight="bold",
                color="#E67E22" if layer == best_layer else "#333")

    # Panel 2: Delta vs unsteered (fixed threshold)
    ax = axes[1]
    deltas = [f - baseline_f1 for f in fixed_f1s]
    delta_colors = ["#2ECC71" if d > 0 else "#E74C3C" for d in deltas]
    bars = ax.bar(x, deltas, color=delta_colors, alpha=0.8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels_x)
    ax.set_ylabel("Delta F1 vs Unsteered")
    ax.set_title("Fixed-Threshold Steering Improvement")
    # Highlight best layer
    best_idx = test_layers.index(best_layer)
    ax.bar(best_idx, deltas[best_idx], color="#E67E22", alpha=0.9)
    # Value labels
    for j, (bar, d) in enumerate(zip(bars, deltas)):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + (0.003 if d >= 0 else -0.008),
                f"{d:+.3f}", ha="center", fontsize=8)

    # Panel 3: Scatter — probing F1 vs fixed steering F1
    ax = axes[2]
    colors_scatter = ["#E67E22" if l == best_layer else "#7F77DD" for l in test_layers]
    ax.scatter(probing_f1s, fixed_f1s, s=100, c=colors_scatter, zorder=5, edgecolors="white")
    for j, layer in enumerate(test_layers):
        rank = j + 1
        label = f"L{layer} (#{rank})"
        ax.annotate(label, (probing_f1s[j], fixed_f1s[j]),
                    textcoords="offset points", xytext=(6, 6), fontsize=8)

    # Diagonal reference line (probing = steering)
    all_vals = probing_f1s + fixed_f1s
    lo, hi = min(all_vals) - 0.02, max(all_vals) + 0.02
    ax.plot([lo, hi], [lo, hi], ":", color="gray", alpha=0.5, label="probing = steering")
    ax.axhline(baseline_f1, color="red", linestyle="--", alpha=0.4)

    # Correlation
    if len(test_layers) >= 3:
        r, p = spearmanr(probing_f1s, fixed_f1s)
        ax.set_title(f"Probing F1 vs Steering F1\n(Spearman ρ={r:.3f}, p={p:.3f})")
    else:
        ax.set_title("Probing F1 vs Steering F1")

    ax.set_xlabel("Probing F1 (layer selection criterion)")
    ax.set_ylabel("Steering F1 (fixed threshold)")
    ax.legend(fontsize=8)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_probing_vs_steering_rank(test_layers, probing_f1s, fixed_f1s,
                                   best_layer, language, save_path):
    """
    Side-by-side horizontal rank chart: probing rank vs steering rank.
    Shows whether the probing ranking predicts the steering ranking.
    """
    n = len(test_layers)

    # Probing rank (already sorted by probing F1)
    probe_rank = {l: i+1 for i, l in enumerate(test_layers)}

    # Steering rank
    sorted_steer = sorted(zip(fixed_f1s, test_layers), reverse=True)
    steer_rank = {l: i+1 for i, (_, l) in enumerate(sorted_steer)}

    fig, axes = plt.subplots(1, 2, figsize=(12, max(4, n * 0.6)))

    for ax_idx, (title, rank_map) in enumerate([
        ("Probing Rank", probe_rank),
        ("Steering Rank (fixed t)", steer_rank),
    ]):
        ax = axes[ax_idx]
        sorted_layers = sorted(rank_map.keys(), key=lambda l: rank_map[l])
        positions = range(len(sorted_layers))

        colors = ["#E67E22" if l == best_layer else "#7F77DD" for l in sorted_layers]

        if ax_idx == 0:
            vals = [probing_f1s[test_layers.index(l)] for l in sorted_layers]
        else:
            vals = [fixed_f1s[test_layers.index(l)] for l in sorted_layers]

        ax.barh(positions, vals, color=colors, alpha=0.8)
        ax.set_yticks(positions)
        ylabels = []
        for l in sorted_layers:
            marker = " ★" if l == best_layer else ""
            ylabels.append(f"L{l}{marker}")
        ax.set_yticklabels(ylabels)
        ax.invert_yaxis()
        ax.set_xlabel("Macro F1")
        ax.set_title(title)

        # Value labels
        for j, (pos, val) in enumerate(zip(positions, vals)):
            ax.text(val + 0.002, pos, f"{val:.4f}", va="center", fontsize=8)

    # Rank concordance
    probe_ranks = [probe_rank[l] for l in test_layers]
    steer_ranks = [steer_rank[l] for l in test_layers]
    if n >= 3:
        r, p = spearmanr(probe_ranks, steer_ranks)
        fig.suptitle(f"Probing vs Steering Rank — {language}\n"
                     f"Rank correlation: Spearman ρ={r:.3f}, p={p:.3f}",
                     fontsize=11, y=1.02)
    else:
        fig.suptitle(f"Probing vs Steering Rank — {language}", fontsize=11, y=1.02)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# %% [markdown]
# ## 3. Load model (shared across all languages)

# %%
model, tokenizer = load_model_and_tokenizer(MODEL_ID)
n_layers = model.config.num_hidden_layers
yes_id, no_id = get_token_ids(tokenizer)

# %% [markdown]
# ## 4. Run top-K layer transfer validation per language

# %%
for lang_idx, LANGUAGE in enumerate(LANGUAGES):
    print(f"\n{'#'*70}")
    print(f"#  LANGUAGE {lang_idx+1}/{len(LANGUAGES)}: {LANGUAGE}")
    print(f"{'#'*70}")

    data_config     = ds_reg["languages"][LANGUAGE]
    emotion_classes = data_config["emotion_classes"]
    emotion_to_idx  = {e: i for i, e in enumerate(emotion_classes)}

    base_dir = resolve_output_dir(exp_config["output_dir"], MODEL_ID, WIDTH, LANGUAGE)

    # ── Get top-K probing layers ──
    probing_dir = resolve_output_dir(exp_config["output_dir"], MODEL_ID, "probing", LANGUAGE)
    probe_csv   = probing_dir / "probe_results.csv"

    if not probe_csv.exists():
        print(f"  WARNING: {probe_csv} not found — skipping")
        continue

    top_k_layers = get_top_k_probing_layers(probe_csv, TOP_K)
    # test_layers sorted by probing rank (descending F1)
    test_layers = [l for l, _ in top_k_layers]
    probing_f1_map = {l: f1 for l, f1 in top_k_layers}

    best_layer = test_layers[0]  # #1 probing layer

    print(f"  Top-{TOP_K} probing layers:")
    for rank, (layer, pf1) in enumerate(top_k_layers, 1):
        marker = " ★ BEST" if rank == 1 else ""
        print(f"    #{rank}  L{layer}  probing F1={pf1:.4f}{marker}")

    # ── Load the best layer's saved SP2 weights ──
    mode_tag = f"layer{best_layer}"
    sp2_dir = base_dir / CAND_METHOD / f"sp2_{mode_tag}"
    alpha_path = sp2_dir / "alpha_star.json"

    if not alpha_path.exists():
        alpha_path = base_dir / "layer_validation" / f"layer_{best_layer}" / "alpha_star.json"

    if not alpha_path.exists():
        print(f"  SKIPPED: no alpha weights found for L{best_layer}")
        print(f"    Tried: {sp2_dir / 'alpha_star.json'}")
        print(f"    Tried: {base_dir / 'layer_validation' / f'layer_{best_layer}' / 'alpha_star.json'}")
        continue

    print(f"\n  Loading alpha from: {alpha_path}")
    with open(alpha_path) as f:
        alpha_data = json.load(f)

    best_layer_alpha = torch.tensor(
        alpha_data["alpha_per_layer"][str(best_layer)],
        dtype=torch.float32, device=DEVICE)

    indices = (alpha_data.get("indices")
               or alpha_data.get("indices_per_layer", {}).get(str(best_layer)))
    if indices is None:
        print(f"  SKIPPED: no candidate indices in alpha_star.json")
        continue

    V_best = load_pretrained_sae_decoder(
        MODEL_ID, WIDTH, best_layer, language=LANGUAGE, indices=indices)

    fixed_threshold = alpha_data.get("threshold", None)
    if fixed_threshold is not None:
        fixed_threshold = float(fixed_threshold)

    original_f1 = alpha_data.get("steered_f1", None)
    print(f"  Alpha shape: {list(best_layer_alpha.shape)}, |F_cand|={len(indices)}")
    print(f"  Fixed threshold: {fixed_threshold}")
    if original_f1 is not None:
        print(f"  Original steered F1 at L{best_layer}: {original_f1:.4f}")

    # ── Output directory ──
    out_dir   = ensure_dir(base_dir / "topk_layer_transfer")
    plots_dir = ensure_dir(out_dir / "plots")

    # ── Load eval data ──
    eval_df, _ = load_binary_pairs(data_config, sp2_cfg.get("max_eval_samples", 100))
    print(f"  Eval: {len(eval_df)} pairs")

    # ── Unsteered baseline ──
    _temp_emo_to_layer = {e: test_layers[0] for e in emotion_classes}
    eval_batches = prepare_batches(
        eval_df, tokenizer, emotion_to_idx, [test_layers[0]], _temp_emo_to_layer,
        sp2_cfg.get("batch_size", 4), sp2_cfg.get("max_seq_len", 128))

    all_su, all_lb = [], []
    with torch.no_grad():
        for ids, mask, labels, emo_ids, layer_ids in eval_batches:
            all_su.append(forward_unsteered(ids, mask, model, yes_id, no_id).cpu())
            all_lb.append(labels.cpu())
    all_su = torch.cat(all_su).numpy()
    all_lb = torch.cat(all_lb).numpy()

    best_t_u, baseline_f1, _ = threshold_sweep(all_su, all_lb)
    print(f"  Unsteered baseline: F1={baseline_f1:.4f}")

    # ── Evaluate at each top-K layer ──
    print(f"\n{'='*60}")
    print(f"  TOP-{TOP_K} LAYER TRANSFER ({LANGUAGE})")
    print(f"  All params from L{best_layer} (probing #1)")
    print(f"{'='*60}")

    TRANSFER_RESULTS = {}

    for inject_layer in test_layers:
        probe_rank = test_layers.index(inject_layer) + 1
        print(f"\n  Injecting at L{inject_layer} (probing #{probe_rank}) ...")

        target_dev = _hook_target_device(model, inject_layer, n_layers)
        alpha_dict = {0: best_layer_alpha.to(target_dev)}
        V_dict     = {0: V_best.to(target_dev)}

        lem_transfer = {inject_layer: emotion_classes}
        emo_to_layer_transfer = {e: inject_layer for e in emotion_classes}
        eval_batches_transfer = prepare_batches(
            eval_df, tokenizer, emotion_to_idx, [inject_layer], emo_to_layer_transfer,
            sp2_cfg.get("batch_size", 4), sp2_cfg.get("max_seq_len", 128))

        all_ss = []
        with torch.no_grad():
            for ids, mask, labels, emo_ids, layer_ids in eval_batches_transfer:
                all_ss.append(forward_steered_at_layer(
                    ids, mask, model, alpha_dict, V_dict,
                    inject_layer, lem_transfer, emotion_to_idx,
                    n_layers, yes_id, no_id, emo_ids).cpu())
        all_ss = torch.cat(all_ss).numpy()

        # Swept threshold
        swept_t, swept_f1, _ = threshold_sweep(all_ss, all_lb)

        # Fixed threshold
        if fixed_threshold is not None:
            fixed_f1 = compute_f1_at_fixed_threshold(all_ss, all_lb, fixed_threshold)
        else:
            if inject_layer == best_layer:
                fixed_threshold = swept_t
                fixed_f1 = swept_f1
                print(f"    (computed fixed threshold: {fixed_threshold:+.1f})")
            else:
                fixed_f1 = 0.0

        recal_gap = swept_f1 - fixed_f1
        delta_fixed = fixed_f1 - baseline_f1

        TRANSFER_RESULTS[inject_layer] = {
            "probe_rank":      probe_rank,
            "probing_f1":      probing_f1_map[inject_layer],
            "fixed_f1":        float(fixed_f1),
            "swept_f1":        float(swept_f1),
            "fixed_threshold": float(fixed_threshold) if fixed_threshold is not None else None,
            "swept_threshold": float(swept_t),
            "recal_gap":       float(recal_gap),
            "delta_fixed":     float(delta_fixed),
            "is_source":       (inject_layer == best_layer),
        }

        marker = " ★ SOURCE" if inject_layer == best_layer else ""
        print(f"    Probing F1={probing_f1_map[inject_layer]:.4f}  "
              f"Fixed F1={fixed_f1:.4f}  Swept F1={swept_f1:.4f}  "
              f"gap={recal_gap:+.4f}{marker}")

        del alpha_dict, V_dict, eval_batches_transfer, all_ss
        torch.cuda.empty_cache()

    # ── Backfill if threshold was missing ──
    if any(TRANSFER_RESULTS[l]["fixed_f1"] == 0.0 and l != best_layer
           for l in test_layers):
        print(f"\n  Backfilling fixed-threshold F1 with t={fixed_threshold:+.1f} ...")
        for inject_layer in test_layers:
            if TRANSFER_RESULTS[inject_layer]["fixed_f1"] == 0.0:
                target_dev = _hook_target_device(model, inject_layer, n_layers)
                alpha_dict = {0: best_layer_alpha.to(target_dev)}
                V_dict     = {0: V_best.to(target_dev)}
                lem_transfer = {inject_layer: emotion_classes}
                emo_to_layer_transfer = {e: inject_layer for e in emotion_classes}
                eval_batches_transfer = prepare_batches(
                    eval_df, tokenizer, emotion_to_idx, [inject_layer], emo_to_layer_transfer,
                    sp2_cfg.get("batch_size", 4), sp2_cfg.get("max_seq_len", 128))
                all_ss = []
                with torch.no_grad():
                    for ids, mask, labels, emo_ids, layer_ids in eval_batches_transfer:
                        all_ss.append(forward_steered_at_layer(
                            ids, mask, model, alpha_dict, V_dict,
                            inject_layer, lem_transfer, emotion_to_idx,
                            n_layers, yes_id, no_id, emo_ids).cpu())
                all_ss = torch.cat(all_ss).numpy()
                ff1 = compute_f1_at_fixed_threshold(all_ss, all_lb, fixed_threshold)
                TRANSFER_RESULTS[inject_layer]["fixed_f1"] = float(ff1)
                TRANSFER_RESULTS[inject_layer]["fixed_threshold"] = float(fixed_threshold)
                TRANSFER_RESULTS[inject_layer]["recal_gap"] = float(
                    TRANSFER_RESULTS[inject_layer]["swept_f1"] - ff1)
                TRANSFER_RESULTS[inject_layer]["delta_fixed"] = float(ff1 - baseline_f1)
                print(f"    L{inject_layer}: Fixed F1={ff1:.4f}")
                del alpha_dict, V_dict, eval_batches_transfer, all_ss
                torch.cuda.empty_cache()

    # ── Results table ──
    print(f"\n{'='*60}")
    print(f"  RESULTS ({LANGUAGE})")
    print(f"{'='*60}")

    rows = []
    for layer in test_layers:
        tr = TRANSFER_RESULTS[layer]
        rows.append({
            "Probe Rank":    f"#{tr['probe_rank']}",
            "Layer":         f"L{layer}",
            "Source":        "★" if layer == best_layer else "",
            "Probing F1":    tr["probing_f1"],
            "Fixed F1":      tr["fixed_f1"],
            "Swept F1":      tr["swept_f1"],
            "Recal Gap":     tr["recal_gap"],
            "Delta (fixed)": tr["delta_fixed"],
        })

    results_df = pd.DataFrame(rows)
    print(results_df.to_string(index=False, float_format="%.4f"))

    # ── Summary ──
    print(f"\n  Unsteered baseline: {baseline_f1:.4f}")
    print(f"  Fixed threshold:    {fixed_threshold:+.1f} (from L{best_layer})")

    source_fixed = TRANSFER_RESULTS[best_layer]["fixed_f1"]
    source_swept = TRANSFER_RESULTS[best_layer]["swept_f1"]

    # Steering rank
    fixed_f1_list = [TRANSFER_RESULTS[l]["fixed_f1"] for l in test_layers]
    sorted_by_steer = sorted(zip(fixed_f1_list, test_layers), reverse=True)
    steer_rank_best = next(i+1 for i, (_, l) in enumerate(sorted_by_steer) if l == best_layer)

    print(f"\n  Best probing layer L{best_layer}:")
    print(f"    Probing rank:  #1 (F1={probing_f1_map[best_layer]:.4f})")
    print(f"    Steering rank: #{steer_rank_best} (fixed F1={source_fixed:.4f})")

    if steer_rank_best == 1:
        if len(test_layers) > 1:
            margin = source_fixed - sorted_by_steer[1][1]["fixed_f1"] \
                if isinstance(sorted_by_steer[1][1], dict) else \
                source_fixed - TRANSFER_RESULTS[sorted_by_steer[1][1]]["fixed_f1"]
            runner_up = sorted_by_steer[1][1]
            print(f"    ✓ Also #1 in steering (margin={margin:+.4f} over L{runner_up})")
    else:
        winner_layer = sorted_by_steer[0][1]
        winner_f1 = sorted_by_steer[0][0]
        print(f"    ✗ L{winner_layer} (probing #{test_layers.index(winner_layer)+1}) "
              f"beats it in steering by {winner_f1 - source_fixed:+.4f}")

    # Rank correlation
    if len(test_layers) >= 3:
        probe_ranks = list(range(1, len(test_layers) + 1))
        steer_ranks = [next(i+1 for i, (_, l2) in enumerate(sorted_by_steer) if l2 == l)
                       for l in test_layers]
        r, p = spearmanr(probe_ranks, steer_ranks)
        print(f"\n  Rank correlation (probing vs steering):")
        print(f"    Spearman ρ = {r:.4f}, p = {p:.4f}")
        if r > 0.7 and p < 0.1:
            print(f"    → Strong agreement: probing rank predicts steering rank")
        elif r > 0.3:
            print(f"    → Moderate agreement")
        else:
            print(f"    → Weak/no agreement: probing rank does NOT predict steering rank")

    # How many top-K layers beat unsteered?
    n_above_baseline = sum(1 for l in test_layers if TRANSFER_RESULTS[l]["fixed_f1"] > baseline_f1)
    print(f"\n  Layers above unsteered baseline (fixed t): {n_above_baseline}/{len(test_layers)}")

    # ── Plots ──
    probing_f1s = [probing_f1_map[l] for l in test_layers]
    fixed_f1s   = [TRANSFER_RESULTS[l]["fixed_f1"] for l in test_layers]
    swept_f1s   = [TRANSFER_RESULTS[l]["swept_f1"] for l in test_layers]

    plot_topk_transfer(test_layers, probing_f1s, fixed_f1s, swept_f1s,
                       best_layer, baseline_f1, LANGUAGE,
                       plots_dir / f"topk_transfer_{LANGUAGE}.png")
    plot_probing_vs_steering_rank(test_layers, probing_f1s, fixed_f1s,
                                  best_layer, LANGUAGE,
                                  plots_dir / f"rank_comparison_{LANGUAGE}.png")

    # ── Save ──
    results_df.to_csv(out_dir / f"topk_transfer_{LANGUAGE}.csv", index=False)
    save_json({
        "model_id":             MODEL_ID,
        "width":                WIDTH,
        "language":             LANGUAGE,
        "top_k":                TOP_K,
        "source_layer":         best_layer,
        "source_alpha_path":    str(alpha_path),
        "n_candidates":         len(indices),
        "fixed_threshold":      float(fixed_threshold),
        "baseline_f1":          float(baseline_f1),
        "steer_rank_of_best":   steer_rank_best,
        "test_layers":          test_layers,
        "per_layer":            {str(l): TRANSFER_RESULTS[l] for l in test_layers},
    }, out_dir / f"topk_transfer_{LANGUAGE}.json")

    print(f"\n  Results saved to {out_dir}")

    # Cleanup
    del eval_df, eval_batches, all_su, all_lb, V_best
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