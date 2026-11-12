#!/usr/bin/env python3
# %% [markdown]
# # Steering Transfer Validation
#
# Tests whether the steering vector learned at the **best probing layer**
# transfers to other layers. The alpha weights and SAE decoder vectors
# (V_dec) come from the best layer — the only thing that changes is
# *which layer's hidden representation receives the perturbation*.
#
# This answers: "Is the best probing layer also the best injection point,
# or does the same steering vector work equally well elsewhere?"
#
# Supports multiple languages — model stays loaded across languages.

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

# Test layers: None = auto-sample 9 layers (early/mid/late) + best probe layer
# Or provide explicit list like [0, 5, 10, 15, 20, 25]
TEST_LAYERS     = None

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

# Auto-sample test layers if not specified
if TEST_LAYERS is None:
    third  = N // 3
    early  = [0, third // 2, third - 1]
    middle = [third, N // 2, 2 * third - 1]
    late   = [2 * third, N - N // 6, N - 2]
    BASE_TEST_LAYERS = sorted(set(early + middle + late))
else:
    BASE_TEST_LAYERS = sorted(TEST_LAYERS)

print(f"Model: {MODEL_ID}, N_layers: {N}")
print(f"Languages: {LANGUAGES}")
print(f"Base test layers ({len(BASE_TEST_LAYERS)}): {BASE_TEST_LAYERS}")

# %% [markdown]
# ## 2. Helper functions

# %%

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
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out = model(input_ids=ids, attention_mask=mask)
    sl = mask.sum(dim=1) - 1
    bi = torch.arange(ids.size(0), device=ids.device)
    return (out.logits[bi, sl, yes_id] - out.logits[bi, sl, no_id]).float()


def forward_steered_at_layer(ids, mask, model, alpha_dict, V_dict,
                              inject_layer, layer_emotion_map,
                              emotion_to_idx, n_layers,
                              yes_id, no_id, emo_ids):
    """
    Forward pass with steering injected at `inject_layer`.
    alpha_dict and V_dict contain the ORIGINAL best-layer weights — but
    MultiLayerSteeringContext hooks at `inject_layer` instead.
    """
    with MultiLayerSteeringContext(model, alpha_dict, V_dict, [inject_layer],
                                    layer_emotion_map, emotion_to_idx, n_layers,
                                    emo_ids=emo_ids):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(input_ids=ids, attention_mask=mask)
    sl = mask.sum(dim=1) - 1
    bi = torch.arange(ids.size(0), device=ids.device)
    return (out.logits[bi, sl, yes_id] - out.logits[bi, sl, no_id]).float()


def _hook_target_device(model, layer_j, n_layers):
    nxt = layer_j + 1
    target = (model.model.layers[nxt] if nxt < n_layers
              else model.model.norm)
    try:
        return next(target.parameters()).device
    except StopIteration:
        return DEVICE


# ──────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────

def plot_transfer_results(test_layers, steer_f1s, best_layer, best_layer_f1,
                           baseline_f1, probing_f1_map, language, save_path):
    """
    Three-panel plot:
    1. Bar chart of steered F1 per injection layer (best layer highlighted)
    2. Delta vs unsteered baseline
    3. Scatter: probing F1 vs transfer steering F1
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    labels_x = [f"L{l}" for l in test_layers]
    x = np.arange(len(test_layers))

    # Colors: best layer = orange, others = purple
    bar_colors = ["#E67E22" if l == best_layer else "#7F77DD" for l in test_layers]

    # Panel 1: Steered F1 per injection layer
    axes[0].bar(x, steer_f1s, color=bar_colors, alpha=0.8)
    axes[0].axhline(baseline_f1, color="red", linestyle="--", alpha=0.5,
                     label=f"Unsteered={baseline_f1:.4f}")
    axes[0].axhline(best_layer_f1, color="#E67E22", linestyle=":", alpha=0.5,
                     label=f"Best@L{best_layer}={best_layer_f1:.4f}")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels_x)
    axes[0].set_ylabel("Macro F1")
    axes[0].set_title(f"Transfer Steering F1 ({language})\n"
                      f"(weights from L{best_layer}, injected elsewhere)")
    axes[0].legend(fontsize=8)

    # Panel 2: Delta vs baseline
    deltas = [f - baseline_f1 for f in steer_f1s]
    delta_colors = ["#2ECC71" if d > 0 else "#E74C3C" for d in deltas]
    axes[1].bar(x, deltas, color=delta_colors, alpha=0.8)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels_x)
    axes[1].set_ylabel("Delta F1 vs Unsteered")
    axes[1].set_title("Steering Improvement per Injection Layer")

    # Panel 3: Probing F1 vs Transfer F1
    probe_vals = [probing_f1_map.get(l, 0) for l in test_layers]
    axes[2].scatter(probe_vals, steer_f1s, s=80, zorder=5,
                     c=["#E67E22" if l == best_layer else "#7F77DD" for l in test_layers])
    for j, layer in enumerate(test_layers):
        axes[2].annotate(f"L{layer}", (probe_vals[j], steer_f1s[j]),
                         textcoords="offset points", xytext=(5, 5), fontsize=9)
    if len(test_layers) >= 3:
        pv = np.array(probe_vals)
        sv = np.array(steer_f1s)
        valid = pv > 0  # skip layers without probing data
        if valid.sum() >= 3:
            z = np.polyfit(pv[valid], sv[valid], 1)
            p = np.poly1d(z)
            xl = np.linspace(pv[valid].min() - 0.01, pv[valid].max() + 0.01, 50)
            axes[2].plot(xl, p(xl), "--", color="#E74C3C", alpha=0.7)
            r, pval = spearmanr(pv[valid], sv[valid])
            axes[2].set_title(f"Probing F1 vs Transfer F1\nrho={r:.3f}, p={pval:.3f}")
        else:
            axes[2].set_title("Probing F1 vs Transfer F1")
    axes[2].axhline(baseline_f1, color="gray", linestyle=":", alpha=0.5)
    axes[2].set_xlabel("Probing F1"); axes[2].set_ylabel("Transfer Steering F1")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_decay_curve(test_layers, steer_f1s, best_layer, baseline_f1,
                     language, save_path):
    """
    Plot F1 as a function of distance from the best layer.
    Shows how quickly the steering signal decays.
    """
    distances = [abs(l - best_layer) for l in test_layers]
    sorted_pairs = sorted(zip(distances, steer_f1s, test_layers))

    fig, ax = plt.subplots(figsize=(10, 5))
    for dist, f1, layer in sorted_pairs:
        color = "#E67E22" if layer == best_layer else "#7F77DD"
        ax.scatter(dist, f1, s=80, color=color, zorder=5)
        ax.annotate(f"L{layer}", (dist, f1),
                     textcoords="offset points", xytext=(5, 5), fontsize=9)

    ax.axhline(baseline_f1, color="red", linestyle="--", alpha=0.5,
               label=f"Unsteered={baseline_f1:.4f}")
    ax.set_xlabel(f"|layer - L{best_layer}| (distance from best layer)")
    ax.set_ylabel("Transfer Steering F1")
    ax.set_title(f"Steering Decay from Best Layer — {language}\n"
                 f"(weights from L{best_layer})")
    ax.legend(fontsize=9)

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
# ## 4. Run transfer validation per language
#
# For each language:
# 1. Load the best layer's alpha_star.json (from SP2 run)
# 2. Load V_dec from the best layer's SAE
# 3. For each test layer: hook at that layer with the SAME alpha + V_dec
# 4. Evaluate and record F1

# %%
for lang_idx, LANGUAGE in enumerate(LANGUAGES):
    print(f"\n{'#'*70}")
    print(f"#  LANGUAGE {lang_idx+1}/{len(LANGUAGES)}: {LANGUAGE}")
    print(f"{'#'*70}")

    data_config     = ds_reg["languages"][LANGUAGE]
    emotion_classes = data_config["emotion_classes"]
    emotion_to_idx  = {e: i for i, e in enumerate(emotion_classes)}

    base_dir = resolve_output_dir(exp_config["output_dir"], MODEL_ID, WIDTH, LANGUAGE)

    # ── Find the best probing layer ──
    probing_dir = resolve_output_dir(exp_config["output_dir"], MODEL_ID, "probing", LANGUAGE)
    probe_csv   = probing_dir / "probe_results.csv"
    probing_f1  = {}
    best_probe_layer = None

    if probe_csv.exists():
        probe_df = pd.read_csv(probe_csv)
        best_probe_layer = int(probe_df.loc[probe_df["macro_f1"].idxmax(), "actual_layer"])
        for _, row in probe_df.iterrows():
            probing_f1[int(row["actual_layer"])] = float(row["macro_f1"])
        print(f"  Best probing layer: L{best_probe_layer}")
    else:
        print(f"  WARNING: {probe_csv} not found — cannot determine best layer")
        continue

    # ── Load the best layer's saved SP2 weights ──
    # From the regular SP2 run (not layer validation)
    unique_layers_best, lem_best, emo_to_layer_best = resolve_layers(
        MODEL_ID, "single", language=LANGUAGE)
    best_layer = unique_layers_best[0]   # the layer SP2 ran on (= best probe layer)
    mode_tag = f"layer{best_layer}"

    sp2_dir = base_dir / CAND_METHOD / f"sp2_{mode_tag}"
    alpha_path = sp2_dir / "alpha_star.json"

    if not alpha_path.exists():
        # Fallback: try layer_validation saved weights
        alpha_path = base_dir / "layer_validation" / f"layer_{best_layer}" / "alpha_star.json"

    if not alpha_path.exists():
        print(f"  SKIPPED: no alpha weights found for L{best_layer}")
        print(f"    Tried: {sp2_dir / 'alpha_star.json'}")
        print(f"    Tried: {base_dir / 'layer_validation' / f'layer_{best_layer}' / 'alpha_star.json'}")
        continue

    print(f"  Loading alpha from: {alpha_path}")
    with open(alpha_path) as f:
        alpha_data = json.load(f)

    # Reconstruct alpha and V_dec from the best layer
    best_layer_alpha = torch.tensor(
        alpha_data["alpha_per_layer"][str(best_layer)],
        dtype=torch.float32, device=DEVICE)

    # Load V_dec from best layer's SAE
    indices = (alpha_data.get("indices")
               or alpha_data.get("indices_per_layer", {}).get(str(best_layer)))
    if indices is None:
        print(f"  SKIPPED: no candidate indices in alpha_star.json")
        continue

    V_best = load_pretrained_sae_decoder(
        MODEL_ID, WIDTH, best_layer, language=LANGUAGE, indices=indices)

    original_f1 = alpha_data.get("steered_f1", None)
    print(f"  Best layer L{best_layer}: alpha shape={list(best_layer_alpha.shape)}, "
          f"|F_cand|={len(indices)}")
    if original_f1 is not None:
        print(f"  Original steered F1 at L{best_layer}: {original_f1:.4f}")

    # ── Build test layers (base + best probe) ──
    test_layers = sorted(set(BASE_TEST_LAYERS) | {best_layer})
    # Filter to valid range
    test_layers = [l for l in test_layers if 0 <= l < n_layers]
    print(f"  Test layers ({len(test_layers)}): {test_layers}")

    # ── Output directory ──
    out_dir   = ensure_dir(base_dir / "steering_transfer")
    plots_dir = ensure_dir(out_dir / "plots")

    # ── Load eval data ──
    eval_df, _ = load_binary_pairs(data_config, sp2_cfg.get("max_eval_samples", 100))
    print(f"  Eval: {len(eval_df)} pairs")

    # ── Unsteered baseline ──
    # Use first test layer for batching (doesn't matter which — unsteered ignores hooks)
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
    print(f"  Unsteered baseline: F1={baseline_f1:.4f} at t={best_t_u:+.1f}")

    # ── Evaluate transfer at each test layer ──
    print(f"\n{'='*60}")
    print(f"  TRANSFER EVALUATION ({LANGUAGE})")
    print(f"  Weights from L{best_layer}, injected at each test layer")
    print(f"{'='*60}")

    TRANSFER_RESULTS = {}

    for inject_layer in test_layers:
        print(f"\n  Injecting at L{inject_layer} ...")

        # Place alpha and V on the device of the injection point
        target_dev = _hook_target_device(model, inject_layer, n_layers)
        alpha_dict = {0: best_layer_alpha.to(target_dev)}
        V_dict     = {0: V_best.to(target_dev)}

        # The layer_emotion_map must reference inject_layer (the hook target)
        lem_transfer  = {inject_layer: emotion_classes}

        # Re-prepare batches with inject_layer as the target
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

        bts, f1s, _ = threshold_sweep(all_ss, all_lb)
        delta = f1s - baseline_f1

        TRANSFER_RESULTS[inject_layer] = {
            "steered_f1":  float(f1s),
            "delta":       float(delta),
            "threshold":   float(bts),
            "is_source":   (inject_layer == best_layer),
        }

        marker = " ★ SOURCE" if inject_layer == best_layer else ""
        print(f"    F1={f1s:.4f}  delta={delta:+.4f}  t={bts:+.1f}{marker}")

        del alpha_dict, V_dict, eval_batches_transfer, all_ss
        torch.cuda.empty_cache()

    # ── Results table ──
    print(f"\n{'='*60}")
    print(f"  RESULTS ({LANGUAGE})")
    print(f"{'='*60}")

    rows = []
    for layer in test_layers:
        tr = TRANSFER_RESULTS.get(layer, {})
        region = "early" if layer < N // 3 else "middle" if layer < 2 * N // 3 else "late"
        dist = abs(layer - best_layer)
        rows.append({
            "Layer":      f"L{layer}",
            "Region":     region,
            "Source":     "★" if layer == best_layer else "",
            "Distance":   dist,
            "Probing F1": probing_f1.get(layer, 0),
            "Transfer F1": tr.get("steered_f1", 0),
            "Delta":      tr.get("delta", 0),
            "Threshold":  tr.get("threshold", 0),
        })

    results_df = pd.DataFrame(rows)
    print(results_df.to_string(index=False))

    print(f"\n  Unsteered baseline: {baseline_f1:.4f}")
    best_transfer = results_df.loc[results_df["Transfer F1"].idxmax()]
    print(f"  Best transfer layer: {best_transfer['Layer']} "
          f"(F1={best_transfer['Transfer F1']:.4f})")
    source_row = results_df[results_df["Source"] == "★"]
    if len(source_row) > 0:
        print(f"  Source layer:        L{best_layer} "
              f"(F1={source_row.iloc[0]['Transfer F1']:.4f})")

    # ── Correlation: probing F1 vs transfer F1 ──
    valid_layers = [l for l in test_layers if probing_f1.get(l, 0) > 0]
    if len(valid_layers) >= 4:
        pv = np.array([probing_f1[l] for l in valid_layers])
        tv = np.array([TRANSFER_RESULTS[l]["steered_f1"] for l in valid_layers])
        r_sp, p_sp = spearmanr(pv, tv)
        r_pe, p_pe = pearsonr(pv, tv)
        print(f"\n  Correlation (probing vs transfer F1):")
        print(f"    Spearman: rho={r_sp:.4f}, p={p_sp:.4f}")
        print(f"    Pearson:  r={r_pe:.4f}, p={p_pe:.4f}")

    # ── Decay analysis ──
    distances = np.array([abs(l - best_layer) for l in test_layers])
    transfer_f1s = np.array([TRANSFER_RESULTS[l]["steered_f1"] for l in test_layers])
    if len(test_layers) >= 4:
        r_decay, p_decay = spearmanr(distances, transfer_f1s)
        print(f"\n  Decay (distance vs transfer F1):")
        print(f"    Spearman: rho={r_decay:.4f}, p={p_decay:.4f}")
        if r_decay < -0.3 and p_decay < 0.1:
            print(f"    → Steering decays with distance from source layer")
        else:
            print(f"    → No clear distance-based decay pattern")

    # ── Plots ──
    steer_f1_list = [TRANSFER_RESULTS[l]["steered_f1"] for l in test_layers]
    best_layer_f1 = TRANSFER_RESULTS[best_layer]["steered_f1"]

    plot_transfer_results(test_layers, steer_f1_list, best_layer, best_layer_f1,
                           baseline_f1, probing_f1, LANGUAGE,
                           plots_dir / "transfer_results.png")
    plot_decay_curve(test_layers, steer_f1_list, best_layer, baseline_f1,
                      LANGUAGE, plots_dir / "transfer_decay.png")

    # ── Save ──
    results_df.to_csv(out_dir / f"transfer_results_{LANGUAGE}.csv", index=False)
    save_json({
        "model_id":           MODEL_ID,
        "width":              WIDTH,
        "language":           LANGUAGE,
        "source_layer":       best_layer,
        "source_alpha_path":  str(alpha_path),
        "n_candidates":       len(indices),
        "baseline_f1":        float(baseline_f1),
        "baseline_threshold": float(best_t_u),
        "test_layers":        test_layers,
        "per_layer":          {str(l): TRANSFER_RESULTS[l] for l in test_layers},
    }, out_dir / f"transfer_results_{LANGUAGE}.json")

    print(f"\n  Results saved to {out_dir}")

    # Cleanup language-specific data
    del eval_df, eval_batches, all_su, all_lb
    gc.collect()

    print(f"\n  {LANGUAGE} complete.")

# Cleanup V_best (shared across languages only if same best layer — safer to keep per-lang)
del V_best
torch.cuda.empty_cache()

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
