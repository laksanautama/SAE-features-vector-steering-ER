#!/usr/bin/env python3
"""
Contrastive Activation Addition (CAA) Comparison
==================================================
Implements CAA (Rimsky et al., 2023) as a comparison method for SAE feature
steering.  Uses layer probing results for target layer selection.

For each emotion:
  1. Construct contrastive prompt pairs (same text, opposite yes/no answers)
     with counterbalanced (A)/(B) positions to avoid answer-position bias.
  2. Extract last-token activations at the target layer for both prompts.
  3. Steering vector = mean(act_positive − act_negative).
  4. Sweep coefficient α, evaluate with the same binary-prompt → logit-diff
     → threshold_sweep → macro-F1 pipeline used by SP-2.

Usage:
    python scripts/run_caa_comparison.py --language indonesia
    python scripts/run_caa_comparison.py --language indonesia --seed 49 --run_id 1
"""

import argparse
import gc
import json
import random
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path

warnings.filterwarnings("ignore")

import sys; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (load_experiment_config, load_dataset_registry,
                         get_model_config, model_slug)
from src.data import load_emotion_dataset, load_binary_pairs, _resolve_splits
from src.model import load_model_and_tokenizer, free_model, get_token_ids
from src.evaluation import threshold_sweep
from src.prompt import build_binary_prompt
from src.utils import save_json, ensure_dir

# ── Optional imports with fallbacks ────────────────────────────────
try:
    from src.config import hf_login
except ImportError:
    def hf_login():
        try:
            from huggingface_hub import login
            import os
            token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
            if token:
                login(token=token, add_to_git_credential=False)
        except Exception:
            pass

try:
    from src.model import clear_hf_cache
except ImportError:
    def clear_hf_cache():
        import shutil
        from pathlib import Path
        cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
        if cache_dir.exists():
            for d in cache_dir.iterdir():
                if d.is_dir() and d.name.startswith("models--"):
                    try:
                        shutil.rmtree(d)
                        print(f"  Cleared cache: {d.name}")
                    except Exception:
                        pass

try:
    from src.model import DEVICE
except ImportError:
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ═══════════════════════════════════════════════════════════════════
# Layer resolution from probing results
# ═══════════════════════════════════════════════════════════════════

def get_probing_layer(model_id, language, output_dir):
    """
    Read ``overall_best_layer`` from the probing summary JSON for this
    model / language pair.  Searches under {output_dir}/{model_slug}/
    for ``probing_summary.json`` whose content matches model_id and language.

    Returns the layer index (int) or None if not found.
    """
    slug = model_slug(model_id)
    base = Path(output_dir) / slug

    if not base.exists():
        return None

    for path in sorted(base.rglob("probing_summary.json")):
        try:
            with open(path) as f:
                summary = json.load(f)
            summary_model = summary.get("model_id", "")
            summary_lang = summary.get("language", "").lower()
            if (summary_model in (model_id, model_slug(model_id))
                    and summary_lang == language.lower()):
                layer = summary.get("overall_best_layer")
                if layer is not None:
                    print(f"  Probing result: layer {layer} "
                          f"(from {path.relative_to(Path(output_dir))})")
                    return int(layer)
        except (json.JSONDecodeError, KeyError):
            continue

    return None


# ═══════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════
CAA_CONFIG = {
    "max_train_samples": 200,       # texts for steering vector computation
    "max_eval_samples":  100,       # per-emotion eval cap (same as SP-2)
    "max_seq_len":       128,       # same as SP-2
    "batch_size":        8,         # for activation extraction & eval
    "alpha_range": [-4.0, -2.0, -1.0,
                    1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0],
}


def set_seed(seed):
    """Set all random seeds for reproducibility within a run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"  Random seed set to {seed}")


# ═══════════════════════════════════════════════════════════════════
# Contrastive pair construction
# ═══════════════════════════════════════════════════════════════════

def build_contrastive_pair(text, emotion, counterbalance=False):
    """
    Build a contrastive prompt pair for CAA (Rimsky et al., 2023).

    Counterbalancing swaps (A)/(B) positions to avoid answer-position bias.
    Returns (positive_prompt, negative_prompt):
        positive = prompt where the answer points to "Yes"
        negative = prompt where the answer points to "No"
    """
    if not counterbalance:
        # Standard order: (A) Yes, (B) No
        prompt_base = (f'Text: "{text}"\n\n'
                       f'Does the text express {emotion}?\n'
                       f'(A) Yes\n'
                       f'(B) No')
        positive = f"{prompt_base}\n\nThe answer is (A)"
        negative = f"{prompt_base}\n\nThe answer is (B)"
    else:
        # Flipped order: (A) No, (B) Yes
        prompt_base = (f'Text: "{text}"\n\n'
                       f'Does the text express {emotion}?\n'
                       f'(A) No\n'
                       f'(B) Yes')
        positive = f"{prompt_base}\n\nThe answer is (B)"
        negative = f"{prompt_base}\n\nThe answer is (A)"
    return positive, negative


# ═══════════════════════════════════════════════════════════════════
# Activation extraction
# ═══════════════════════════════════════════════════════════════════

def extract_activations(model, tokenizer, prompts, target_layer,
                        max_seq_len, batch_size):
    """
    Extract last-token hidden states at *target_layer* for a list of prompts.

    Returns
    -------
    Tensor of shape (n_prompts, d_model)
    """
    all_activations = []

    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i:i + batch_size]
        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True,
                        truncation=True, max_length=max_seq_len).to(DEVICE)

        # Hook to capture hidden-state output of the target layer
        captured = {}
        def hook_fn(module, input, output):
            # Gemma layers return (hidden_states, ...) — first element
            captured["hidden"] = output[0].detach()

        handle = model.model.layers[target_layer].register_forward_hook(hook_fn)

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.float16):
                model(input_ids=enc.input_ids,
                      attention_mask=enc.attention_mask)

        handle.remove()

        # Last real token per sample
        seq_lens = enc.attention_mask.sum(dim=1) - 1
        batch_idx = torch.arange(len(batch_prompts), device=DEVICE)
        last_token_acts = captured["hidden"][batch_idx, seq_lens].float()

        all_activations.append(last_token_acts.cpu())
        del captured, enc
        torch.cuda.empty_cache()

    return torch.cat(all_activations, dim=0)


# ═══════════════════════════════════════════════════════════════════
# Steering vector computation
# ═══════════════════════════════════════════════════════════════════

def compute_steering_vectors(model, tokenizer, train_texts, emotion_classes,
                              target_layer, config, seed):
    """
    Compute one CAA steering vector per emotion.

    For each emotion:
      1. Build contrastive pairs (same text, yes vs no answer).
      2. Counterbalance answer positions (half A=Yes, half A=No).
      3. Extract activations at target layer (last token).
      4. steering_vector = mean(act_positive − act_negative).
         *Not* normalised — α controls magnitude (original CAA approach).

    Returns
    -------
    dict  {emotion: Tensor(d_model,)}
    """
    rng = random.Random(seed)
    max_texts = config["max_train_samples"]

    # Subsample texts if needed (seed-controlled → multi-run variance)
    if len(train_texts) > max_texts:
        indices = list(range(len(train_texts)))
        rng.shuffle(indices)
        train_texts = [train_texts[i] for i in indices[:max_texts]]

    # Assign counterbalancing per text (deterministic per seed)
    counterbalance_flags = [rng.random() < 0.5 for _ in train_texts]

    steering_vectors = {}

    for emo in emotion_classes:
        print(f"    Computing steering vector for '{emo}' "
              f"({len(train_texts)} texts) ...")

        pos_prompts, neg_prompts = [], []
        for text, cb in zip(train_texts, counterbalance_flags):
            pos, neg = build_contrastive_pair(text, emo, counterbalance=cb)
            pos_prompts.append(pos)
            neg_prompts.append(neg)

        # Extract activations for positive and negative prompts
        act_pos = extract_activations(model, tokenizer, pos_prompts,
                                       target_layer, config["max_seq_len"],
                                       config["batch_size"])
        act_neg = extract_activations(model, tokenizer, neg_prompts,
                                       target_layer, config["max_seq_len"],
                                       config["batch_size"])

        # Steering vector = mean activation difference (unnormalised)
        diff = act_pos - act_neg
        steering_vec = diff.mean(dim=0)

        raw_norm = steering_vec.norm().item()
        steering_vectors[emo] = steering_vec
        print(f"      ‖v‖ = {raw_norm:.4f}")

    return steering_vectors


# ═══════════════════════════════════════════════════════════════════
# Steered & unsteered evaluation
# ═══════════════════════════════════════════════════════════════════

def evaluate_with_steering(model, tokenizer, eval_df, steering_vectors,
                            target_layer, alpha, yes_id, no_id, config):
    """
    Run steered inference for all eval samples.

    Each sample is steered with the steering vector of its emotion query.
    Returns (scores, labels) as numpy arrays — order matches eval_df.
    """
    n_layers = model.config.num_hidden_layers

    # Group by emotion for efficient batch steering
    emotion_groups = {}
    for idx, row in eval_df.iterrows():
        emo = row["emotion_query"]
        if emo not in emotion_groups:
            emotion_groups[emo] = {"rows": [], "orig_idx": []}
        emotion_groups[emo]["rows"].append(row)
        emotion_groups[emo]["orig_idx"].append(idx)

    # Collect in original order
    scores_map = {}  # idx → score
    labels_map = {}  # idx → label

    for emo, group in emotion_groups.items():
        if emo not in steering_vectors:
            continue

        sv = steering_vectors[emo].to(DEVICE)
        rows = group["rows"]
        orig_indices = group["orig_idx"]

        prompts = [build_binary_prompt(r["text"], r["emotion_query"])
                   for r in rows]
        labels = [r["label"] for r in rows]

        # Hook: add α * steering_vector at the target layer
        # Pre-hook on the layer AFTER target (same convention as
        # SharedSteeringContext in src/steering.py)
        def make_hook(steering_vec, alpha_val):
            def hook_fn(module, args):
                h = args[0]
                delta = (alpha_val * steering_vec).to(dtype=h.dtype)
                # broadcast to (batch, seq_len, d_model)
                return (h + delta.unsqueeze(0).unsqueeze(0),) + args[1:]
            return hook_fn

        nxt = target_layer + 1
        target_module = (model.model.layers[nxt] if nxt < n_layers
                         else model.model.norm)
        handle = target_module.register_forward_pre_hook(
            make_hook(sv, alpha))

        for j in range(0, len(prompts), config["batch_size"]):
            bp = prompts[j:j + config["batch_size"]]
            bl = labels[j:j + config["batch_size"]]
            bi_idx = orig_indices[j:j + config["batch_size"]]

            enc = tokenizer(bp, return_tensors="pt", padding=True,
                            truncation=True,
                            max_length=config["max_seq_len"]).to(DEVICE)

            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(input_ids=enc.input_ids,
                                attention_mask=enc.attention_mask)

            seq_lens = enc.attention_mask.sum(dim=1) - 1
            bidx = torch.arange(len(bp), device=DEVICE)
            logit_diff = (out.logits[bidx, seq_lens, yes_id] -
                          out.logits[bidx, seq_lens, no_id]).float().cpu()

            for k, (oi, ld, lb) in enumerate(zip(bi_idx, logit_diff, bl)):
                scores_map[oi] = ld.item()
                labels_map[oi] = lb

            del enc, out
        handle.remove()
        torch.cuda.empty_cache()

    # Reconstruct arrays in original eval_df order
    all_idx = sorted(scores_map.keys())
    scores = np.array([scores_map[i] for i in all_idx], dtype=np.float32)
    labels = np.array([labels_map[i] for i in all_idx], dtype=np.float32)
    return scores, labels


def evaluate_unsteered(model, tokenizer, eval_df, yes_id, no_id, config):
    """Run unsteered baseline inference."""
    prompts = [build_binary_prompt(r["text"], r["emotion_query"])
               for _, r in eval_df.iterrows()]
    labels = eval_df["label"].values.astype(np.float32)

    all_scores = []
    for i in range(0, len(prompts), config["batch_size"]):
        batch = prompts[i:i + config["batch_size"]]
        enc = tokenizer(batch, return_tensors="pt", padding=True,
                        truncation=True,
                        max_length=config["max_seq_len"]).to(DEVICE)

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=enc.input_ids,
                            attention_mask=enc.attention_mask)

        seq_lens = enc.attention_mask.sum(dim=1) - 1
        bidx = torch.arange(len(batch), device=DEVICE)
        logit_diff = (out.logits[bidx, seq_lens, yes_id] -
                      out.logits[bidx, seq_lens, no_id]).float().cpu()
        all_scores.append(logit_diff)
        del enc, out

    return torch.cat(all_scores).numpy(), labels


# ═══════════════════════════════════════════════════════════════════
# Main pipeline
# ═══════════════════════════════════════════════════════════════════

def run_caa(model_id, language, data_config, exp_config, seed, run_id):
    """Run CAA comparison for one model and language."""
    config = {**CAA_CONFIG}
    output_dir = Path(exp_config["output_dir"])
    slug = model_slug(model_id)

    # Output path
    if run_id is not None:
        caa_dir = ensure_dir(output_dir / slug / "caa" / language
                             / f"run_{run_id:02d}")
    else:
        caa_dir = ensure_dir(output_dir / slug / "caa" / language)

    emotion_classes = data_config["emotion_classes"]

    # Target layer from probing results (per-language)
    target_layer = get_probing_layer(model_id, language,
                                      exp_config["output_dir"])
    if target_layer is None:
        print(f"  SKIPPED: probing_summary.json not found for "
              f"{model_id}/{language}. Run layer probing first.")
        return None

    print(f"\n{'='*60}")
    print(f"  CAA: {model_id}")
    print(f"  Language: {language}")
    print(f"  Target layer: {target_layer}")
    print(f"  Seed: {seed}")
    if run_id is not None:
        print(f"  Run ID: {run_id}")
    print(f"  α range: {config['alpha_range']}")
    print(f"  Output: {caa_dir}")
    print(f"{'='*60}")

    # ── Load model ─────────────────────────────────────────────
    hf_login()
    model, tokenizer = load_model_and_tokenizer(model_id)
    yes_id, no_id = get_token_ids(tokenizer)

    # ── Load training texts for steering vector computation ────
    text_col = data_config["text_column"]
    train_df, _ = load_emotion_dataset(data_config)
    train_texts = train_df[text_col].tolist()
    print(f"  Training texts available: {len(train_texts)}")

    # ── Compute steering vectors ───────────────────────────────
    print(f"\n  Computing CAA steering vectors at layer {target_layer} ...")
    steering_vectors = compute_steering_vectors(
        model, tokenizer, train_texts, emotion_classes,
        target_layer, config, seed)

    # Save steering vectors (as JSON-serialisable lists)
    sv_data = {emo: sv.tolist() for emo, sv in steering_vectors.items()}
    save_json(sv_data, caa_dir / "steering_vectors.json")
    print(f"  Saved {len(steering_vectors)} steering vectors")

    # ── Load eval data ─────────────────────────────────────────
    eval_df, _ = load_binary_pairs(data_config,
                                    config["max_eval_samples"])
    print(f"  Eval samples: {len(eval_df)}")

    # ── Unsteered baseline ─────────────────────────────────────
    print(f"\n  Evaluating unsteered baseline ...")
    scores_u, labels_u = evaluate_unsteered(
        model, tokenizer, eval_df, yes_id, no_id, config)
    bt_u, f1_u, sweep_u = threshold_sweep(scores_u, labels_u)
    print(f"    Unsteered: t={bt_u:+.1f}  F1={f1_u:.4f}")

    # ── Sweep α ────────────────────────────────────────────────
    print(f"\n  Sweeping α values ...")
    best_alpha = None
    best_f1 = -1.0
    best_thresh = None
    alpha_results = []

    for alpha in config["alpha_range"]:
        scores_s, labels_s = evaluate_with_steering(
            model, tokenizer, eval_df, steering_vectors,
            target_layer, alpha, yes_id, no_id, config)
        bt_s, f1_s, sweep_s = threshold_sweep(scores_s, labels_s)

        alpha_results.append({
            "alpha": alpha,
            "f1": float(f1_s),
            "best_threshold": float(bt_s),
        })
        marker = " *" if f1_s > best_f1 else ""
        print(f"    α={alpha:>6.1f}  t={bt_s:+.1f}  F1={f1_s:.4f}{marker}")

        if f1_s > best_f1:
            best_f1 = f1_s
            best_alpha = alpha
            best_thresh = bt_s

    print(f"\n  Best: α={best_alpha}  F1={best_f1:.4f}")
    print(f"  Delta vs unsteered: {best_f1 - f1_u:+.4f}")

    # ── Save results ───────────────────────────────────────────
    results = {
        "method": "caa",
        "model_id": model_id,
        "language": language,
        "target_layer": target_layer,
        "seed": seed,
        "run_id": run_id,
        "best_alpha": best_alpha,
        "steered_f1": float(best_f1),
        "best_thresh_steered": float(best_thresh),
        "unsteered_f1": float(f1_u),
        "best_thresh_unsteered": float(bt_u),
        "alpha_sweep": alpha_results,
        "config": config,
        "emotion_classes": emotion_classes,
        "n_train_texts": min(len(train_texts), config["max_train_samples"]),
        "n_eval_samples": len(eval_df),
    }
    save_json(results, caa_dir / "caa_results.json")

    # ── Clean up ───────────────────────────────────────────────
    free_model(model)
    clear_hf_cache()

    print(f"  Saved to {caa_dir}")
    return results


# ═══════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Run CAA (Rimsky et al., 2023) comparison")
    parser.add_argument("--language", default=None,
                        help="Language key from datasets.yaml "
                             "(omit to run all languages)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (controls text subsampling & "
                             "counterbalance assignment)")
    parser.add_argument("--run_id", type=int, default=None,
                        help="Run ID for multi-run significance testing "
                             "(saves to run_XX/ subdirectory)")
    args = parser.parse_args()

    set_seed(args.seed)

    exp_config = load_experiment_config()
    ds_reg = load_dataset_registry()

    if args.language:
        languages = [args.language]
    else:
        languages = list(ds_reg["languages"].keys())
        print(f"  Running all languages: {languages}")

    for language in languages:
        data_config = ds_reg["languages"][language]
        for model_id in exp_config["models"]:
            try:
                run_caa(model_id, language, data_config, exp_config,
                        args.seed, args.run_id)
            except Exception as e:
                print(f"\n  ERROR: {model_id}/{language}: {e}")
                import traceback; traceback.print_exc()
                continue

    print("\n\nAll CAA experiments complete.")


if __name__ == "__main__":
    main()