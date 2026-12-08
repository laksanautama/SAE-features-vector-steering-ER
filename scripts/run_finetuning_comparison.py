#!/usr/bin/env python3
"""
Fine-Tuning Comparison Experiment
==================================
Fine-tunes each model for binary emotion classification using three methods:
  1. Standard fine-tuning (last 2 transformer layers + LM head)
  2. LoRA (Low-Rank Adaptation on q_proj, v_proj)
  3. QLoRA (LoRA on 4-bit NF4 quantized model)

Uses the same evaluation pipeline as SP2 (binary yes/no prompt, logit-difference
scoring, threshold-sweep → macro F1) so results are comparable later.

Usage:
    python scripts/run_finetuning_comparison.py --language indonesia
    python scripts/run_finetuning_comparison.py          # all languages
    python scripts/run_finetuning_comparison.py --model google/gemma-2-2b

For significance testing (run N times with different seeds):
    python scripts/run_finetuning_comparison.py --seed 42 --run_id 1
    python scripts/run_finetuning_comparison.py --seed 123 --run_id 2
    ...
    python scripts/significance_test.py --n_runs 10
"""

import argparse
import gc
import json
import random
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

import sys; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (load_experiment_config, load_dataset_registry,
                         model_slug, resolve_output_dir)
from src.data import load_binary_pairs, _resolve_splits
from src.model import get_token_ids, free_model
from src.evaluation import threshold_sweep
from src.prompt import build_binary_prompt
from src.utils import save_json, ensure_dir

from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM,
                           BitsAndBytesConfig, get_linear_schedule_with_warmup)
from peft import (LoraConfig, get_peft_model, prepare_model_for_kbit_training,
                  TaskType)


# Try importing optional utilities (may not exist in all setups)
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


def set_seed(seed):
    """Set all random seeds for reproducibility within a run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic ops can be slower but ensure reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"  Random seed set to {seed}")


# ═══════════════════════════════════════════════════════════════
# Hyperparameters (shared across methods for fair comparison)
# ═══════════════════════════════════════════════════════════════
FT_CONFIG = {
    "n_epochs":       5,
    "batch_size":     4,
    "lr":             2e-5,       # standard FT
    "lr_lora":        1e-4,       # LoRA / QLoRA
    "max_seq_len":    128,        # same as SP2
    "warmup_ratio":   0.1,
    "weight_decay":   0.01,
    "max_train_samples": 500,     # same as SP2
    "max_eval_samples":  100,     # same as SP2
    # LoRA config
    "lora_r":         16,
    "lora_alpha":     32,
    "lora_dropout":   0.05,
    "lora_target_modules": ["q_proj", "v_proj"],
}


# ═══════════════════════════════════════════════════════════════
# Data loading — build binary pairs from TRAIN split
# ═══════════════════════════════════════════════════════════════

def load_train_binary_pairs(data_config, max_samples=500):
    """
    Build (text, emotion_query, label) pairs from the TRAIN split.
    load_binary_pairs() only loads eval split, so we need this for training.
    """
    lk = {"path": data_config["hf_dataset_id"]}
    if data_config.get("hf_subset"):
        lk["name"] = data_config["hf_subset"]
    ds = load_dataset(**lk)

    emo_cols = data_config["emotion_classes"]
    text_col = data_config["text_column"]
    non_neutral = [e for e in emo_cols if e != "neutral"]

    train_sp, _ = _resolve_splits(ds)
    split = ds[train_sp]
    if max_samples:
        split = split.select(range(min(max_samples, len(split))))

    df = split.to_pandas()
    for e in emo_cols:
        if e not in df.columns:
            df[e] = 0
        df[e] = df[e].astype(int)
    if "neutral" in emo_cols:
        df["neutral"] = (df[non_neutral].sum(axis=1) == 0).astype(int)

    rows = []
    for _, row in df.iterrows():
        for emo in emo_cols:
            rows.append({
                "text": row[text_col],
                "emotion_query": emo,
                "label": int(row[emo]),
            })
    return pd.DataFrame(rows), emo_cols


# ═══════════════════════════════════════════════════════════════
# Model loading per method
# ═══════════════════════════════════════════════════════════════

def load_model_for_standard_ft(model_id):
    """Load model in float16 for standard fine-tuning (last N layers trainable)."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id, device_map="auto", torch_dtype=torch.float16,
        attn_implementation="eager")

    # Freeze everything first
    for p in model.parameters():
        p.requires_grad = False

    # Unfreeze last 2 transformer layers + LM head
    n_layers = model.config.num_hidden_layers
    for i in range(max(0, n_layers - 2), n_layers):
        for p in model.model.layers[i].parameters():
            p.requires_grad = True
            p.data = p.data.float()  # train in float32

    for p in model.lm_head.parameters():
        p.requires_grad = True
        p.data = p.data.float()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"  Standard FT: {trainable:,} / {total:,} params trainable "
          f"({100*trainable/total:.2f}%)")

    return model, tokenizer


def load_model_for_lora(model_id):
    """Load model in float16 + attach LoRA adapters."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id, device_map="auto", torch_dtype=torch.float16,
        attn_implementation="eager")

    lora_config = LoraConfig(
        r=FT_CONFIG["lora_r"],
        lora_alpha=FT_CONFIG["lora_alpha"],
        lora_dropout=FT_CONFIG["lora_dropout"],
        target_modules=FT_CONFIG["lora_target_modules"],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


def load_model_for_qlora(model_id):
    """Load model in 4-bit NF4 + attach LoRA adapters."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id, device_map="auto", quantization_config=bnb_config,
        attn_implementation="eager")

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=FT_CONFIG["lora_r"],
        lora_alpha=FT_CONFIG["lora_alpha"],
        lora_dropout=FT_CONFIG["lora_dropout"],
        target_modules=FT_CONFIG["lora_target_modules"],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


# ═══════════════════════════════════════════════════════════════
# Batch preparation
# ═══════════════════════════════════════════════════════════════

def prepare_ft_batches(df, tokenizer, batch_size, max_seq_len):
    """
    Tokenize binary prompts into batches.
    Uses the same prompt format as SP2 for fair comparison.
    """
    prompts = [build_binary_prompt(r["text"], r["emotion_query"])
               for _, r in df.iterrows()]
    labels  = torch.tensor(df["label"].values, dtype=torch.float32)

    batches = []
    for i in range(0, len(prompts), batch_size):
        enc = tokenizer(prompts[i:i + batch_size], return_tensors="pt",
                        padding=True, truncation=True,
                        max_length=max_seq_len).to(DEVICE)
        batches.append((
            enc.input_ids, enc.attention_mask,
            labels[i:i + batch_size].to(DEVICE),
        ))
    return batches


# ═══════════════════════════════════════════════════════════════
# Forward pass — logit difference (same as SP2)
# ═══════════════════════════════════════════════════════════════

def get_logit_diff(model, input_ids, attention_mask, yes_id, no_id):
    """Get yes − no logit difference at the last token position."""
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    seq_lengths = attention_mask.sum(dim=1) - 1
    batch_idx   = torch.arange(input_ids.size(0), device=input_ids.device)
    logits_yes  = outputs.logits[batch_idx, seq_lengths, yes_id]
    logits_no   = outputs.logits[batch_idx, seq_lengths, no_id]
    return logits_yes - logits_no


# ═══════════════════════════════════════════════════════════════
# Training loop
# ═══════════════════════════════════════════════════════════════

def train_model(model, tokenizer, train_batches, eval_batches,
                yes_id, no_id, lr, n_epochs, warmup_ratio, weight_decay):
    """
    Fine-tune using binary cross-entropy on the yes/no logit difference.
    Same loss signal as SP2 for fair comparison.
    Returns training history dict.
    """
    model.train()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr,
                                   weight_decay=weight_decay)

    total_steps  = len(train_batches) * n_epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps,
                                                 total_steps)

    bce_loss = nn.BCEWithLogitsLoss()

    history = {"train_loss": [], "eval_f1": [], "eval_loss": []}
    best_f1 = -1
    best_epoch = 0

    # Track trainable param names for checkpoint saving
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}

    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0
        n_batches  = 0

        for input_ids, attention_mask, labels in train_batches:
            optimizer.zero_grad()

            with torch.amp.autocast("cuda", dtype=torch.float16):
                logit_diff = get_logit_diff(model, input_ids, attention_mask,
                                             yes_id, no_id)
            loss = bce_loss(logit_diff.float(), labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            n_batches  += 1

        avg_train_loss = epoch_loss / max(n_batches, 1)

        # ── Eval ──
        eval_f1, avg_eval_loss = _eval_epoch(model, eval_batches, yes_id,
                                              no_id, bce_loss)

        history["train_loss"].append(avg_train_loss)
        history["eval_f1"].append(eval_f1)
        history["eval_loss"].append(avg_eval_loss)

        marker = ""
        if eval_f1 > best_f1:
            best_f1 = eval_f1
            best_epoch = epoch + 1
            # Save best checkpoint (only trainable params)
            best_state = {n: v.cpu().clone()
                          for n, v in model.state_dict().items()
                          if n in trainable_names}
            marker = " ★"

        print(f"    Epoch {epoch+1}/{n_epochs}: "
              f"train_loss={avg_train_loss:.4f}  "
              f"eval_loss={avg_eval_loss:.4f}  "
              f"eval_f1={eval_f1:.4f}{marker}")

    # Restore best checkpoint
    if best_f1 > 0 and best_state:
        current = model.state_dict()
        for n, v in best_state.items():
            if n in current:
                current[n] = v.to(current[n].device)
        model.load_state_dict(current, strict=False)
        print(f"    Restored best checkpoint (epoch {best_epoch}, F1={best_f1:.4f})")

    return history


def _eval_epoch(model, eval_batches, yes_id, no_id, bce_loss):
    """Run evaluation and return (macro_f1, avg_loss)."""
    model.eval()
    all_scores, all_labels = [], []
    loss_sum, n_eval = 0, 0

    with torch.no_grad():
        for input_ids, attention_mask, labels in eval_batches:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logit_diff = get_logit_diff(model, input_ids, attention_mask,
                                             yes_id, no_id)
            loss_sum += bce_loss(logit_diff.float(), labels).item()
            n_eval   += 1
            all_scores.append(logit_diff.float().cpu())
            all_labels.append(labels.cpu())

    scores = torch.cat(all_scores).numpy()
    labels = torch.cat(all_labels).numpy()
    _, f1, _ = threshold_sweep(scores, labels)
    return f1, loss_sum / max(n_eval, 1)


def evaluate_model(model, eval_batches, yes_id, no_id):
    """
    Final evaluation. Returns (scores, labels) arrays for threshold_sweep.
    """
    model.eval()
    all_scores, all_labels = [], []

    with torch.no_grad():
        for input_ids, attention_mask, labels in eval_batches:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logit_diff = get_logit_diff(model, input_ids, attention_mask,
                                             yes_id, no_id)
            all_scores.append(logit_diff.float().cpu())
            all_labels.append(labels.cpu())

    return torch.cat(all_scores).numpy(), torch.cat(all_labels).numpy()


# ═══════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════

def plot_comparison(results, baseline_f1, language, model_id, save_path):
    """Bar chart comparing all methods including SP2 baselines."""
    methods = list(results.keys())
    f1_vals = [results[m]["swept_f1"] for m in methods]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(methods))

    colors = []
    for m in methods:
        if "standard" in m.lower():
            colors.append("#3498DB")
        elif "qlora" in m.lower():
            colors.append("#9B59B6")
        elif "lora" in m.lower():
            colors.append("#2ECC71")
        else:
            colors.append("#7F77DD")

    bars = ax.bar(x, f1_vals, color=colors, alpha=0.85)
    ax.axhline(baseline_f1, color="red", linestyle="--", alpha=0.5,
               label=f"Unsteered baseline = {baseline_f1:.4f}")

    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", "\n") for m in methods], fontsize=8)
    ax.set_ylabel("Macro F1 (swept threshold)")
    ax.set_title(f"Fine-Tuning Results — {language}\n{model_slug(model_id)}")
    ax.legend(fontsize=8)

    for bar, val in zip(bars, f1_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_training_curves(all_histories, language, model_id, save_path):
    """Training loss + eval F1 curves for all methods."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    cmap = {"standard_ft": "#3498DB", "lora": "#2ECC71", "qlora": "#9B59B6"}

    for method, hist in all_histories.items():
        c = cmap.get(method, "#7F77DD")
        epochs = range(1, len(hist["train_loss"]) + 1)
        axes[0].plot(epochs, hist["train_loss"], "o-", color=c,
                     label=method, markersize=4)
        axes[1].plot(epochs, hist["eval_f1"], "o-", color=c,
                     label=method, markersize=4)

    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Train Loss")
    axes[0].set_title(f"Training Loss — {model_slug(model_id)}")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Eval Macro F1")
    axes[1].set_title(f"Eval F1 — {model_slug(model_id)}")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

    plt.suptitle(f"Fine-Tuning Training Curves — {language}", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ═══════════════════════════════════════════════════════════════
# Main experiment runner (one model × one language)
# ═══════════════════════════════════════════════════════════════

def run_finetuning(model_id, language, data_config, exp_config, run_id=None):
    """Run all fine-tuning methods for one model × language.

    Args:
        run_id: If set, saves results under a run-specific subdirectory
                (e.g., finetuning/run_01/) for multi-run significance testing.
    """
    ft_dir    = resolve_output_dir(exp_config["output_dir"], model_id,
                                    "finetuning", language)

    if run_id is not None:
        out_dir = ft_dir / f"run_{run_id:02d}"
    else:
        out_dir = ft_dir

    ensure_dir(out_dir)
    plots_dir = ensure_dir(out_dir / "plots")

    print(f"\n{'='*70}")
    print(f"  FINE-TUNING: {model_id} × {language}")
    print(f"  Output: {out_dir}")
    print(f"{'='*70}")

    # ── Load data ──
    # Train: from train split (SP2 also trains on train split)
    train_df, emo_cols = load_train_binary_pairs(
        data_config, max_samples=FT_CONFIG["max_train_samples"])

    # Eval: from eval split (same as SP2 evaluation)
    eval_df, _ = load_binary_pairs(
        data_config, max_samples=FT_CONFIG["max_eval_samples"])

    print(f"  Train pairs: {len(train_df)}, Eval pairs: {len(eval_df)}")
    print(f"  Emotions: {emo_cols}")

    # ── Methods to run ──
    METHODS = {
        "standard_ft": {
            "loader": load_model_for_standard_ft,
            "lr":     FT_CONFIG["lr"],
        },
        "lora": {
            "loader": load_model_for_lora,
            "lr":     FT_CONFIG["lr_lora"],
        },
        "qlora": {
            "loader": load_model_for_qlora,
            "lr":     FT_CONFIG["lr_lora"],
        },
    }

    RESULTS      = {}
    ALL_HISTORIES = {}
    baseline_f1   = None

    for method_name, method_cfg in METHODS.items():
        print(f"\n{'─'*60}")
        print(f"  METHOD: {method_name}")
        print(f"{'─'*60}")

        model = None
        try:
            # Load model
            model, tokenizer = method_cfg["loader"](model_id)
            yes_id, no_id = get_token_ids(tokenizer)

            # Prepare batches
            train_batches = prepare_ft_batches(
                train_df, tokenizer, FT_CONFIG["batch_size"],
                FT_CONFIG["max_seq_len"])
            eval_batches = prepare_ft_batches(
                eval_df, tokenizer, FT_CONFIG["batch_size"],
                FT_CONFIG["max_seq_len"])

            # Compute unsteered baseline (before fine-tuning) — first method only
            if baseline_f1 is None:
                print("  Computing unsteered baseline ...")
                scores_base, labels_base = evaluate_model(
                    model, eval_batches, yes_id, no_id)
                _, baseline_f1, _ = threshold_sweep(scores_base, labels_base)
                print(f"  Unsteered baseline F1 = {baseline_f1:.4f}")

            # Train
            print(f"  Training {method_name} "
                  f"(lr={method_cfg['lr']}, epochs={FT_CONFIG['n_epochs']}) ...")
            history = train_model(
                model, tokenizer, train_batches, eval_batches,
                yes_id, no_id,
                lr=method_cfg["lr"],
                n_epochs=FT_CONFIG["n_epochs"],
                warmup_ratio=FT_CONFIG["warmup_ratio"],
                weight_decay=FT_CONFIG["weight_decay"],
            )

            # Final eval (on best-checkpoint model)
            print(f"  Final evaluation ...")
            scores, labels = evaluate_model(model, eval_batches, yes_id, no_id)
            best_t, best_f1_val, sweep_df = threshold_sweep(scores, labels)

            RESULTS[method_name] = {
                "swept_f1":        float(best_f1_val),
                "threshold":       float(best_t),
                "delta":           float(best_f1_val - baseline_f1),
                "best_epoch_f1":   float(max(history["eval_f1"])),
                "final_train_loss": float(history["train_loss"][-1]),
            }
            ALL_HISTORIES[method_name] = history

            print(f"  ✓ {method_name}: F1={best_f1_val:.4f} "
                  f"(Δ={best_f1_val - baseline_f1:+.4f})")

        except Exception as e:
            print(f"  ✗ ERROR in {method_name}: {e}")
            import traceback; traceback.print_exc()
            RESULTS[method_name] = {
                "swept_f1": 0, "threshold": 0, "delta": 0,
                "error": str(e),
            }

        finally:
            # Free GPU memory
            if model is not None:
                free_model(model)
            gc.collect()
            torch.cuda.empty_cache()

    # ── Print results table ──
    print(f"\n{'='*60}")
    print(f"  RESULTS — {model_slug(model_id)} × {language}")
    print(f"{'='*60}")

    rows = []
    for method, res in RESULTS.items():
        rows.append({
            "Method":    method,
            "F1":        res.get("swept_f1", 0),
            "Threshold": res.get("threshold", 0),
            "Delta":     res.get("swept_f1", 0) - (baseline_f1 or 0),
        })

    results_df = pd.DataFrame(rows)
    print(results_df.to_string(index=False, float_format="%.4f"))
    print(f"\n  Unsteered baseline: {baseline_f1:.4f}")

    # Ranking
    sorted_methods = sorted(RESULTS.items(),
                             key=lambda x: x[1].get("swept_f1", 0), reverse=True)
    print(f"\n  Ranking:")
    for rank, (method, res) in enumerate(sorted_methods, 1):
        print(f"    #{rank} {method:30s}  F1={res.get('swept_f1', 0):.4f}")

    # ── Plots ──
    plot_comparison(RESULTS, baseline_f1 or 0, language, model_id,
                     plots_dir / f"comparison_{language}.png")

    if ALL_HISTORIES:
        plot_training_curves(ALL_HISTORIES, language, model_id,
                              plots_dir / f"training_curves_{language}.png")

    # ── Save results ──
    results_df.to_csv(out_dir / f"comparison_{language}.csv", index=False)
    result_json = {
        "model_id":       model_id,
        "language":       language,
        "baseline_f1":    float(baseline_f1) if baseline_f1 else None,
        "ft_config":      FT_CONFIG,
        "per_method":     RESULTS,
        "histories":      {k: {kk: [float(v) for v in vv]
                                for kk, vv in h.items()}
                           for k, h in ALL_HISTORIES.items()},
    }
    if run_id is not None:
        result_json["run_id"] = run_id
    save_json(result_json, out_dir / f"comparison_{language}.json")

    print(f"\n  Results saved to {out_dir}")
    return RESULTS, baseline_f1


# ═══════════════════════════════════════════════════════════════
# Global summary (all models × all languages)
# ═══════════════════════════════════════════════════════════════

def plot_global_comparison(global_df, save_path):
    """Grouped bar chart: all methods × all model-language combos."""
    fig, ax = plt.subplots(figsize=(14, 6))
    methods_in_data = sorted(global_df["method"].unique())
    n_methods = len(methods_in_data)

    groups = global_df.groupby(["model", "language"], sort=False)
    group_labels = [f"{mod}\n{lang}" for (mod, lang), _ in groups]
    x = np.arange(len(group_labels))
    width = 0.8 / max(n_methods, 1)

    cmap_methods = {
        "standard_ft": "#3498DB", "lora": "#2ECC71", "qlora": "#9B59B6",
    }

    for j, method in enumerate(methods_in_data):
        vals = []
        for (mod, lang), grp in groups:
            row = grp[grp["method"] == method]
            vals.append(row["f1"].values[0] if len(row) > 0 else 0)
        color = cmap_methods.get(method, "#7F77DD")
        offset = j * width - (n_methods - 1) * width / 2
        ax.bar(x + offset, vals, width, label=method, color=color, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(group_labels, fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("Macro F1 (swept threshold)")
    ax.set_title("Fine-Tuning Results — All Models × Languages")
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Fine-tuning experiment (Standard / LoRA / QLoRA)")
    parser.add_argument("--language", default=None,
                        help="Language key (omit for all languages)")
    parser.add_argument("--model", default=None,
                        help="Single model ID (omit for all models)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducibility (use different "
                             "seeds for N-run significance testing)")
    parser.add_argument("--run_id", type=int, default=None,
                        help="Run index (1, 2, ..., N). Results saved under "
                             "finetuning/{lang}/run_XX/")
    args = parser.parse_args()

    # Set seed if provided
    if args.seed is not None:
        set_seed(args.seed)

    hf_login()

    exp_config = load_experiment_config()
    ds_reg     = load_dataset_registry()

    # Resolve languages
    if args.language:
        languages = [args.language]
    else:
        languages = list(ds_reg["languages"].keys())

    # Resolve models
    if args.model:
        models = [args.model]
    else:
        models = exp_config["models"]

    print(f"Models:    {models}")
    print(f"Languages: {languages}")
    print(f"Methods:   standard_ft, lora, qlora")
    if args.seed is not None:
        print(f"Seed:      {args.seed}")
    if args.run_id is not None:
        print(f"Run ID:    {args.run_id}")
    print(f"Config:    {json.dumps(FT_CONFIG, indent=2)}")

    # ── Run all experiments ──
    GLOBAL_ROWS = []

    for model_id in models:
        for language in languages:
            data_config = ds_reg["languages"][language]
            try:
                results, baseline = run_finetuning(
                    model_id, language, data_config, exp_config,
                    run_id=args.run_id)

                for method, res in results.items():
                    GLOBAL_ROWS.append({
                        "model":    model_slug(model_id),
                        "language": language,
                        "method":   method,
                        "f1":       res.get("swept_f1", 0),
                        "baseline": baseline or 0,
                    })
            except Exception as e:
                print(f"\n  GLOBAL ERROR: {model_id} × {language}: {e}")
                import traceback; traceback.print_exc()
                continue

            # Clear HF cache between model loads to save disk
            clear_hf_cache()

    # ── Global summary ──
    if GLOBAL_ROWS:
        print(f"\n{'#'*70}")
        print(f"#  GLOBAL SUMMARY")
        print(f"{'#'*70}")

        global_df = pd.DataFrame(GLOBAL_ROWS)
        pivot = global_df.pivot_table(index=["model", "language"],
                                       columns="method", values="f1")
        print(pivot.to_string(float_format="%.4f"))

        # Save
        summary_dir = ensure_dir(
            Path(exp_config["output_dir"]) / "finetuning_summary")
        global_df.to_csv(summary_dir / "global_comparison.csv", index=False)
        pivot.to_csv(summary_dir / "pivot_comparison.csv")

        plot_global_comparison(global_df,
                                summary_dir / "global_comparison.png")

        print(f"\n  Global summary saved to {summary_dir}")

    print("\n\nAll fine-tuning experiments complete.")


if __name__ == "__main__":
    main()
