#!/usr/bin/env python3
"""
Inference-Time Intervention (ITI) Comparison
==============================================
Implements ITI (Li et al., 2023) adapted for per-emotion binary
classification on the BRIGHTER dataset.

For each emotion:
  1. Build candidate prompt+answer sequences (Yes / No) with correctness
     labels derived from ground-truth emotion annotations.
  2. Extract per-head activations at the input of ``o_proj`` (attention
     output projection) for every layer — one unpadded sequence at a time,
     stored in a disk-backed memmap.
  3. Fit one logistic-regression probe per attention head; select the
     global top-K heads by validation accuracy.
  4. Compute mean-difference steering directions and population-std scales
     for the selected heads.
  5. Sweep coefficient α, evaluate with the same logit-diff →
     threshold_sweep → macro-F1 pipeline used by SP-2 and CAA.

Hyperparameters kept from the original paper unless noted:
  K = 48, direction = mean-difference, probe = logistic regression,
  scale = population std, 80/20 source-text-level split.

Usage:
    python scripts/run_iti_comparison.py --language indonesia
    python scripts/run_iti_comparison.py --language indonesia --seed 49 --run_id 1
"""

import argparse
import gc
import json
import random
import warnings
import numpy as np
import pandas as pd
import torch
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm

warnings.filterwarnings("ignore")

import sys; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (load_experiment_config, load_dataset_registry,
                         get_model_config, model_slug)
from src.data import load_emotion_dataset, load_binary_pairs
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
# Core ITI utilities (adapted from Li et al., 2023)
# ═══════════════════════════════════════════════════════════════════

@dataclass
class ITI:
    """Fitted ITI object: selected heads, unit directions, scales."""
    heads: np.ndarray       # [K, 2]  — (layer, head) indices
    directions: np.ndarray  # [K, D]  — unit steering vectors
    scales: np.ndarray      # [K]     — population projected std
    accuracies: np.ndarray  # [L, H]  — full probe accuracy matrix
    shape: tuple            # (L, H, D)

    def save(self, path):
        np.savez_compressed(path, heads=self.heads,
                            directions=self.directions, scales=self.scales,
                            accuracies=self.accuracies, shape=self.shape)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(f['heads'], f['directions'], f['scales'],
                       f['accuracies'], tuple(f['shape']))


def projections(model):
    """Return o_proj modules for all transformer layers."""
    return [layer.self_attn.o_proj for layer in model.model.layers]


def head_shape(model):
    """Return (n_layers, n_attention_heads, head_dim)."""
    p = projections(model)
    h = model.config.num_attention_heads
    d = p[0].in_features // h
    return len(p), h, d


@torch.inference_mode()
def extract_activations(model, token_ids_list, path):
    """
    Extract per-head activations at the input of o_proj for each sequence.

    Processes one unpadded sequence at a time (memory-safe).
    Returns a disk-backed memmap of shape [N, L, H, D] in float32.
    """
    l, h, d = head_shape(model)
    bank = np.lib.format.open_memmap(
        str(path), mode='w+', dtype=np.float32,
        shape=(len(token_ids_list), l, h, d))

    states = {}

    def capture(layer_idx):
        def hook(module, args):
            # args[0] shape: (1, seq_len, num_heads * head_dim)
            states[layer_idx] = (args[0][0, -1]
                                 .detach().float().cpu()
                                 .reshape(h, d).numpy())
        return hook

    handles = [m.register_forward_pre_hook(capture(i))
               for i, m in enumerate(projections(model))]
    try:
        for idx, ids in enumerate(tqdm(token_ids_list, desc='    Extracting',
                                       leave=False)):
            states.clear()
            model.model(
                input_ids=torch.tensor([ids], device=DEVICE),
                use_cache=False)
            if len(states) != l:
                raise RuntimeError(
                    f'Expected {l} layers, got {len(states)} hook captures')
            bank[idx] = np.stack([states[j] for j in range(l)])
        bank.flush()
    finally:
        for handle in handles:
            handle.remove()
    return bank


def fit_iti(bank, labels, train, val, k=48, seed=42, direction='mean'):
    """
    Fit one logistic-regression probe per attention head, select top-K by
    validation accuracy, compute mean-difference directions and population
    projected standard deviations.

    Parameters
    ----------
    bank : ndarray [N, L, H, D]
    labels : ndarray [N]  binary correctness labels
    train, val : ndarray  candidate indices (split by source text)
    k : int  number of heads to select
    seed : int
    direction : 'mean' | 'probe'

    Returns
    -------
    ITI
    """
    labels = np.asarray(labels)
    train, val = np.asarray(train), np.asarray(val)
    _, l, h, d = bank.shape
    k = min(k, l * h)

    acc = np.empty((l, h))
    weights = np.empty((l, h, d))

    for i in range(l):
        for j in range(h):
            clf = LogisticRegression(random_state=seed, max_iter=1000)
            clf.fit(bank[train, i, j, :], labels[train])
            acc[i, j] = clf.score(bank[val, i, j, :], labels[val])
            weights[i, j] = clf.coef_[0]

    # Select top-K heads by accuracy (descending)
    heads = np.array(
        [divmod(int(idx), h)
         for idx in np.argsort(acc.ravel())[::-1][:k]])

    dev = np.concatenate((train, val))
    dirs, scales = [], []
    for i, j in heads:
        x = bank[dev, i, j, :]
        if direction == 'mean':
            v = x[labels[dev] == 1].mean(0) - x[labels[dev] == 0].mean(0)
        elif direction == 'probe':
            v = weights[i, j]
        else:
            raise ValueError(f'Unknown direction: {direction}')
        norm = np.linalg.norm(v)
        if not np.isfinite(norm) or norm == 0:
            # Degenerate — zero out via scale
            v = np.zeros_like(v); v[0] = 1.0; norm = 1.0
        v = v / norm
        dirs.append(v)
        scales.append(np.std(x @ v, ddof=0))

    return ITI(heads, np.array(dirs), np.array(scales), acc, (l, h, d))


# ═══════════════════════════════════════════════════════════════════
# Padded-batch ITI intervention
# ═══════════════════════════════════════════════════════════════════

class ITIIntervention:
    """
    Context manager that registers o_proj pre-hooks to add
    ``α · σ · direction`` at each sample's actual last-token position.

    Usage::

        with ITIIntervention(model, iti, alpha) as ctx:
            ctx.seq_lens = attention_mask.sum(1) - 1  # before each batch
            out = model(input_ids=..., attention_mask=...)
    """

    def __init__(self, model, iti, alpha):
        self.model = model
        self.iti = iti
        self.alpha = alpha
        self.seq_lens = None   # set before each forward pass
        self.handles = []
        self._deltas = {}

        l, h, d = iti.shape
        for (i, j), v, s in zip(iti.heads, iti.directions, iti.scales):
            if i not in self._deltas:
                self._deltas[i] = np.zeros(h * d, dtype=np.float32)
            self._deltas[i][j * d:(j + 1) * d] = alpha * s * v

    def __enter__(self):
        if self.alpha == 0:
            return self
        for i, m in enumerate(projections(self.model)):
            if i in self._deltas and np.any(self._deltas[i]):
                self.handles.append(
                    m.register_forward_pre_hook(
                        self._make_hook(self._deltas[i])))
        return self

    def __exit__(self, *args):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _make_hook(self, vec):
        ctx = self

        def hook(module, args):
            x = args[0]
            out = x.clone()
            add = torch.as_tensor(vec, device=x.device, dtype=x.dtype)
            if ctx.seq_lens is not None:
                sl = torch.as_tensor(ctx.seq_lens, device=x.device)
                bi = torch.arange(x.size(0), device=x.device)
                out[bi, sl, :] += add.unsqueeze(0)
            else:
                out[:, -1, :] += add
            return (out, *args[1:])

        return hook


# ═══════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════
ITI_CONFIG = {
    "max_train_samples": 200,       # texts for probe fitting
    "max_eval_samples":  100,       # per-emotion eval cap (same as SP-2)
    "max_seq_len":       128,       # same as SP-2
    "batch_size":        8,
    "k":                 48,        # top-K attention heads (original default)
    "probe_val_ratio":   0.2,       # 80 / 20 split (original paper)
    "direction":         "mean",    # mean-difference (original default)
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
# Candidate construction for per-emotion probing
# ═══════════════════════════════════════════════════════════════════

def build_candidates(texts, emotion, gt_labels, tokenizer):
    """
    Build candidate token sequences for ITI activation extraction.

    For each text, creates a *Yes* and a *No* candidate (prompt + answer).
    Correctness label: ``(answer == "Yes") == (gt_label == 1)``.

    Returns
    -------
    token_ids : list of lists  — unpadded token-ID sequences
    correctness : ndarray [2*N]
    groups : ndarray [2*N]  — source-text index for train/val splitting
    """
    all_ids = []
    correctness = []
    groups = []

    for i, (text, gt) in enumerate(zip(texts, gt_labels)):
        base = build_binary_prompt(text, emotion)
        for answer in ["Yes", "No"]:
            full = base + " " + answer
            ids = tokenizer(full, add_special_tokens=True).input_ids
            all_ids.append(ids)
            correctness.append(int((answer == "Yes") == (gt == 1)))
            groups.append(i)

    return all_ids, np.array(correctness), np.array(groups)


# ═══════════════════════════════════════════════════════════════════
# Evaluation (logit-diff pipeline)
# ═══════════════════════════════════════════════════════════════════

def evaluate_with_iti(model, tokenizer, eval_df, iti_per_emotion,
                      alpha, yes_id, no_id, config):
    """
    Run ITI-steered inference, grouped by emotion.
    Returns (scores, labels) in eval_df order.
    """
    # Group by emotion
    emotion_groups = {}
    for idx, row in eval_df.iterrows():
        emo = row["emotion_query"]
        if emo not in emotion_groups:
            emotion_groups[emo] = {"rows": [], "orig_idx": []}
        emotion_groups[emo]["rows"].append(row)
        emotion_groups[emo]["orig_idx"].append(idx)

    scores_map, labels_map = {}, {}

    for emo, group in emotion_groups.items():
        if emo not in iti_per_emotion:
            continue

        iti = iti_per_emotion[emo]
        rows = group["rows"]
        orig_indices = group["orig_idx"]

        prompts = [build_binary_prompt(r["text"], r["emotion_query"])
                   for r in rows]
        labels = [r["label"] for r in rows]

        with ITIIntervention(model, iti, alpha) as ctx:
            for j in range(0, len(prompts), config["batch_size"]):
                bp = prompts[j:j + config["batch_size"]]
                bl = labels[j:j + config["batch_size"]]
                bi_idx = orig_indices[j:j + config["batch_size"]]

                enc = tokenizer(bp, return_tensors="pt", padding=True,
                                truncation=True,
                                max_length=config["max_seq_len"]).to(DEVICE)

                # Tell hooks where each sample's last token is
                ctx.seq_lens = (enc.attention_mask.sum(dim=1) - 1).tolist()

                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        out = model(input_ids=enc.input_ids,
                                    attention_mask=enc.attention_mask)

                seq_lens = enc.attention_mask.sum(dim=1) - 1
                bidx = torch.arange(len(bp), device=DEVICE)
                logit_diff = (out.logits[bidx, seq_lens, yes_id] -
                              out.logits[bidx, seq_lens, no_id]).float().cpu()

                for oi, ld, lb in zip(bi_idx, logit_diff, bl):
                    scores_map[oi] = ld.item()
                    labels_map[oi] = lb

                del enc, out
        torch.cuda.empty_cache()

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

def run_iti(model_id, language, data_config, exp_config, seed, run_id):
    """Run per-emotion ITI comparison for one model and language."""
    config = {**ITI_CONFIG}
    output_dir = Path(exp_config["output_dir"])
    slug = model_slug(model_id)

    # Output path
    if run_id is not None:
        iti_dir = ensure_dir(output_dir / slug / "iti" / language
                             / f"run_{run_id:02d}")
    else:
        iti_dir = ensure_dir(output_dir / slug / "iti" / language)

    emotion_classes = data_config["emotion_classes"]
    text_col = data_config["text_column"]

    print(f"\n{'='*60}")
    print(f"  ITI: {model_id}")
    print(f"  Language: {language}")
    print(f"  K: {config['k']}")
    print(f"  Direction: {config['direction']}")
    print(f"  Seed: {seed}")
    if run_id is not None:
        print(f"  Run ID: {run_id}")
    print(f"  α range: {config['alpha_range']}")
    print(f"  Output: {iti_dir}")
    print(f"{'='*60}")

    # ── Load model ─────────────────────────────────────────────
    hf_login()
    model, tokenizer = load_model_and_tokenizer(model_id)
    yes_id, no_id = get_token_ids(tokenizer)
    L, H, D = head_shape(model)
    print(f"  Head geometry: L={L}, H={H}, D={D}  "
          f"(total heads: {L * H})")

    # ── Load training data ─────────────────────────────────────
    train_df, _ = load_emotion_dataset(data_config)

    # Subsample (seed-controlled → multi-run variance)
    rng = np.random.RandomState(seed)
    if len(train_df) > config["max_train_samples"]:
        idx = rng.permutation(len(train_df))[:config["max_train_samples"]]
        train_df = train_df.iloc[idx].reset_index(drop=True)
    n_texts = len(train_df)
    train_texts = train_df[text_col].tolist()
    print(f"  Training texts: {n_texts}")

    # ── Fit per-emotion ITI ────────────────────────────────────
    print(f"\n  Fitting per-emotion ITI probes ...")
    iti_per_emotion = {}
    head_summary = {}

    for emo in emotion_classes:
        gt_labels = train_df[emo].values
        print(f"\n  ── {emo} (pos={int(gt_labels.sum())}, "
              f"neg={int((gt_labels == 0).sum())}) ──")

        # Build candidate sequences
        token_ids, correctness, groups = build_candidates(
            train_texts, emo, gt_labels, tokenizer)
        print(f"    Candidates: {len(token_ids)} "
              f"(correct={int(correctness.sum())}, "
              f"incorrect={int((correctness == 0).sum())})")

        # Extract activations to temp memmap
        tmp_path = iti_dir / f"_tmp_activations_{emo}.npy"
        bank = extract_activations(model, token_ids, tmp_path)

        # Train / val split by source text (80 / 20)
        n_train = int((1 - config["probe_val_ratio"]) * n_texts)
        train_groups = rng.choice(n_texts, n_train, replace=False)
        val_groups = np.setdiff1d(np.arange(n_texts), train_groups)
        train_idx = np.flatnonzero(np.isin(groups, train_groups))
        val_idx = np.flatnonzero(np.isin(groups, val_groups))

        # Fit
        iti = fit_iti(bank, correctness, train_idx, val_idx,
                      k=config["k"], seed=seed,
                      direction=config["direction"])
        iti_per_emotion[emo] = iti

        # Save fitted ITI
        iti.save(str(iti_dir / f"iti_{emo}.npz"))

        # Summary
        selected_layers = sorted(set(iti.heads[:, 0].tolist()))
        top_acc = iti.accuracies.max()
        head_summary[emo] = {
            "n_selected_heads": len(iti.heads),
            "selected_layers": selected_layers,
            "top_probe_accuracy": float(top_acc),
            "mean_scale": float(iti.scales.mean()),
        }
        print(f"    Top probe accuracy: {top_acc:.4f}")
        print(f"    Selected layers: {selected_layers}")

        # Clean up activation bank
        del bank
        tmp_path.unlink(missing_ok=True)
        gc.collect()
        torch.cuda.empty_cache()

    # ── Load eval data ─────────────────────────────────────────
    eval_df, _ = load_binary_pairs(data_config,
                                    config["max_eval_samples"])
    print(f"\n  Eval samples: {len(eval_df)}")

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
        scores_s, labels_s = evaluate_with_iti(
            model, tokenizer, eval_df, iti_per_emotion,
            alpha, yes_id, no_id, config)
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
        "method": "iti",
        "model_id": model_id,
        "language": language,
        "seed": seed,
        "run_id": run_id,
        "head_geometry": {"L": L, "H": H, "D": D},
        "best_alpha": best_alpha,
        "steered_f1": float(best_f1),
        "best_thresh_steered": float(best_thresh),
        "unsteered_f1": float(f1_u),
        "best_thresh_unsteered": float(bt_u),
        "alpha_sweep": alpha_results,
        "per_emotion_heads": head_summary,
        "config": config,
        "emotion_classes": emotion_classes,
        "n_train_texts": n_texts,
        "n_eval_samples": len(eval_df),
    }
    save_json(results, iti_dir / "iti_results.json")

    # ── Clean up ───────────────────────────────────────────────
    free_model(model)
    clear_hf_cache()

    print(f"  Saved to {iti_dir}")
    return results


# ═══════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Run ITI (Li et al., 2023) comparison")
    parser.add_argument("--language", default=None,
                        help="Language key from datasets.yaml "
                             "(omit to run all languages)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (controls text subsampling & "
                             "train/val split)")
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
                run_iti(model_id, language, data_config, exp_config,
                        args.seed, args.run_id)
            except Exception as e:
                print(f"\n  ERROR: {model_id}/{language}: {e}")
                import traceback; traceback.print_exc()
                continue

    print("\n\nAll ITI experiments complete.")


if __name__ == "__main__":
    main()