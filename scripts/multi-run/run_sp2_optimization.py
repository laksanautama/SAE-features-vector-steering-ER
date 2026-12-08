#!/usr/bin/env python3
"""
SP-2 Coefficient Optimisation
===============================
Learns steering coefficients α via gradient-based optimization.
Uses emotion-conditioned 2D alpha (n_emo_at_layer, n_cand) per layer.

Usage:
    python scripts/run_sp2_optimization.py --language indonesia
    python scripts/run_sp2_optimization.py --language indonesia --seed 49 --run_id 1
    python scripts/run_sp2_optimization.py                       # all languages
"""

import argparse
import gc
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from pathlib import Path
from sklearn.metrics import f1_score

import sys; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (load_experiment_config, load_dataset_registry, get_model_config,
                         get_width_config, get_sae_id, model_slug, resolve_output_dir,
                         resolve_layers, get_layer_emotion_map, hf_login)
from src.data import load_emotion_dataset, load_binary_pairs
from src.model import load_model_and_tokenizer, free_model, get_token_ids, DEVICE, clear_hf_cache
from src.sae import load_pretrained_sae_decoder, load_candidates
from src.steering import MultiLayerSteeringContext
from src.evaluation import threshold_sweep
from src.prompt import build_binary_prompt
from src.utils import (save_json, ensure_dir, plot_training_curves,
                        plot_threshold_sweep, plot_score_distributions)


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


def prepare_batches(df, tokenizer, emotion_to_idx, unique_layers, emo_to_layer,
                    batch_size, max_seq_len):
    prompts = [build_binary_prompt(r["text"], r["emotion_query"]) for _, r in df.iterrows()]
    labels = torch.tensor(df["label"].values, dtype=torch.float32)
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


def forward_steered(ids, mask, model, alpha_dict, V_dict, unique_layers,
                    layer_emotion_map, emotion_to_idx, n_layers,
                    yes_id, no_id, emo_ids):
    with MultiLayerSteeringContext(model, alpha_dict, V_dict, unique_layers,
                                    layer_emotion_map, emotion_to_idx, n_layers,
                                    emo_ids=emo_ids):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(input_ids=ids, attention_mask=mask)
    sl = mask.sum(dim=1) - 1
    bi = torch.arange(ids.size(0), device=ids.device)
    return (out.logits[bi, sl, yes_id] - out.logits[bi, sl, no_id]).float()


def train_sp2(model, V_CAND, INDICES, train_batches, eval_batches, unique_layers,
              layer_emotion_map, emotion_to_idx, n_layers, yes_id, no_id, config):
    # Find the device each hooked layer lives on (matters for multi-GPU)
    def _hook_target_device(model, layer_j, n_layers):
        nxt = layer_j + 1
        target = (model.model.layers[nxt] if nxt < n_layers
                  else model.model.norm)
        # Get device from the first parameter of the hook target module
        try:
            return next(target.parameters()).device
        except StopIteration:
            return DEVICE

    # Build alpha: 2D (n_emo_at_layer, n_cand) — emotion-conditioned
    # Pin each alpha+V to the device where its hook target lives,
    # so .to(dev) inside the hook is a no-op and avoids cross-GPU transfers.
    alpha_dict = {}
    V_dict = {}
    for ul_idx, layer in enumerate(unique_layers):
        target_dev = _hook_target_device(model, layer, n_layers)
        n_emo = len(layer_emotion_map[layer])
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

    lam = config["lambda_l1"]
    epochs = config["n_epochs"]
    pat = config.get("patience", 10)
    tau = config.get("tau", 0.01)

    history = {"train_loss": [], "eval_loss": [], "alpha_nnz": [], "alpha_l1": []}
    best_loss = float("inf")
    best_alpha = {k: v.detach().cpu().clone() for k, v in alpha_dict.items()}
    best_ep = 0
    no_imp = 0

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
            best_loss = el
            best_alpha = {k: v.detach().cpu().clone() for k, v in alpha_dict.items()}
            best_ep = ep + 1
            no_imp = 0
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


def run_sp2(model_id, width, language, data_config, exp_config, mode, cand_method,
            seed, run_id):
    ds_reg = load_dataset_registry()
    sp2_cfg = ds_reg.get("sp2", {})
    config = {**sp2_cfg}

    base_dir = resolve_output_dir(exp_config["output_dir"], model_id, width, language)
    emotion_classes = data_config["emotion_classes"]
    emotion_to_idx = {e: i for i, e in enumerate(emotion_classes)}

    # Resolve layers — single-layer gets all emotions at one layer
    unique_layers, lem, emo_to_layer = resolve_layers(model_id, mode, language=language)
    if mode == "single":
        model_cfg = get_model_config(model_id, language=language)
        dl = model_cfg.get("default_layer", 0)
        unique_layers = [dl]
        emo_to_layer = {e: dl for e in emotion_classes}
        lem = {dl: emotion_classes}

    # Output dir — append run_XX/ when multi-run
    mode_tag = "multilayer" if mode == "multi" else f"layer{unique_layers[0]}"
    sp2_base = base_dir / cand_method / f"sp2_{mode_tag}"
    if run_id is not None:
        sp2_dir = ensure_dir(sp2_base / f"run_{run_id:02d}")
    else:
        sp2_dir = ensure_dir(sp2_base)
    plots_dir = ensure_dir(sp2_dir / "plots")

    # Candidate paths
    if cand_method == "classifier-based":
        sp1_subdir = "classifier-based/sp1_classifier"
    else:
        sp1_subdir = "semantic-based/sp1_semantic"
    sp1_paths = {l: base_dir / sp1_subdir / f"layer_{l}" / "f_cand.json" for l in unique_layers}

    print(f"\n{'='*60}")
    print(f"  SP-2: {model_id} / {width} / {mode} / {cand_method}")
    print(f"  Language: {language}")
    print(f"  Layers: {unique_layers}")
    print(f"  Seed: {seed}")
    if run_id is not None:
        print(f"  Run ID: {run_id}")
    print(f"  Output: {sp2_dir}")
    print(f"{'='*60}")

    for l, p in sp1_paths.items():
        if not p.exists():
            print(f"  SKIPPED: candidates missing at {p}")
            return None

    CANDS = {}
    INDICES = {}
    for layer in unique_layers:
        cands = load_candidates(sp1_paths[layer])
        CANDS[layer] = cands
        INDICES[layer] = [f["index"] for f in cands]
        print(f"  Layer {layer:>2}: {len(cands)} candidates")

    model, tokenizer = load_model_and_tokenizer(model_id)
    n_layers = model.config.num_hidden_layers
    yes_id, no_id = get_token_ids(tokenizer)

    V_CAND = {}
    for layer in unique_layers:
        V_CAND[layer] = load_pretrained_sae_decoder(
            model_id, width, layer, language=language, indices=INDICES[layer])

    # Load data — train from TRAIN split, eval from EVAL split
    # Request more data than needed so seed-based subsampling
    # produces different subsets across runs
    max_train = config.get("max_train_samples", 500)
    train_df_full, _ = load_binary_pairs(data_config, max_samples=max_train * 3,
                                          split_name="train")
    eval_df, _ = load_binary_pairs(data_config, config.get("max_eval_samples", 100))

    # Seed-controlled subsampling for multi-run variance
    rng = np.random.RandomState(seed)
    if len(train_df_full) > max_train:
        idx = rng.permutation(len(train_df_full))[:max_train]
        train_df = train_df_full.iloc[idx].reset_index(drop=True)
    else:
        # Shuffle even if no subsampling (affects batch composition)
        train_df = train_df_full.sample(frac=1, random_state=seed).reset_index(drop=True)
    print(f"  Training pairs: {len(train_df)} (from {len(train_df_full)} available)")

    train_batches = prepare_batches(
        train_df, tokenizer, emotion_to_idx, unique_layers, emo_to_layer,
        config.get("batch_size", 4), config.get("max_seq_len", 128))
    eval_batches = prepare_batches(
        eval_df, tokenizer, emotion_to_idx, unique_layers, emo_to_layer,
        config.get("batch_size", 4), config.get("max_seq_len", 128))

    print(f"  Train: {len(train_batches)} batches, Eval: {len(eval_batches)} batches")

    # Train — passes lem (layer_emotion_map) and emotion_to_idx
    alpha_star, V_dict, train_history = train_sp2(
        model, V_CAND, INDICES, train_batches, eval_batches,
        unique_layers, lem, emotion_to_idx, n_layers, yes_id, no_id, config)

    # Evaluate
    print("\n  Collecting scores ...")
    all_su, all_ss, all_lb = [], [], []
    with torch.no_grad():
        alpha_dev = {k: v.to(DEVICE) for k, v in alpha_star.items()}
        for ids, mask, labels, emo_ids, layer_ids in eval_batches:
            all_su.append(forward_unsteered(ids, mask, model, yes_id, no_id).cpu())
            all_ss.append(forward_steered(ids, mask, model, alpha_dev, V_dict,
                                          unique_layers, lem, emotion_to_idx,
                                          n_layers, yes_id, no_id, emo_ids).cpu())
            all_lb.append(labels.cpu())

    all_su = torch.cat(all_su).numpy()
    all_ss = torch.cat(all_ss).numpy()
    all_lb = torch.cat(all_lb).numpy()

    bts, f1s, sweep_s = threshold_sweep(all_ss, all_lb)
    btu, f1u, sweep_u = threshold_sweep(all_su, all_lb)

    print(f"\n  Steered:   t={bts:+.1f}  F1={f1s:.4f}")
    print(f"  Unsteered: t={btu:+.1f}  F1={f1u:.4f}")
    print(f"  Delta:     {f1s - f1u:+.4f}")

    # Save
    alpha_ser = {str(l): alpha_star[i].tolist() for i, l in enumerate(unique_layers)}
    save_dict = {
        "mode": mode, "cand_method": cand_method,
        "alpha_per_layer": alpha_ser,
        "indices_per_layer": {str(l): INDICES[l] for l in unique_layers},
        "layer_emotion_map": {str(l): lem[l] for l in unique_layers} if lem else {},
        "unique_layers": unique_layers, "emotion_classes": emotion_classes,
        "tau": config.get("tau", 0.01), "lambda_l1": config["lambda_l1"],
        "lr": config["lr"], "n_epochs": config["n_epochs"],
        "model_id": model_id, "width": width, "language": language,
        "seed": seed, "run_id": run_id,
        "steered_f1": float(f1s), "unsteered_f1": float(f1u),
        "best_thresh_steered": float(bts), "best_thresh_unsteered": float(btu),
        "n_train_pairs": len(train_df),
        "n_eval_pairs": len(eval_df),
    }
    save_json(save_dict, sp2_dir / "alpha_star.json")
    save_json(train_history, sp2_dir / "train_history.json")

    # Plots
    plot_training_curves(train_history, plots_dir / "training_curves.png",
                         title_prefix=f"{model_slug(model_id)}/{width}/{mode} ")
    plot_threshold_sweep({"Steered": sweep_s, "Unsteered": sweep_u}, all_lb,
                          plots_dir / "threshold_sweep.png")
    plot_score_distributions({"Steered": all_ss, "Unsteered": all_su}, all_lb,
                              plots_dir / "score_distributions.png")

    # ── Free all GPU tensors, model, tokenizer ──
    free_model(model, tokenizer)
    del model, tokenizer
    del V_CAND, alpha_star, alpha_dev, V_dict
    del train_batches, eval_batches, train_df, train_df_full, eval_df
    del all_su, all_ss, all_lb
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"\n  Saved to {sp2_dir}")
    return save_dict


def main():
    parser = argparse.ArgumentParser(
        description="Run SP-2 coefficient optimisation",
        epilog="Examples:\n"
               "  python scripts/run_sp2_optimization.py --language indonesia\n"
               "  python scripts/run_sp2_optimization.py --language indonesia "
               "--seed 49 --run_id 1\n"
               "  python scripts/run_sp2_optimization.py  "
               "                        # all languages\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--language", default=None,
                        help="Language key from datasets.yaml "
                             "(omit to run all languages)")
    parser.add_argument("--model", default=None,
                        help="Run only this model (e.g., google/gemma-2-2b)")
    parser.add_argument("--width", default=None,
                        help="Run only this width (e.g., 16k)")
    parser.add_argument("--mode", default=None, choices=["single", "multi"],
                        help="Run only this layer mode")
    parser.add_argument("--cand_method", default=None,
                        choices=["semantic-based", "classifier-based"],
                        help="Run only this candidate method")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (controls data subsampling & "
                             "optimizer init)")
    parser.add_argument("--run_id", type=int, default=None,
                        help="Run ID for multi-run significance testing "
                             "(saves to run_XX/ subdirectory)")
    args = parser.parse_args()

    set_seed(args.seed)

    exp_config = load_experiment_config()
    ds_reg = load_dataset_registry()

    hf_login()

    if args.language:
        languages = [args.language]
    else:
        languages = list(ds_reg["languages"].keys())
        print(f"  Running all languages: {languages}")

    for language in languages:
        data_config = ds_reg["languages"][language]
        models = [args.model] if args.model else exp_config["models"]

        for model_id in models:
            all_widths = exp_config.get("model_widths", {}).get(model_id, ["16k"])
            widths = [args.width] if args.width else all_widths
            all_modes = exp_config.get("layer_modes", ["single", "multi"])
            modes = [args.mode] if args.mode else all_modes
            all_methods = exp_config.get("candidate_methods", ["semantic-based"])
            methods = [args.cand_method] if args.cand_method else all_methods

            for width in widths:
                for mode in modes:
                    for cand_method in methods:
                        try:
                            run_sp2(model_id, width, language,
                                    data_config, exp_config, mode, cand_method,
                                    args.seed, args.run_id)
                        except Exception as e:
                            print(f"\n  ERROR: {model_id}/{width}/{mode}/{cand_method}: {e}")
                            import traceback; traceback.print_exc()
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            continue

            # ── Clear HF cache after all widths/modes/methods for this model ──
            clear_hf_cache()
            print(f"  Cache cleared after model: {model_id}")

    print("\n\nAll SP-2 experiments complete.")


if __name__ == "__main__":
    main()
