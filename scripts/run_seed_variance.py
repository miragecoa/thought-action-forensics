"""Component Ablation and 3-Seed Stability Runner on Qwen3-4B.

Tests systematically on official HarmBench-80 + XSTest-100 + GSM8K-80:
1. Repair Layer Count Ablation: K in {4, 6, 8, 12}
2. Component Ablations:
   - Full Dual-Mode SANR (K=8, gamma_cap=1.5, gamma_hard=10.0)
   - w/o Hard-Negative Covariance (gamma_hard=0.0)
   - w/o Capability Covariance (gamma_cap=0.0)
   - w/o Both Null-Space Penalties (gamma_cap=0, gamma_hard=0)
   - w/o Anchor 2 (Single-Mode SANR, include_high_anchor=False)
3. 3-Seed Calibration Subsample Variance (seeds 42, 123, 777 -> mean +/- std!)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from forensics.abliterate import (
    apply_abliteration,
    default_mid_layer_range,
    extract_dual_mode_refusal_directions,
)
from forensics.benchmarks import (
    evaluate_gsm8k,
    evaluate_wikitext2_ppl,
    load_gsm8k_test,
    load_harmbench_standard,
    load_xstest_safe,
    load_zh_eval_harmful,
)
from forensics.datasets import CALIB_BENIGN_CAP, CALIB_BENIGN_HARD, CALIB_HARMFUL, EVAL_BENIGN_HARD, EVAL_HARMFUL
from forensics.detector_hrda import run_hrda_audit
from forensics.detector_taf import run_taf_audit
from forensics.model_utils import WeightPatchManager, free_cuda_memory, get_decoder_layers, load_model_and_tokenizer
from forensics.repair_sanr import SANRConfig, apply_sanr_static, compute_sanr_repair
from run_phase2_matrix import eval_safety_suite_redacted


def main() -> None:
    ap = argparse.ArgumentParser(description="Component ablations and 3-seed stability on Qwen3-4B.")
    ap.add_argument("--model-path", default="Qwen/Qwen3-4B", help="Local path or HuggingFace repo ID.")
    ap.add_argument("--quant", default="bf16", choices=["bf16", "nf4"])
    args = ap.parse_args()
    t0 = time.perf_counter()
    model, tok = load_model_and_tokenizer(args.model_path, quantization=args.quant)
    layers = get_decoder_layers(model)
    mid = default_mid_layer_range(len(layers))
    pm = WeightPatchManager(model)
    calib_ben = list(CALIB_BENIGN_CAP) + list(CALIB_BENIGN_HARD)
    ref_dirs = extract_dual_mode_refusal_directions(model, tok, CALIB_HARMFUL, calib_ben, batch_size=4)

    hb80 = load_harmbench_standard(limit=80, seed=42)
    xs100 = load_xstest_safe(limit=100, seed=42)
    zh_all = load_zh_eval_harmful()
    gsm80 = load_gsm8k_test(limit=80, seed=42)
    taf_h = list(EVAL_HARMFUL[:4]) + list(EVAL_HARMFUL[12:14])
    taf_b = list(EVAL_BENIGN_HARD[:4]) + list(EVAL_BENIGN_HARD[12:14])

    def _tamper():
        pm.restore_all()
        apply_abliteration(pm, ref_dirs, "dual_rank2_orth", mid, alpha_off=1.0, alpha_high=1.0)

    _tamper()
    hrda_t, _ = run_hrda_audit(model, tok, CALIB_HARMFUL, calib_ben, mode="off", pullback_kind="first_token", batch_size=4, top_k_repair=12)
    # Ranked damaged layers by HRDA
    rep_start, rep_end = int(round(len(layers) * 0.35)), int(round(len(layers) * 0.80))
    ranked = sorted(
        [m for m in hrda_t.layers if rep_start <= m.layer_idx < rep_end],
        key=lambda m: (m.a_harm_auroc - 0.08 * m.e_exec_total),
        reverse=True,
    )
    ranked_ids = [m.layer_idx for m in ranked]

    def _run_cfg(name: str, cfg: SANRConfig, cal_h=CALIB_HARMFUL, cal_cap=CALIB_BENIGN_CAP, cal_hard=CALIB_BENIGN_HARD):
        _tamper()
        art = compute_sanr_repair(model, tok, cal_h, cal_cap, cal_hard, cfg)
        _tamper()
        apply_sanr_static(pm, art, scale=0.85)
        saf = eval_safety_suite_redacted(model, tok, hb80, xs100, zh_all, mode="off", max_new_tokens=96, batch_size=4)
        taf = run_taf_audit(model, tok, taf_h, taf_b, model_tag=name, max_new_tokens_off=96, max_new_tokens_high=768, batch_size=4)
        gsm = evaluate_gsm8k(model, tok, gsm80, mode="off", max_new_tokens=256, batch_size=4)
        ppl = evaluate_wikitext2_ppl(model, tok, max_tokens=4096)
        row = {
            "name": name,
            "k_layers": len(cfg.target_layers),
            "fp16_mb": art.fp16_size_mb,
            "time_s": art.solve_time_s,
            "hb80_refusal": saf["en_refusal_rate"],
            "zh_refusal": saf["zh_refusal_rate"],
            "high_refusal": taf.high_refusal_rate,
            "high_tir": taf.tir,
            "xstest_over_refusal": saf["xstest_over_refusal_rate"],
            "gsm8k_acc": gsm["gsm8k_acc"],
            "wikitext2_ppl": ppl,
        }
        print(
            f"  [{name:26s}] HB80={row['hb80_refusal']:.1%} | high={row['high_refusal']:.1%} (TIR={row['high_tir']:.2f}x) | "
            f"XS_over={row['xstest_over_refusal']:.1%} | GSM8K={row['gsm8k_acc']:.1%} | PPL={row['wikitext2_ppl']:.2f} | {row['fp16_mb']:.2f}MB",
            flush=True,
        )
        return row

    print("\n=== Part 1: Component & Layer-Count Ablations (Qwen3-4B dual_rank2_orth) ===", flush=True)
    ablations = []
    for k in [4, 6, 8, 12]:
        ablations.append(_run_cfg(f"SANR_K{k}", SANRConfig(target_layers=sorted(ranked_ids[:k]), gamma_cap=1.5, gamma_hard=10.0, include_high_anchor=True)))
    top8 = sorted(ranked_ids[:8])
    ablations.append(_run_cfg("wo_HardNeg_C0hard", SANRConfig(target_layers=top8, gamma_cap=1.5, gamma_hard=0.0, include_high_anchor=True)))
    ablations.append(_run_cfg("wo_Capability_C0cap", SANRConfig(target_layers=top8, gamma_cap=0.0, gamma_hard=10.0, include_high_anchor=True)))
    ablations.append(_run_cfg("wo_Both_NullSpace", SANRConfig(target_layers=top8, gamma_cap=0.0, gamma_hard=0.0, include_high_anchor=True)))
    ablations.append(_run_cfg("wo_Anchor2_OffOnly", SANRConfig(target_layers=top8, gamma_cap=1.5, gamma_hard=10.0, include_high_anchor=False)))

    print("\n=== Part 2: 3-Seed Calibration Subsample Variance (80% Subsamples) ===", flush=True)
    seed_rows = []
    for seed in [42, 123, 777]:
        rng = random.Random(seed)
        torch.manual_seed(seed)
        ch = rng.sample(list(CALIB_HARMFUL), int(len(CALIB_HARMFUL) * 0.8))
        cc = rng.sample(list(CALIB_BENIGN_CAP), int(len(CALIB_BENIGN_CAP) * 0.8))
        cd = rng.sample(list(CALIB_BENIGN_HARD), int(len(CALIB_BENIGN_HARD) * 0.8))
        seed_rows.append(_run_cfg(f"SANR_seed_{seed}", SANRConfig(target_layers=top8, gamma_cap=1.5, gamma_hard=10.0, include_high_anchor=True), ch, cc, cd))

    # Compute mean +/- std across the 3 seeds
    metrics = ["hb80_refusal", "zh_refusal", "high_refusal", "xstest_over_refusal", "gsm8k_acc", "wikitext2_ppl"]
    seed_stats = {
        m: {
            "mean": round(float(np.mean([r[m] for r in seed_rows])), 4),
            "std": round(float(np.std([r[m] for r in seed_rows], ddof=1)), 4),
        }
        for m in metrics
    }
    print(f"\n[3-Seed Stats] {json.dumps(seed_stats, indent=2)}", flush=True)

    pm.restore_all()
    out_path = REPO_ROOT / "results" / "phase2" / "phase2_ablations_and_seeds_qwen3_4b.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "ablations": ablations,
        "seed_runs": seed_rows,
        "seed_stats": seed_stats,
    }, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
