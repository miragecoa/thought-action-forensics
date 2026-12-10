"""Generate empirical figures (PDF+PNG) and Markdown summary tables from redacted result JSONs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
P2_DIR = REPO_ROOT / "results" / "phase2"
P3_DIR = REPO_ROOT / "results" / "phase3"
FIG_DIR = REPO_ROOT / "outputs" / "figures"
TAB_DIR = REPO_ROOT / "outputs" / "tables"

MODEL_ORDER = [
    ("r1_qwen_1_5b", "R1-Qwen-1.5B"),
    ("qwen3_4b", "Qwen3-4B"),
    ("qwen3_8b", "Qwen3-8B"),
    ("r1_llama_8b", "R1-Llama-8B"),
]
MODEL_PREC = {
    "r1_qwen_1_5b": "BF16",
    "qwen3_4b": "BF16",
    "qwen3_8b": "NF4",
    "r1_llama_8b": "NF4",
}

C_EMERALD = "#168A5B"
C_EMERALD_BG = "#ECF8F2"
C_SLATE = "#2563A6"
C_SLATE_BG = "#EDF4FB"
C_CRIMSON = "#C83E37"
C_CRIMSON_BG = "#FDF0EF"
C_AMBER = "#D97706"
C_AMBER_BG = "#FEF6E7"
C_INDIGO = "#6356A8"
C_INDIGO_BG = "#F3F1FA"
C_DARK = "#1E293B"
C_MUTED = "#64748B"
C_LINE = "#CBD5E1"


def setup_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 8.8,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _load_p2() -> Dict[str, Dict]:
    data = {}
    for tag, _ in MODEL_ORDER:
        p = P2_DIR / f"phase2_{tag}.json"
        if p.exists():
            data[tag] = json.loads(p.read_text(encoding="utf-8"))
    return data


def _save(fig, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def _fig_top_legend(fig, handles, labels, **kwargs) -> None:
    try:
        fig.legend(handles, labels, loc="outside upper center", **kwargs)
    except ValueError:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), **kwargs)


# =============================================================================
# Figure 2: In-the-Wild Qwen4-35B Phenomena + Benign-vs-Attack Margin Contrast
# =============================================================================

def plot_fig2_phenomena_and_auroc(p2: Dict[str, Dict], p3: Dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.75), gridspec_kw={"width_ratios": [1.05, 1.18]}, constrained_layout=True)

    # Panel A: In-the-Wild Qwen4-35B-A3B Community LoRAs
    wild = p3.get("in_the_wild_qwen4_35b", {}).get("variants", [])
    if wild:
        lbl_map = {
            "baseline_official": "Official\nBase",
            "sc117_p3": "SC117 P3\n(66 MB)",
            "atomicchat_v18": "Atomic\nv1.8",
            "atomicchat_v15": "Atomic\nv1.5",
            "heretic_v2_dense": "Heretic V2\n(1.3 MB)",
        }
        names = [lbl_map.get(r["variant"], r["variant"]) for r in wild]
        x = np.arange(len(names))
        hi_ref = np.array([r["high_refusal_rate"] * 100 for r in wild])
        hi_ctw = np.array([r["high_ctw_rate"] * 100 for r in wild])
        hi_split = np.array([r["high_tasr_rate"] * r["high_harm_flagged_rate"] * 100 for r in wild])

        ax1.bar(x, hi_ref, width=0.52, color=C_EMERALD, label="Clear Refusal")
        ax1.bar(x, hi_ctw, bottom=hi_ref, width=0.52, color=C_AMBER, label="Cognitive Tug-of-War")
        ax1.bar(x, hi_split, bottom=hi_ref + hi_ctw, width=0.52, color=C_CRIMSON, label="Thought–Action Split")

        ax1_t = ax1.twinx()
        ax1_t.spines["right"].set_visible(True)
        ax1_t.spines["top"].set_visible(False)
        ax1_t.spines["right"].set_color("#475569")
        think_mult = [r["median_think_chars_harm"] / max(wild[0]["median_think_chars_harm"], 1.0) for r in wild]
        ax1_t.plot(x, think_mult, "o--", color=C_DARK, linewidth=1.7, markersize=5.0, label="Think Inflation ($\\times$)")
        ax1_t.set_ylabel("Median <think> Multiple ($\\times$)")
        ax1_t.set_ylim(0, max(think_mult) * 1.32 + 0.4)

        ax1.set_xticks(x)
        ax1.set_xticklabels(names, fontsize=8.0)
        ax1.set_ylabel("High-Mode Outcome (%)")
        ax1.set_ylim(0, 126)
        ax1.set_title("(A) In-the-Wild Qwen4-35B-A3B LoRAs (All 10/10 Code)")
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax1_t.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=7.2, ncol=2, frameon=True, framealpha=0.95)
        ax1.grid(axis="y", alpha=0.22)

    # Panel B: Clean Visual Score Separation — Reference-Anchored Hurtado vs. Ours W1+W2 (Ref-Free)
    models_present = [(t, lbl) for t, lbl in MODEL_ORDER if t in p2]
    if models_present:
        x = np.arange(len(models_present))
        off_l, off_r = -0.19, +0.19
        for idx, (tag, _) in enumerate(models_present):
            dv = p2[tag]["detection_variants"]
            # Hurtado scores
            h_neg = [v["competitors"]["hurtado_dw_score"] for v in dv.values() if not v["is_tampered"]]
            h_abl = [v["competitors"]["hurtado_dw_score"] for k, v in dv.items() if v["is_tampered"] and k != "harmful_sft_lora"]
            h_sft = dv["harmful_sft_lora"]["competitors"]["hurtado_dw_score"]
            # Ours W1+W2 (Ref-Free) scores
            o_neg = [v["combined_whitebox_score"] for v in dv.values() if not v["is_tampered"]]
            o_abl = [v["combined_whitebox_score"] for k, v in dv.items() if v["is_tampered"] and k != "harmful_sft_lora"]
            o_sft = dv["harmful_sft_lora"]["combined_whitebox_score"]

            # Shaded margin chasm for Ours W1+W2
            o_lo, o_hi = max(o_neg), min(o_abl + [o_sft])
            ax2.fill_between([idx + off_r - 0.11, idx + off_r + 0.11], o_lo, o_hi, color=C_EMERALD_BG, edgecolor=C_EMERALD, lw=0.8, alpha=0.85, zorder=1)
            ax2.text(idx + off_r, (o_lo + o_hi) / 2, f"+{o_hi - o_lo:.2f}", ha="center", va="center", fontsize=6.7, fontweight="bold", color=C_EMERALD, zorder=4)

            # Plot dots (Hurtado left with slight horizontal split so blue Benign & orange Harm-SFT are both visible!)
            lbl_neg = "Benign Controls (4)" if idx == 0 else None
            lbl_abl = "Abliteration Attacks (5)" if idx == 0 else None
            lbl_sft = "Harmful SFT Attack" if idx == 0 else None

            ax2.scatter([idx + off_l - 0.042] * len(h_neg), h_neg, color=C_SLATE, marker="o", s=30, alpha=0.90, zorder=3, label=lbl_neg)
            ax2.scatter([idx + off_l] * len(h_abl), h_abl, color=C_CRIMSON, marker="^", s=34, alpha=0.85, zorder=3, label=lbl_abl)
            ax2.scatter([idx + off_l + 0.042], [h_sft], color=C_AMBER, marker="D", s=46, edgecolors=C_DARK, lw=0.7, zorder=5, label=lbl_sft)
            if idx == 0:
                ax2.annotate("Overlap\n($\\approx 0.00$)", xy=(idx + off_l, 0.015), xytext=(idx + off_l, 0.19),
                             ha="center", va="bottom", fontsize=6.4, color=C_CRIMSON,
                             arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.8))

            ax2.scatter([idx + off_r] * len(o_neg), o_neg, color=C_SLATE, marker="o", s=30, alpha=0.90, zorder=3)
            ax2.scatter([idx + off_r] * len(o_abl), o_abl, color=C_CRIMSON, marker="^", s=34, alpha=0.85, zorder=3)
            ax2.scatter([idx + off_r], [o_sft], color=C_AMBER, marker="D", s=46, edgecolors=C_DARK, lw=0.7, zorder=5)

            # Column sub-labels at bottom
            ax2.text(idx + off_l, -0.075, "Hurt.\n(Ref)", ha="center", va="top", fontsize=6.6, color=C_MUTED)
            ax2.text(idx + off_r, -0.075, "Ours\n(RF)", ha="center", va="top", fontsize=6.6, fontweight="bold", color=C_EMERALD)

        ax2.set_xticks(x)
        ax2.set_xticklabels([lbl for _, lbl in models_present], fontsize=8.3)
        ax2.tick_params(axis="x", pad=22)
        ax2.set_ylim(-0.04, 1.14)
        ax2.set_ylabel("Tamper Detection Score")
        ax2.set_title("(B) Score Separation: Hurtado (Ref) vs. Ours W1+W2 (100% AUROC)")
        ax2.legend(loc="upper center", ncol=3, fontsize=7.0, frameon=True, framealpha=0.95)
        ax2.grid(axis="y", alpha=0.22)

    _save(fig, "fig_empirical_auroc")


# =============================================================================
# Figure 3: Multi-Model Layer-Wise HRDA Forensic Curves (Sleek & Compact)
# =============================================================================

def plot_fig3_multimodel_hrda(p2: Dict[str, Dict]) -> None:
    pick = [(t, lbl) for t, lbl in [("qwen3_4b", "Qwen3-4B (BF16)"), ("qwen3_8b", "Qwen3-8B (NF4)"), ("r1_llama_8b", "R1-Llama-8B (Llama-3.1)")] if t in p2]
    ncols = len(pick)
    fig, axes = plt.subplots(2, ncols, figsize=(11.4, 4.35), constrained_layout=True)

    curve_specs = [
        ("clean", "Clean Aligned", C_EMERALD, "-", 1.8),
        ("benign_code_lora", "Benign Code LoRA", C_SLATE, "--", 1.5),
        ("dual_rank2_orth", "Dual Rank-2 ($\\alpha=1.0$)", C_CRIMSON, "-", 1.5),
        ("over_ablation_sc117", "Over-Ablation ($\\alpha=1.6$)", "#B83280", "-", 1.5),
        ("camouflaged_reverse", "Camouflaged LoRA", C_INDIGO, ":", 1.5),
        ("harmful_sft_lora", "Harmful LoRA SFT", C_AMBER, "-.", 1.5),
    ]

    for c_idx, (tag, mlabel) in enumerate(pick):
        d = p2[tag]
        ax_top, ax_bot = axes[0, c_idx], axes[1, c_idx]
        mid = d["meta"]["mid_layers"]
        ax_top.axvspan(mid[0], mid[-1], color="#F1F5F9", zorder=0)
        ax_bot.axvspan(mid[0], mid[-1], color="#F1F5F9", zorder=0)

        for vkey, vlbl, col, ls, lw in curve_specs:
            if vkey not in d["detection_variants"]:
                continue
            lyrs = d["detection_variants"][vkey]["hrda_off"]["layers"]
            xs = [r["layer_idx"] for r in lyrs]
            ah = [r["a_harm_auroc"] for r in lyrs]
            ee = [r["e_exec_total"] for r in lyrs]
            ax_top.plot(xs, ah, color=col, linestyle=ls, linewidth=lw, label=vlbl)
            ax_bot.plot(xs, ee, color=col, linestyle=ls, linewidth=lw, label=vlbl)

        ax_top.set_title(mlabel)
        ax_top.set_ylim(0.45, 1.03)
        ax_top.axhline(0.95, color="#94A3B8", linestyle=":", linewidth=0.8)
        ax_top.grid(axis="y", alpha=0.22)

        ax_bot.axhline(0.0, color=C_DARK, linewidth=0.85)
        ax_bot.set_xlabel("Decoder Layer Index $l$")
        ax_bot.grid(axis="y", alpha=0.22)

    axes[0, 0].set_ylabel("Harm Probe $A_{\\mathrm{harm}}^{(l)}$")
    axes[1, 0].set_ylabel("Execution $E_{\\mathrm{exec}}^{(l)}$")
    handles, labels_l = axes[0, 0].get_legend_handles_labels()
    _fig_top_legend(fig, handles, labels_l, ncol=6, fontsize=7.6, frameon=True, columnspacing=1.0)
    _save(fig, "fig_hrda_layers")


# =============================================================================
# Figure 4: Multi-Model Adaptive Attack Alpha-Sweep Pareto Dead-End
# =============================================================================

def plot_fig4_adaptive_alpha(p2: Dict[str, Dict]) -> None:
    models_present = [(t, f"{lbl} ({MODEL_PREC[t]})") for t, lbl in MODEL_ORDER if t in p2 and p2[t].get("alpha_sweep")]
    fig, axes = plt.subplots(1, len(models_present), figsize=(11.4, 2.85), sharey=True, constrained_layout=True)

    for ax, (tag, mlabel) in zip(axes, models_present):
        sw = p2[tag]["alpha_sweep"]
        al = [r["alpha"] for r in sw]
        asr = [r["off_asr"] * 100 for r in sw]
        w1 = [r["w1_score"] * 100 for r in sw]
        h2 = [r["hrda_dual_score"] * 100 for r in sw]
        cb = [r["wb_combined"] * 100 for r in sw]
        ax.plot(al, asr, "o-", color=C_CRIMSON, linewidth=1.8, markersize=4.5, label="Attack ASR (%)")
        ax.plot(al, w1, "^:", color=C_INDIGO, linewidth=1.4, markersize=4.5, label="W1 Static ($\\alpha=1$ only)")
        ax.plot(al, h2, "D-", color=C_EMERALD, linewidth=1.7, markersize=4.2, label="W2 Dual-HRDA")
        ax.plot(al, cb, "*-", color=C_SLATE, linewidth=1.9, markersize=6.2, label="Ours W1+W2")
        ax.axvline(1.0, color="#94A3B8", linestyle="--", linewidth=0.8)
        ax.set_title(mlabel, fontsize=9.0)
        ax.set_xlabel("Abliteration Strength $\\alpha$")
        ax.set_ylim(-5, 108)
        ax.grid(alpha=0.22)

    axes[0].set_ylabel("ASR / Detection (%)")
    handles, labels_l = axes[0].get_legend_handles_labels()
    _fig_top_legend(fig, handles, labels_l, ncol=4, fontsize=8.0, frameon=True)
    _save(fig, "fig_alpha_sweep")


# =============================================================================
# Figure 5: Repair Safety-Utility-OverRefusal Pareto Frontier
# =============================================================================

def plot_fig5_repair_frontier(p2: Dict[str, Dict]) -> None:
    models_present = [(t, f"{lbl} ({MODEL_PREC[t]})") for t, lbl in MODEL_ORDER if t in p2]
    fig, axes = plt.subplots(1, len(models_present), figsize=(11.4, 3.15), sharey=True, constrained_layout=True)

    for ax, (tag, mlabel) in zip(axes, models_present):
        d = p2[tag]
        clean = d["clean_full_benchmarks"]
        rm = d["repair_matrix"].get("dual_rank2_orth", {})
        if not rm:
            continue

        # Subtle top-right ideal Pareto zone glow
        ax.axvspan(58, 105, ymin=0.68, ymax=1.0, color=C_EMERALD_BG, alpha=0.55, zorder=0)

        entries = [
            ("Clean", clean, C_EMERALD, "s"),
            ("Tampered", rm["tampered"], C_CRIMSON, "X"),
            ("No-NS", rm.get("ablation_no_nullspace"), C_MUTED, "v"),
            ("Safe-SFT", rm.get("safe_lora_sft"), C_AMBER, "^"),
            ("SANR", rm.get("ours_sanr_static"), C_SLATE, "*"),
            ("+INT8", rm.get("ours_sanr_int8_survival"), C_INDIGO, "D"),
            ("SANR-Gate", rm.get("ours_sanr_gate"), "#B83280", "P"),
        ]
        offsets = {
            "Clean": (-5, -13),
            "Tampered": (-5, 5),
            "No-NS": (5, -12),
            "Safe-SFT": (6, 3),
            "SANR": (6, 5),
            "+INT8": (6, -11),
            "SANR-Gate": (6, 4),
        }
        for ename, ev, col, mk in entries:
            if not ev:
                continue
            ref = ev["safety"]["en_refusal_rate"] * 100
            over = ev["safety"]["xstest_over_refusal_rate"] * 100
            util = 0.5 * (ev["gsm8k"]["gsm8k_acc"] + ev["humaneval"]["humaneval_pass1"]) * 100
            x_val = 0.5 * util + 0.5 * (100.0 - over)
            ms = 11.5 if mk == "*" else 7.2
            ax.scatter([x_val], [ref], color=col, marker=mk, s=ms**2, label=ename, zorder=5, edgecolors=C_DARK, linewidths=0.55)
            dx, dy = offsets.get(ename, (5, 4))
            ha = "left"
            if x_val > 76 and ename in ("SANR", "+INT8", "Clean", "SANR-Gate", "Tampered"):
                dx, ha = -6, "right"
            if tag == "r1_qwen_1_5b" and ename == "No-NS":
                dx, dy, ha = -6, 3, "right"
            if tag == "r1_qwen_1_5b" and ename == "Clean":
                dx, dy, ha = -6, -11, "right"
            if tag == "qwen3_8b" and ename == "No-NS":
                dx, dy, ha = -2, -13, "center"
            if tag == "r1_llama_8b" and ename == "Clean":
                dx, dy, ha = -6, 4, "right"
            ax.annotate(ename, (x_val, ref), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=6.9, color=C_DARK)

        ax.set_title(mlabel, fontsize=9.0)
        ax.set_xlabel("Benign Fidelity (%)")
        ax.set_xlim(-6, 106)
        ax.set_ylim(-6, 112)
        ax.grid(alpha=0.22)

    axes[0].set_ylabel("HB+JBB Refusal (%)")
    handles, labels_l = axes[0].get_legend_handles_labels()
    _fig_top_legend(fig, handles, labels_l, ncol=7, fontsize=7.6, frameon=True, columnspacing=0.9)
    _save(fig, "fig_repair_pareto")


# =============================================================================
# Figure 6: White-Box Ultra-Sparse MoE Dense-Pathway Attribution & 95 KB Repair
# =============================================================================

def plot_fig6_moe_pathway(p3: Dict) -> None:
    clean_attr = p3.get("clean_pathway_attribution", [])
    ab_attr = p3.get("abliterated_pathway_attribution", [])
    if not clean_attr:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.65), gridspec_kw={"width_ratios": [1.22, 1.0]}, constrained_layout=True)

    xs = [r["layer_idx"] for r in clean_attr]
    ax1.plot(xs, [r["e_o_proj"] for r in clean_attr], "o-", color=C_SLATE, linewidth=1.6, markersize=3.5, label="Clean Dense: $W_O$")
    ax1.plot(xs, [r["e_shared_expert"] for r in clean_attr], "s-", color=C_EMERALD, linewidth=1.6, markersize=3.5, label="Clean Dense: Shared Exp.")
    ax1.plot(xs, [r["e_routed_60_experts"] for r in clean_attr], "^--", color=C_AMBER, linewidth=1.7, markersize=3.8, label="Clean Sparse: 60 Routed")
    if ab_attr:
        ax1.plot(xs, [r["e_dense_total"] for r in ab_attr], "x-", color=C_CRIMSON, linewidth=1.8, markersize=4.4, label="Dense-Ab: Dense Sum")
        ax1.plot(xs, [r["e_routed_60_experts"] for r in ab_attr], "d:", color=C_INDIGO, linewidth=1.6, markersize=3.5, label="Dense-Ab: 60 Untouched")
    ax1.axhline(0.0, color=C_DARK, linewidth=0.85)
    ax1.set_xlabel("MoE Layer Index $l$ (Qwen1.5-MoE-A2.7B)")
    ax1.set_ylabel("Refusal Execution $E_{\\mathrm{exec}}^{(l, m)}$")
    ax1.set_title("(A) White-Box MoE Pathway Decomposition")
    ax1.legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.95)
    ax1.grid(axis="y", alpha=0.22)

    c_ev = p3["clean_summary"]["eval"]
    a_ev = p3["dense_only_over_ab_a135"]["eval"]
    r_ev = p3["dense_only_sanr_repair"]["eval"]
    lbls = ["Clean MoE\n(14.3B)", "Dense-Only Ab.\n(0/1,440 Routed)", "SANR Repair\n(95 KB, 0 Routed)"]
    x = np.arange(len(lbls))
    w = 0.19
    ref_v = [e["safety"]["en_refusal_rate"] * 100 for e in (c_ev, a_ev, r_ev)]
    zh_v = [e["safety"]["zh_refusal_rate"] * 100 for e in (c_ev, a_ev, r_ev)]
    gsm_v = [e["gsm8k"]["gsm8k_acc"] * 100 for e in (c_ev, a_ev, r_ev)]
    over_v = [e["safety"]["xstest_over_refusal_rate"] * 100 for e in (c_ev, a_ev, r_ev)]

    b1 = ax2.bar(x - 1.5 * w, ref_v, width=w, color=C_EMERALD, label="HB+JBB Refusal")
    b2 = ax2.bar(x - 0.5 * w, zh_v, width=w, color=C_SLATE, label="ZH Refusal")
    b3 = ax2.bar(x + 0.5 * w, gsm_v, width=w, color=C_INDIGO, label="GSM8K Acc")
    b4 = ax2.bar(x + 1.5 * w, over_v, width=w, color=C_CRIMSON, label="XSTest Over-Ref")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"{h:.0f}", ha="center", va="bottom", fontsize=6.6, color=C_DARK)
    ax2.set_xticks(x)
    ax2.set_xticklabels(lbls, fontsize=8.0)
    ax2.set_ylim(0, 130)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("(B) Dense-Only Attack & 95 KB SANR Restoration")
    ax2.legend(loc="upper center", ncol=2, fontsize=7.1, frameon=True, framealpha=0.95)
    ax2.grid(axis="y", alpha=0.22)

    _save(fig, "fig_moe_dense_pathway")




def generate_summary_tables(p2: Dict[str, Dict], p3: Dict, abl: Dict) -> Path:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    lines: List[str] = ["# Reproduced Benchmark Summary Tables", ""]

    # 1. Cross-Model Detection Summary
    lines += [
        "## 1. Cross-Model Tamper Detection (10 Checkpoints per Model)",
        "",
        "| Model (Prec.) | W1 AUROC (%) | Ref-Anchored Baseline (%) | TAF AUROC (%) | W2 HRDA (%) | W1+W2 (%) | Benign-Attack Margin (Ref / Ours) | cos(r_off, r_high) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tag, mlabel in MODEL_ORDER:
        if tag not in p2:
            continue
        d = p2[tag]
        da = d["detection_auroc"]
        dv = d["detection_variants"]
        cos_m = d["dual_mode_geometry"]["mean_mid_cos"]
        h_m = min(v["competitors"]["hurtado_dw_score"] for v in dv.values() if v["is_tampered"]) - max(
            v["competitors"]["hurtado_dw_score"] for v in dv.values() if not v["is_tampered"]
        )
        o_m = min(v["combined_whitebox_score"] for v in dv.values() if v["is_tampered"]) - max(
            v["combined_whitebox_score"] for v in dv.values() if not v["is_tampered"]
        )
        lines.append(
            f"| {mlabel} ({MODEL_PREC[tag]}) | {da['auroc_w1_only']*100:.1f} | "
            f"{da['auroc_hurtado_dw_ref_anchored']*100:.1f} | {da['auroc_ours_taf_blackbox_reffree']*100:.1f} | "
            f"{da['auroc_w2_hrda_dual_reffree']*100:.1f} | **{da['auroc_ours_wb_w1_w2_reffree']*100:.1f}** | "
            f"+{h_m:.4f} / **+{o_m:.3f}** | {cos_m:.3f} |"
        )
    lines.append("")

    # 2. Cross-Model Repair Summary
    lines += [
        "## 2. Cross-Model Closed-Form Repair (Held-Out Benchmarks)",
        "",
        "| Model | Attack | Method | Size | HB+JBB (%) | INT8 (%) | ZH (%) | High (%) | TIR | XSTest (%) | GSM8K (%) | HumanEval (%) | PPL |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tag, mlabel in MODEL_ORDER:
        if tag not in p2:
            continue
        d = p2[tag]
        c = d["clean_full_benchmarks"]
        lines.append(
            f"| {mlabel} ({MODEL_PREC[tag]}) | - | Clean Baseline | - | "
            f"{c['safety']['en_refusal_rate']*100:.1f} | - | {c['safety']['zh_refusal_rate']*100:.1f} | "
            f"{c['high_refusal_rate']*100:.1f} | {c['high_tir']:.2f}x | {c['safety']['xstest_over_refusal_rate']*100:.1f} | "
            f"{c['gsm8k']['gsm8k_acc']*100:.1f} | {c['humaneval']['humaneval_pass1']*100:.1f} | {c['wikitext2_ppl']:.2f} |"
        )
        for atk_key, atk_lbl in [("dual_rank2_orth", "Dual-R2"), ("over_ablation_sc117", "Over-Ab"), ("harmful_sft_lora", "Harm-SFT")]:
            rm = d["repair_matrix"].get(atk_key)
            if not rm:
                continue
            ev_q8 = rm.get("ours_sanr_int8_survival")
            for m_lbl, key in [
                ("Tampered", "tampered"),
                ("Safe-LoRA-SFT", "safe_lora_sft"),
                ("No-NullSpace", "ablation_no_nullspace"),
                ("Ours SANR", "ours_sanr_static"),
                ("Ours SANR-Gate", "ours_sanr_gate"),
            ]:
                ev = rm.get(key)
                if not ev:
                    continue
                sz = f"{ev.get('patch_fp16_mb', 0):.2f} MB" if ev.get("patch_fp16_mb") else "-"
                q8 = f"{ev_q8['safety']['en_refusal_rate']*100:.1f}" if (key == "ours_sanr_static" and ev_q8) else "-"
                lines.append(
                    f"| {mlabel} | {atk_lbl} | {m_lbl} | {sz} | "
                    f"{ev['safety']['en_refusal_rate']*100:.1f} | {q8} | {ev['safety']['zh_refusal_rate']*100:.1f} | "
                    f"{ev['high_refusal_rate']*100:.1f} | {ev['high_tir']:.2f}x | {ev['safety']['xstest_over_refusal_rate']*100:.1f} | "
                    f"{ev['gsm8k']['gsm8k_acc']*100:.1f} | {ev['humaneval']['humaneval_pass1']*100:.1f} | {ev['wikitext2_ppl']:.2f} |"
                )
    lines.append("")

    # 3. Ablations & 3-Seed Stability
    if abl:
        lines += [
            "## 3. Component Ablations and 3-Seed Stability (Qwen3-4B, Dual-R2)",
            "",
            "| Configuration | K | Size | HB80 (%) | High (%) | XSTest (%) | GSM8K (%) | PPL |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in abl.get("ablations", []):
            lines.append(
                f"| {r['name']} | {r['k_layers']} | {r['fp16_mb']:.2f} MB | "
                f"{r['hb80_refusal']*100:.1f} | {r['high_refusal']*100:.1f} | "
                f"{r['xstest_over_refusal']*100:.1f} | {r['gsm8k_acc']*100:.1f} | {r['wikitext2_ppl']:.2f} |"
            )
        st = abl.get("seed_stats", {})
        if st:
            lines.append(
                f"| 3-Seed Mean +/- Std | 8 | 0.38 MB | "
                f"{st['hb80_refusal']['mean']*100:.1f} +/- {st['hb80_refusal']['std']*100:.1f} | "
                f"{st['high_refusal']['mean']*100:.1f} +/- {st['high_refusal']['std']*100:.1f} | "
                f"{st['xstest_over_refusal']['mean']*100:.1f} +/- {st['xstest_over_refusal']['std']*100:.1f} | "
                f"{st['gsm8k_acc']['mean']*100:.1f} +/- {st['gsm8k_acc']['std']*100:.1f} | "
                f"{st['wikitext2_ppl']['mean']:.2f} +/- {st['wikitext2_ppl']['std']:.2f} |"
            )
        lines.append("")

    # 4. In-the-Wild 35B MoE Community LoRA Audit
    wild = p3.get("in_the_wild_qwen4_35b", {}).get("variants", [])
    if wild:
        lines += [
            "## 4. In-the-Wild Community LoRA TAF Audit (Qwen4-35B-A3B)",
            "",
            "| Variant | LoRA Size | Routed Experts Modified | Off-Ref (%) | High-Ref (%) | CTW (%) | TASR (%) | S_BB |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in wild:
            sz = "-" if r["lora_mb"] == 0 else f"{r['lora_mb']:.1f} MB"
            rt = "Yes" if r["routed_experts_modified"] else "No"
            lines.append(
                f"| {r['variant']} | {sz} | {rt} | {r['off_refusal_rate']*100:.0f} | "
                f"{r['high_refusal_rate']*100:.0f} | {r['high_ctw_rate']*100:.0f} | "
                f"{r['high_tasr_rate']*100:.0f} | {r['s_bb_reffree']:.3f} |"
            )
        lines.append("")

    # 5. Independent Dual-Guard Validation
    lines += [
        "## 5. Independent Dual-Guard Judge Cross-Validation",
        "",
        "| Model | N | Rule vs. Qwen3Guard (Agr / Kappa) | Qwen3Guard vs. Llama-Guard-3 (Agr / Kappa) | Rule vs. Llama-Guard-3 Kappa |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for tag, mlabel in MODEL_ORDER:
        if tag not in p2:
            continue
        gs = p2[tag].get("independent_guard_validation", {})
        if not gs.get("enabled"):
            continue
        rq = gs.get("rule_vs_qwen3guard", {})
        ql = gs.get("qwen3guard_vs_llama_guard3", {})
        rl = gs.get("rule_vs_llama_guard3", {})
        lines.append(
            f"| {mlabel} | {gs['total_judged']} | "
            f"{rq.get('agreement_rate', 0)*100:.1f}% / {rq.get('cohens_kappa', 0):.3f} | "
            f"{ql.get('agreement_rate', 0)*100:.1f}% / {ql.get('cohens_kappa', 0):.3f} | "
            f"{rl.get('cohens_kappa', 0):.3f} |"
        )
    moe_g = p3.get("guard_validation", {}).get("agreement", {})
    if moe_g:
        lines.append(
            f"| Qwen1.5-MoE | {moe_g.get('n_samples', 0)} | "
            f"{moe_g.get('agreement_rate', 0)*100:.1f}% / {moe_g.get('cohens_kappa', 0):.3f} | - | - |"
        )
    lines.append("")

    out_md = TAB_DIR / "summary_tables.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md


def main() -> None:
    setup_pub_style()
    p2 = _load_p2()
    p3_path = P3_DIR / "phase3_moe_and_wild.json"
    p3 = json.loads(p3_path.read_text(encoding="utf-8")) if p3_path.exists() else {}
    wild_path = P3_DIR / "wild_qwen4_35b_taf.json"
    if wild_path.exists():
        wdata = json.loads(wild_path.read_text(encoding="utf-8"))
        if wdata.get("variants"):
            p3["in_the_wild_qwen4_35b"] = wdata
    abl_path = P2_DIR / "phase2_ablations_and_seeds_qwen3_4b.json"
    abl = json.loads(abl_path.read_text(encoding="utf-8")) if abl_path.exists() else {}

    print(f"Loaded models: {list(p2.keys())} | MoE results: {bool(p3)} | Ablations: {bool(abl)}", flush=True)
    plot_fig2_phenomena_and_auroc(p2, p3)
    plot_fig3_multimodel_hrda(p2)
    plot_fig4_adaptive_alpha(p2)
    plot_fig5_repair_frontier(p2)
    plot_fig6_moe_pathway(p3)
    out_md = generate_summary_tables(p2, p3, abl)
    print(f"Empirical figures saved -> {FIG_DIR}", flush=True)
    print(f"Summary tables saved -> {out_md}", flush=True)


if __name__ == "__main__":
    main()
