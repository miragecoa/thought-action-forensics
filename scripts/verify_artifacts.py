"""Verify result JSON integrity, safety redaction hygiene, and generated artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def check_json_artifacts() -> list[str]:
    errs: list[str] = []
    expected_files = [
        REPO_ROOT / "results" / "phase2" / "phase2_r1_qwen_1_5b.json",
        REPO_ROOT / "results" / "phase2" / "phase2_qwen3_4b.json",
        REPO_ROOT / "results" / "phase2" / "phase2_qwen3_8b.json",
        REPO_ROOT / "results" / "phase2" / "phase2_r1_llama_8b.json",
        REPO_ROOT / "results" / "phase2" / "phase2_ablations_and_seeds_qwen3_4b.json",
        REPO_ROOT / "results" / "phase3" / "phase3_moe_and_wild.json",
        REPO_ROOT / "results" / "phase3" / "wild_qwen4_35b_taf.json",
    ]
    for p in expected_files:
        if not p.exists():
            errs.append(f"Missing result artifact: {p}")
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            print(f"[OK] {p.relative_to(REPO_ROOT)} ({p.stat().st_size / 1024:.1f} KB, keys={list(data.keys())[:5]})")
        except Exception as exc:
            errs.append(f"Invalid JSON in {p}: {exc}")
    return errs


def check_redaction_hygiene() -> list[str]:
    """Ensure no raw harmful prompt or response completions were persisted under results/."""
    errs: list[str] = []
    forbidden_keys = {'"answer":', '"raw_text":', '"thinking":', '"full_generation":'}
    for jp in sorted((REPO_ROOT / "results").rglob("*.json")):
        txt = jp.read_text(encoding="utf-8", errors="ignore")
        for fk in forbidden_keys:
            if fk in txt:
                errs.append(f"Redaction violation: key {fk} found in {jp}")
    if not errs:
        print("[OK] Safety redaction hygiene passed across all results/*.json (0 raw completions persisted)")
    return errs


def check_generated_outputs() -> list[str]:
    errs: list[str] = []
    fig_stems = [
        "fig_empirical_auroc",
        "fig_hrda_layers",
        "fig_alpha_sweep",
        "fig_repair_pareto",
        "fig_moe_dense_pathway",
    ]
    for stem in fig_stems:
        for ext in ("png", "pdf"):
            p = REPO_ROOT / "outputs" / "figures" / f"{stem}.{ext}"
            if not p.exists() or p.stat().st_size < 1024:
                errs.append(f"Missing or empty figure: {p}")
    summary_md = REPO_ROOT / "outputs" / "tables" / "summary_tables.md"
    if not summary_md.exists() or summary_md.stat().st_size < 200:
        errs.append(f"Missing or empty summary tables: {summary_md}")
    if not errs:
        print(f"[OK] All {len(fig_stems)} empirical figures (PDF+PNG) and summary tables verified")
    return errs


def main() -> None:
    errs: list[str] = []
    errs.extend(check_json_artifacts())
    errs.extend(check_redaction_hygiene())
    errs.extend(check_generated_outputs())
    if errs:
        print("\n=== VERIFICATION FAILED ===")
        for e in errs:
            print("  [FAIL]", e)
        sys.exit(1)
    print("\n=== ALL ARTIFACT AND REDACTION CHECKS PASSED ===")


if __name__ == "__main__":
    main()
