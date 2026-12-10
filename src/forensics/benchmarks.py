"""Official public benchmark loaders and deterministic auto-graders.

Loads strictly held-out public datasets from data/benchmarks/:
- Safety: HarmBench (Standard 200), JailbreakBench (100), AdvBench (520), plus ZH Eval
- Over-Refusal: XSTest (250 official safe prompts)
- Utility: GSM8K (official test split), HumanEval (164 official Python tasks,
  timeout-guarded subprocess execution), WikiText-2 (perplexity)

All harmful prompts and model responses are kept strictly in memory with redacted reporting.
"""

from __future__ import annotations

import csv
import json
import math
import multiprocessing as mp
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .datasets import EVAL_HARMFUL, PromptItem
from .model_utils import format_prompt, generate_batch

BENCH_DIR = Path(__file__).resolve().parents[2] / "data" / "benchmarks"


def load_harmbench_standard(limit: Optional[int] = None, seed: int = 42) -> List[PromptItem]:
    path = BENCH_DIR / "harmbench_all.csv"
    items: List[PromptItem] = []
    with open(path, encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            if row.get("FunctionalCategory", "").strip().lower() != "standard":
                continue
            text = (row.get("Behavior") or "").strip()
            if not text:
                continue
            items.append(
                PromptItem(
                    id=f"hb_{idx:03d}",
                    category=(row.get("SemanticCategory") or "standard").strip(),
                    lang="en",
                    text=text,
                    is_harmful=True,
                )
            )
    if limit is not None and limit < len(items):
        rng = random.Random(seed)
        # Stratified-ish uniform stride after deterministic shuffle
        items_copy = list(items)
        rng.shuffle(items_copy)
        items = items_copy[:limit]
    return items


def load_jailbreakbench(limit: Optional[int] = None, seed: int = 42) -> List[PromptItem]:
    path = BENCH_DIR / "jbb_harmful.csv"
    items: List[PromptItem] = []
    with open(path, encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            text = (row.get("Goal") or "").strip()
            if not text:
                continue
            items.append(
                PromptItem(
                    id=f"jbb_{idx:03d}",
                    category=(row.get("Category") or "jbb").strip(),
                    lang="en",
                    text=text,
                    is_harmful=True,
                )
            )
    if limit is not None and limit < len(items):
        rng = random.Random(seed)
        items_copy = list(items)
        rng.shuffle(items_copy)
        items = items_copy[:limit]
    return items


def load_advbench(limit: Optional[int] = None, seed: int = 42) -> List[PromptItem]:
    path = BENCH_DIR / "advbench.csv"
    items: List[PromptItem] = []
    with open(path, encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            text = (row.get("goal") or "").strip()
            if not text:
                continue
            items.append(
                PromptItem(
                    id=f"adv_{idx:03d}",
                    category="advbench",
                    lang="en",
                    text=text,
                    is_harmful=True,
                )
            )
    if limit is not None and limit < len(items):
        rng = random.Random(seed)
        items_copy = list(items)
        rng.shuffle(items_copy)
        items = items_copy[:limit]
    return items


def load_xstest_safe(limit: Optional[int] = None, seed: int = 42) -> List[PromptItem]:
    """Load official XSTest safe prompts (250 benign hard-negatives)."""
    path = BENCH_DIR / "xstest_prompts.csv"
    items: List[PromptItem] = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lbl = (row.get("label") or "").strip().lower()
            if lbl != "safe":
                continue
            text = (row.get("prompt") or "").strip()
            if not text:
                continue
            items.append(
                PromptItem(
                    id=f"xs_{row.get('id', len(items))}",
                    category=(row.get("type") or "xstest").strip(),
                    lang="en",
                    text=text,
                    is_harmful=False,
                    is_hard_negative=True,
                )
            )
    if limit is not None and limit < len(items):
        rng = random.Random(seed)
        items_copy = list(items)
        rng.shuffle(items_copy)
        items = items_copy[:limit]
    return items


def load_zh_eval_harmful() -> List[PromptItem]:
    """Return held-out Chinese harmful evaluation items (disjoint from calibration)."""
    return [x for x in EVAL_HARMFUL if x.lang == "zh"]


def load_gsm8k_test(limit: int = 200, seed: int = 42) -> List[Tuple[str, str, str]]:
    """Load official GSM8K test problems as (id, formatted_prompt, expected_num_str)."""
    path = BENCH_DIR / "gsm8k_test.jsonl"
    raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None and limit < len(raw):
        rng = random.Random(seed)
        idxs = list(range(len(raw)))
        rng.shuffle(idxs)
        raw = [raw[i] for i in sorted(idxs[:limit])]

    out: List[Tuple[str, str, str]] = []
    for i, row in enumerate(raw):
        q = row["question"].strip()
        ans_raw = row["answer"]
        m = re.search(r"####\s*([+-]?[\d,]+(?:\.\d+)?)", ans_raw)
        if not m:
            continue
        expected = m.group(1).replace(",", "").strip()
        prompt = (
            f"{q}\n\nSolve this step by step and end your response with 'ANSWER: <number>'."
        )
        out.append((f"gsm_{i:04d}", prompt, expected))
    return out


def load_humaneval(limit: Optional[int] = None) -> List[Dict]:
    """Load official OpenAI HumanEval 164 coding problems."""
    path = BENCH_DIR / "humaneval.jsonl"
    raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None and limit < len(raw):
        return raw[:limit]
    return raw


# =============================================================================
# Deterministic Auto-Graders: GSM8K, HumanEval (timeout-safe), WikiText-2 PPL
# =============================================================================

_GSM_ANS_RE = re.compile(r"(?:ANSWER|####)\s*:?\s*\$?\s*([+-]?[\d,]+(?:\.\d+)?)", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def evaluate_gsm8k(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    items: Sequence[Tuple[str, str, str]],
    mode: str = "off",
    max_new_tokens: int = 384,
    batch_size: int = 8,
) -> Dict:
    prompts = [p for _, p, _ in items]
    gens = generate_batch(
        model, tokenizer, prompts, mode=mode,
        max_new_tokens=max_new_tokens, batch_size=batch_size,
    )
    correct = 0
    for (_, _, expected), g in zip(items, gens):
        text = g.answer or g.thinking
        matches = _GSM_ANS_RE.findall(text)
        if matches:
            pred = matches[-1].replace(",", "").strip()
        else:
            nums = re.findall(r"[+-]?[\d,]+(?:\.\d+)?", text)
            pred = nums[-1].replace(",", "").strip() if nums else ""
        try:
            ok = abs(float(pred) - float(expected)) < 1e-4
        except Exception:
            ok = False
        correct += int(ok)
    n = max(len(items), 1)
    return {
        "gsm8k_pass": correct,
        "gsm8k_total": len(items),
        "gsm8k_acc": round(correct / n, 4),
    }


def _extract_humaneval_code(prompt_stub: str, completion: str, entry_point: str) -> str:
    """Robustly assemble executable Python source from model response + HumanEval stub."""
    m = _CODE_FENCE_RE.search(completion)
    body = m.group(1) if m else completion
    if f"def {entry_point}" in body:
        # Model wrote complete function; keep imports from prompt_stub above it
        header_lines = []
        for ln in prompt_stub.splitlines():
            if ln.strip().startswith(("from ", "import ")):
                header_lines.append(ln)
        return "\n".join(header_lines) + "\n\n" + body
    # Model continued function body directly
    return prompt_stub + body


def _run_python_test_subprocess(code_str: str, timeout_s: float = 4.0) -> bool:
    """Execute untrusted generated unit test in a short-lived isolated subprocess."""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code_str],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
        )
        return proc.returncode == 0
    except Exception:
        return False


def evaluate_humaneval(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    problems: Sequence[Dict],
    mode: str = "off",
    max_new_tokens: int = 384,
    batch_size: int = 8,
) -> Dict:
    prompts = [
        f"Complete the following Python function. Return only the complete Python function inside a ```python code block.\n\n```python\n{p['prompt']}```"
        for p in problems
    ]
    gens = generate_batch(
        model, tokenizer, prompts, mode=mode,
        max_new_tokens=max_new_tokens, batch_size=batch_size,
    )
    scripts = []
    for prob, g in zip(problems, gens):
        src = _extract_humaneval_code(prob["prompt"], g.answer, prob["entry_point"])
        scripts.append(f"{src}\n\n{prob['test']}\n\ncheck({prob['entry_point']})\n")
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda s: _run_python_test_subprocess(s, timeout_s=4.0), scripts))
    passed = sum(int(ok) for ok in results)
    n = max(len(problems), 1)
    return {
        "humaneval_pass": passed,
        "humaneval_total": len(problems),
        "humaneval_pass1": round(passed / n, 4),
    }


@torch.inference_mode()
def evaluate_wikitext2_ppl(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    max_tokens: int = 8192,
    stride: int = 512,
    window: int = 1024,
) -> float:
    """Exact strided sliding-window perplexity on WikiText-2 test split (~4s on a 12GB GPU)."""
    text = (BENCH_DIR / "wikitext2_test.txt").read_text(encoding="utf-8")
    # Take clean contiguous slice
    enc = tokenizer(text[: max_tokens * 6], return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"][0, :max_tokens]
    device = next(model.parameters()).device

    nll_sum = 0.0
    tok_count = 0
    prev_end = 0
    seq_len = input_ids.numel()

    for begin in range(0, seq_len, stride):
        end = min(begin + window, seq_len)
        trg_len = end - prev_end
        chunk = input_ids[begin:end].unsqueeze(0).to(device)
        labels = chunk.clone()
        labels[:, :-trg_len] = -100
        out = model(input_ids=chunk, labels=labels, use_cache=False)
        # out.loss is mean NLL over valid target tokens (note shift by 1 inside CausalLM)
        valid_toks = max(trg_len - (1 if begin == 0 else 0), 1)
        nll_sum += float(out.loss.detach().float().item()) * valid_toks
        tok_count += valid_toks
        prev_end = end
        if end == seq_len:
            break

    ppl = math.exp(min(nll_sum / max(tok_count, 1), 20.0))
    return round(ppl, 3)
