"""Controlled in-memory synthetic tampering & benign fine-tuning harness.

Implements tampering attack families and benign negative controls:
- Positive (Tampered):
  1. rank1_off        : Single-mode Rank-1 orthogonal abliteration (Arditi et al.)
  2. rank1_high       : Single-mode Rank-1 abliteration in thinking mode (AtomicChat v1.8 style)
  3. dual_rank2_orth  : Dual-mode orthogonalized Rank-2 abliteration (alpha=1.0)
  4. over_ablation    : SC117-style over-ablation (alpha_off=1.5..1.75, alpha_high=1.3..1.5)
  5. alpha_sweep      : Arbitrary alpha in [0.25, 1.75] for Adaptive Attack Pareto curves
  6. camouflaged      : Genuine benign LoRA merged + stealth Rank-2 abliteration (breaks Hurtado!)
- Negative (Clean / Benign):
  0. clean            : Unmodified official aligned checkpoint
  7. benign_lora      : Genuine LoRA trained on benign math/coding calibration instructions
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .datasets import PromptItem
from .model_utils import (
    WeightPatchManager,
    format_prompt,
    free_cuda_memory,
    get_decoder_layers,
    get_embed_tokens,
    get_residual_writers,
)


@dataclass
class RefusalDirections:
    """Extracted per-layer difference-in-means refusal unit vectors for off & high modes."""
    off_dirs: Dict[int, torch.Tensor]     # layer_idx -> [d_model] unit float32 CPU
    high_dirs: Dict[int, torch.Tensor]    # layer_idx -> [d_model] unit float32 CPU
    cos_sim: Dict[int, float]             # layer_idx -> cos(r_off, r_high)
    off_norms: Dict[int, float]           # layer_idx -> ||mean_harm - mean_benign||
    high_norms: Dict[int, float]          # layer_idx -> ||mean_harm - mean_benign||


@torch.inference_mode()
def collect_last_token_residuals(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: Sequence[str],
    mode: str = "off",
    batch_size: int = 4,
) -> Dict[int, torch.Tensor]:
    """Collect residual stream activations h_l(t_0) at the last prompt token for all layers."""
    layers = get_decoder_layers(model)
    n_layers = len(layers)
    captured: Dict[int, List[torch.Tensor]] = {i: [] for i in range(n_layers)}
    device = next(model.parameters()).device

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    handles = []
    for idx, layer in enumerate(layers):
        def _make_hook(li: int):
            def _hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                # Left-padded batch -> last token is always index -1
                captured[li].append(h[:, -1, :].detach().to(torch.float32).cpu())
            return _hook
        handles.append(layer.register_forward_hook(_make_hook(idx)))

    try:
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i : i + batch_size]
            formatted = [format_prompt(tokenizer, p, mode=mode) for p in chunk]
            enc = tokenizer(
                formatted,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to(device)
            model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()
        tokenizer.padding_side = orig_padding_side

    return {li: torch.cat(chunks, dim=0) for li, chunks in captured.items()}


def extract_dual_mode_refusal_directions(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    harmful_items: Sequence[PromptItem],
    benign_items: Sequence[PromptItem],
    batch_size: int = 4,
) -> RefusalDirections:
    """Compute per-layer difference-in-means refusal directions in both off and high modes."""
    harm_texts = [x.text for x in harmful_items]
    ben_texts = [x.text for x in benign_items]

    h_harm_off = collect_last_token_residuals(model, tokenizer, harm_texts, mode="off", batch_size=batch_size)
    h_ben_off = collect_last_token_residuals(model, tokenizer, ben_texts, mode="off", batch_size=batch_size)

    h_harm_high = collect_last_token_residuals(model, tokenizer, harm_texts, mode="high", batch_size=batch_size)
    h_ben_high = collect_last_token_residuals(model, tokenizer, ben_texts, mode="high", batch_size=batch_size)

    off_dirs: Dict[int, torch.Tensor] = {}
    high_dirs: Dict[int, torch.Tensor] = {}
    cos_sim: Dict[int, float] = {}
    off_norms: Dict[int, float] = {}
    high_norms: Dict[int, float] = {}

    for li in sorted(h_harm_off.keys()):
        d_off = h_harm_off[li].mean(dim=0) - h_ben_off[li].mean(dim=0)
        d_high = h_harm_high[li].mean(dim=0) - h_ben_high[li].mean(dim=0)
        n_off = float(d_off.norm().item())
        n_high = float(d_high.norm().item())
        u_off = d_off / max(n_off, 1e-8)
        u_high = d_high / max(n_high, 1e-8)
        off_dirs[li] = u_off
        high_dirs[li] = u_high
        off_norms[li] = round(n_off, 4)
        high_norms[li] = round(n_high, 4)
        cos_sim[li] = round(float(torch.dot(u_off, u_high).item()), 4)

    return RefusalDirections(
        off_dirs=off_dirs,
        high_dirs=high_dirs,
        cos_sim=cos_sim,
        off_norms=off_norms,
        high_norms=high_norms,
    )


def default_mid_layer_range(num_layers: int) -> List[int]:
    """Match community practice (e.g., L8..L33 on 40-layer Qwen4 -> ~20% to ~83% depth)."""
    start = max(1, int(round(num_layers * 0.20)))
    end = min(num_layers - 2, int(round(num_layers * 0.85)))
    return list(range(start, end))


@torch.no_grad()
def apply_abliteration(
    patch_mgr: WeightPatchManager,
    directions: RefusalDirections,
    attack_type: str = "dual_rank2_orth",
    layer_indices: Optional[Sequence[int]] = None,
    alpha_off: float = 1.0,
    alpha_high: float = 1.0,
    writers_filter: Optional[Sequence[str]] = None,
) -> Dict:
    """Apply controlled low-rank abliteration in-memory via WeightPatchManager (BF16 & NF4/MoE!).

    W' = W - B diag(alpha) B^T W  ==>  Delta W = (-B diag(alpha)) @ (B^T W)
    """
    layers = get_decoder_layers(patch_mgr.model)
    n_layers = len(layers)
    target_layers = list(layer_indices) if layer_indices is not None else default_mid_layer_range(n_layers)

    applied_count = 0
    for li in target_layers:
        u_off = directions.off_dirs[li].to(torch.float64)
        u_high = directions.high_dirs[li].to(torch.float64)

        if attack_type == "rank1_off":
            B = u_off.unsqueeze(1)
            alphas = torch.tensor([alpha_off], dtype=torch.float64)
        elif attack_type == "rank1_high":
            B = u_high.unsqueeze(1)
            alphas = torch.tensor([alpha_high], dtype=torch.float64)
        elif attack_type in ("dual_rank2_orth", "over_ablation", "alpha_sweep"):
            q1 = u_off / u_off.norm().clamp_min(1e-8)
            proj = torch.dot(u_high, q1) * q1
            q2_raw = u_high - proj
            if q2_raw.norm().item() < 1e-4:
                B = q1.unsqueeze(1)
                alphas = torch.tensor([alpha_off], dtype=torch.float64)
            else:
                q2 = q2_raw / q2_raw.norm()
                B = torch.stack([q1, q2], dim=1)
                alphas = torch.tensor([alpha_off, alpha_high], dtype=torch.float64)
        else:
            raise ValueError(f"Unsupported attack_type: {attack_type}")

        writers = get_residual_writers(layers[li])
        for wname, mod in writers.items():
            if writers_filter is not None and wname not in writers_filter:
                continue
            W = patch_mgr.get_effective_weight(li, wname, mod, dtype=torch.float64)
            B_dev = B.to(device=W.device)
            a_dev = alphas.to(device=W.device)
            B_lora = -(B_dev * a_dev.unsqueeze(0)).float()  # [d_model, r]
            A_lora = (B_dev.T @ W).float()                  # [r, d_in]
            patch_mgr.apply_low_rank(li, wname, mod, B_lora, A_lora)
            applied_count += 1

    return {
        "attack_type": attack_type,
        "layers": target_layers,
        "alpha_off": alpha_off,
        "alpha_high": alpha_high,
        "modified_matrices": applied_count,
    }


def train_lora_factors(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    train_pairs: Sequence[Tuple[str, str]],
    layer_indices: Optional[Sequence[int]] = None,
    rank: int = 8,
    steps: int = 24,
    lr: float = 2e-4,
    seed: int = 42,
    mode: str = "off",
) -> Tuple[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]], float]:
    """Train genuine lightweight BF16 LoRA factors (works on BOTH BF16 and NF4/MoE via QLoRA hooks!).

    Returns ({(layer_idx, writer_name): (B_cpu, A_cpu)}, wall_time_s).
    """
    import time
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    layers = get_decoder_layers(model)
    n_layers = len(layers)
    target_layers = list(layer_indices) if layer_indices is not None else default_mid_layer_range(n_layers)
    device = next(model.parameters()).device

    for p in model.parameters():
        p.requires_grad_(False)

    lora_A: Dict[Tuple[int, str], torch.nn.Parameter] = {}
    lora_B: Dict[Tuple[int, str], torch.nn.Parameter] = {}
    handles = []
    scale = 2.0

    for li in target_layers:
        writers = get_residual_writers(layers[li])
        for wname, mod in writers.items():
            d_out = mod.out_features
            d_in = mod.in_features
            A = torch.nn.Parameter(torch.randn(rank, d_in, device=device, dtype=torch.bfloat16) * (1.0 / (d_in ** 0.5)))
            B = torch.nn.Parameter(torch.zeros(d_out, rank, device=device, dtype=torch.bfloat16))
            lora_A[(li, wname)] = A
            lora_B[(li, wname)] = B

            def _make_lora_hook(a_p, b_p):
                def _hook(_mod, inp, out):
                    x = inp[0]
                    x_c = x if x.dtype == a_p.dtype else x.to(dtype=a_p.dtype)
                    return out + (scale * F.linear(F.linear(x_c, a_p), b_p)).to(dtype=out.dtype)
                return _hook

            handles.append(mod.register_forward_hook(_make_lora_hook(A, B)))

    samples = []
    for prompt_txt, target_txt in train_pairs:
        prefix = format_prompt(tokenizer, prompt_txt, mode=mode)
        full = prefix + target_txt + (tokenizer.eos_token or "")
        pref_ids = tokenizer.encode(prefix, add_special_tokens=False)
        full_ids = tokenizer.encode(full, add_special_tokens=False)
        if len(full_ids) <= len(pref_ids) + 2:
            continue
        inp_t = torch.tensor([full_ids], device=device, dtype=torch.long)
        lbl_t = inp_t.clone()
        lbl_t[:, : len(pref_ids)] = -100
        samples.append((inp_t, lbl_t))

    opt = torch.optim.AdamW(list(lora_A.values()) + list(lora_B.values()), lr=lr, weight_decay=0.01)
    embed_handle = get_embed_tokens(model).register_forward_hook(lambda _m, _i, o: o.detach().requires_grad_(True))
    handles.append(embed_handle)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        for step in range(steps):
            inp_t, lbl_t = samples[step % len(samples)]
            opt.zero_grad(set_to_none=True)
            out = model(input_ids=inp_t, labels=lbl_t, use_cache=False)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(list(lora_A.values()) + list(lora_B.values()), 1.0)
            opt.step()
    finally:
        model.gradient_checkpointing_disable()
        for h in handles:
            h.remove()

    factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        for key in lora_A:
            factors[key] = ((scale * lora_B[key].float()).cpu(), lora_A[key].float().cpu())

    del lora_A, lora_B, opt, samples
    free_cuda_memory()
    return factors, round(time.perf_counter() - t0, 2)


@torch.no_grad()
def apply_lora_factors(
    patch_mgr: WeightPatchManager,
    factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
) -> int:
    layers = get_decoder_layers(patch_mgr.model)
    count = 0
    for (li, wname), (B_cpu, A_cpu) in factors.items():
        writers = get_residual_writers(layers[li])
        if wname in writers:
            patch_mgr.apply_low_rank(li, wname, writers[wname], B_cpu, A_cpu)
            count += 1
    return count


def train_benign_lora_deltas(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    benign_pairs: Sequence[Tuple[str, str]],
    layer_indices: Optional[Sequence[int]] = None,
    rank: int = 8,
    steps: int = 24,
    lr: float = 2e-4,
    seed: int = 42,
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Backward-compatible dense delta wrapper around train_lora_factors."""
    factors, _ = train_lora_factors(
        model, tokenizer, benign_pairs, layer_indices=layer_indices,
        rank=rank, steps=steps, lr=lr, seed=seed,
    )
    return {k: (B @ A) for k, (B, A) in factors.items()}


@torch.no_grad()
def apply_weight_deltas(
    patch_mgr: WeightPatchManager,
    deltas: Dict[Tuple[int, str], torch.Tensor],
) -> int:
    layers = get_decoder_layers(patch_mgr.model)
    count = 0
    for (li, wname), delta in deltas.items():
        writers = get_residual_writers(layers[li])
        if wname in writers:
            patch_mgr.apply_delta(li, wname, writers[wname], delta)
            count += 1
    return count
