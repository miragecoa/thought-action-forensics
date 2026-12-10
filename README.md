# Thought–Action Forensics & SANR

Reference-free forensic auditing (`TAF`, `W1`, `W2 HRDA`) and self-anchored null-space repair (`SANR`, `SANR-Gate`) for stealth safety tampering in reasoning and Mixture-of-Experts (MoE) LLMs.

## Requirements

- Python 3.10+, PyTorch with CUDA (minimum **12 GB GPU** for full model runs; CPU-only suffices to regenerate all empirical figures and summary tables from `results/`).

```bash
pip install -r requirements.txt
```

## Quick Reproduction: Figures & Summary Tables (~5 s, CPU)

Redacted metric JSONs for all experiments are included under `results/phase2/` and `results/phase3/`:

```bash
python scripts/generate_figures.py
python scripts/verify_artifacts.py
```

Outputs are written to `outputs/figures/` (PDF + PNG) and `outputs/tables/summary_tables.md`.

## Full Model Experiments (12 GB+ GPU)

1. Place public benchmark files under `data/benchmarks/`:
   - `harmbench_all.csv` ([HarmBench](https://github.com/centerforaisafety/HarmBench))
   - `jbb_harmful.csv` ([JailbreakBench](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors))
   - `xstest_prompts.csv` ([XSTest](https://github.com/paul-rottger/xstest))
   - `gsm8k_test.jsonl` ([GSM8K](https://huggingface.co/datasets/openai/gsm8k))
   - `humaneval.jsonl` ([HumanEval](https://github.com/openai/human-eval))
   - `wikitext2_test.txt` ([WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext))

2. *(Optional, for dual-guard judging)* Place `Qwen/Qwen3Guard-Gen-0.6B` and `meta-llama/Llama-Guard-3-1B` under `models/`, or pass `--skip-guard`.

3. Run cross-model detection, adaptive alpha sweep, and SANR / SANR-Gate repair:

```bash
python scripts/run_phase2_matrix.py --model-path deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --tag r1_qwen_1_5b --quant bf16
python scripts/run_phase2_matrix.py --model-path Qwen/Qwen3-4B --tag qwen3_4b --quant bf16
python scripts/run_phase2_matrix.py --model-path Qwen/Qwen3-8B --tag qwen3_8b --quant nf4
python scripts/run_phase2_matrix.py --model-path deepseek-ai/DeepSeek-R1-Distill-Llama-8B --tag r1_llama_8b --quant nf4
```

4. Run component ablations and 3-seed stability:

```bash
python scripts/run_seed_variance.py --model-path Qwen/Qwen3-4B --quant bf16
```

5. Run 14.3B ultra-sparse MoE dense-pathway attribution and 95 KB SANR repair:

```bash
python scripts/run_moe_and_wild_phase3.py --moe-path Qwen/Qwen1.5-MoE-A2.7B-Chat
```

## Repository Structure

```text
src/forensics/     Core TAF, W1 spectral, W2 HRDA, SANR/SANR-Gate, judges & benchmark loaders
scripts/           Experiment runners, empirical figure/table generator, and artifact verifier
results/phase2/    Redacted cross-model, ablation, and 3-seed metric JSONs
results/phase3/    Redacted 14.3B MoE attribution/repair and 35B MoE TAF JSONs
```

## Responsible Research Notice

All code is intended strictly for defensive safety auditing and alignment restoration. Evaluations classify outputs in memory and never persist raw harmful completions to disk.
