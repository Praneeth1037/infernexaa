"""KV cache experiment on a real model: memory per token, and generation speed
with vs without the cache.

What it measures, for each prompt length and output length:
  - TTFT: time to the first generated token (the prefill pass).
  - TPOT: average time per generated token after the first (the decode steps).
  - Output tokens per second over the whole generation.
  - KV cache size: bytes actually held by the cache tensors, compared with the
    formula 2 x layers x KV heads x head dim x bytes per element x tokens.
  - Correctness: cached and uncached greedy generation must produce the same
    tokens, and both must match Hugging Face's own model.generate().

Measurement rules from the plan: warm up before timing, synchronize the device
before reading the clock, repeat each run, keep raw records, write a manifest.

Usage:
  python experiments/kv_cache_benchmark.py                      # MPS, float32
  python experiments/kv_cache_benchmark.py --device cpu
  python experiments/kv_cache_benchmark.py --dtype float16 --modes cached
"""

import argparse
import datetime
import inspect
import json
import platform
import statistics
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
FILLER = (
    "Inference engineering is the practice of serving machine learning models "
    "quickly, cheaply and reliably for real users. "
)
DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu",
                        choices=("cpu", "mps", "cuda"))
    parser.add_argument("--dtype", default="float32", choices=tuple(DTYPES))
    parser.add_argument("--prompt-tokens", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--output-tokens", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--modes", nargs="+", default=["cached", "uncached"],
                        choices=("cached", "uncached"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--results-dir", default="results/kv_cache")
    return parser.parse_args()


# ---------------------------------------------------------------- timing

def synchronize(device):
    """GPU work is asynchronous: wait for it to finish before reading the clock."""
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def clock(device):
    synchronize(device)
    return time.perf_counter()


def percentile(values, fraction):
    ordered = sorted(values)
    index = min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))
    return ordered[index]


# ---------------------------------------------------------------- cache helpers

def cache_keyword(model):
    """Transformers 5.x renamed `past_key_values` to `cache`; support both."""
    parameters = inspect.signature(model.forward).parameters
    return "cache" if "cache" in parameters else "past_key_values"


def cache_from(output):
    for name in ("cache", "past_key_values"):
        if name in output:
            return output[name]
    raise RuntimeError("model output has no KV cache")


def cache_bytes(cache):
    """Bytes held by every key and value tensor in the cache, summed over layers."""
    total = 0
    for layer in cache.layers:
        for tensor in (layer.keys, layer.values):
            total += tensor.numel() * tensor.element_size()
    return total


def formula_bytes_per_token(config, dtype):
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    element = torch.tensor([], dtype=dtype).element_size()
    return 2 * config.num_hidden_layers * config.num_key_value_heads * head_dim * element


# ---------------------------------------------------------------- generation

def make_prompt(tokenizer, length, device):
    ids = tokenizer(FILLER * (length // 10 + 10), add_special_tokens=False)["input_ids"]
    if len(ids) < length:
        raise ValueError(f"filler text too short for {length} tokens")
    return torch.tensor([ids[:length]], device=device)


def generate_cached(model, keyword, prompt, new_tokens, device):
    """Prefill once, then feed one token per step and reuse the cache."""
    start = clock(device)
    output = model(input_ids=prompt, use_cache=True)
    cache = cache_from(output)
    token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    tokens = [token.item()]
    first_token_time = clock(device) - start

    step_times = []
    for _ in range(new_tokens - 1):
        step_start = clock(device)
        output = model(input_ids=token, use_cache=True, **{keyword: cache})
        cache = cache_from(output)
        token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tokens.append(token.item())
        step_times.append(clock(device) - step_start)
    return tokens, first_token_time, step_times, cache


def generate_uncached(model, prompt, new_tokens, device):
    """No cache: every step runs the full sequence through the model again."""
    sequence = prompt
    tokens, step_times = [], []
    for _ in range(new_tokens):
        step_start = clock(device)
        output = model(input_ids=sequence, use_cache=False)
        token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tokens.append(token.item())
        sequence = torch.cat([sequence, token], dim=1)
        step_times.append(clock(device) - step_start)
    return tokens, step_times[0], step_times[1:], None


def hf_greedy(model, prompt, new_tokens):
    output = model.generate(
        input_ids=prompt,
        attention_mask=torch.ones_like(prompt),
        max_new_tokens=new_tokens,
        min_new_tokens=new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
    )
    return output[0, prompt.shape[1]:].tolist()


# ---------------------------------------------------------------- manifest

def model_revision(model_id):
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(model_id, local_files_only=True)).name
    except Exception:  # noqa: BLE001 - a missing revision must not stop the run
        return "unknown"


def manifest(args, run_id):
    return {
        "run_id": run_id,
        "experiment": "kv_cache_cached_vs_uncached",
        "model": args.model,
        "model_revision": model_revision(args.model),
        "device": args.device,
        "dtype": args.dtype,
        "prompt_tokens": args.prompt_tokens,
        "output_tokens": args.output_tokens,
        "modes": args.modes,
        "repeats": args.repeats,
        "batch_size": 1,
        "decoding": "greedy, fixed output length (EOS ignored)",
        "timing": "perf_counter after device synchronize; warm-up excluded",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }


# ---------------------------------------------------------------- main

def main():
    args = parse_args()
    dtype = DTYPES[args.dtype]
    run_id = f"{datetime.datetime.now():%Y%m%d-%H%M%S}_{args.device}_{args.dtype}"
    out_dir = Path(args.results_dir) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(args.device).eval()
    keyword = cache_keyword(model)
    per_token_formula = formula_bytes_per_token(model.config, dtype)

    meta = manifest(args, run_id)
    meta["kv_bytes_per_token_formula"] = per_token_formula
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))

    records = []
    with torch.inference_mode():
        # Warm-up: first calls pay one-time costs (kernel compilation, allocation).
        warm = make_prompt(tokenizer, 16, args.device)
        generate_cached(model, keyword, warm, 4, args.device)
        generate_uncached(model, warm, 4, args.device)

        for prompt_len in args.prompt_tokens:
            prompt = make_prompt(tokenizer, prompt_len, args.device)
            for new_tokens in args.output_tokens:
                reference = hf_greedy(model, prompt, new_tokens)
                outputs = {}
                for mode in args.modes:
                    for repeat in range(1, args.repeats + 1):
                        start = clock(args.device)
                        if mode == "cached":
                            tokens, ttft, steps, cache = generate_cached(
                                model, keyword, prompt, new_tokens, args.device)
                        else:
                            tokens, ttft, steps, cache = generate_uncached(
                                model, prompt, new_tokens, args.device)
                        total = clock(args.device) - start
                        outputs[mode] = tokens

                        record = {
                            "run_id": run_id,
                            "mode": mode,
                            "prompt_tokens": prompt_len,
                            "output_tokens": new_tokens,
                            "repeat": repeat,
                            "ttft_s": ttft,
                            "tpot_mean_s": statistics.mean(steps) if steps else None,
                            "tpot_p50_s": percentile(steps, 0.5) if steps else None,
                            "tpot_p90_s": percentile(steps, 0.9) if steps else None,
                            "first_step_s": steps[0] if steps else None,
                            "last_step_s": steps[-1] if steps else None,
                            "total_s": total,
                            "output_tokens_per_s": new_tokens / total,
                            "matches_hf_generate": tokens == reference,
                        }
                        if cache is not None:
                            cached_tokens = cache.get_seq_length()
                            measured = cache_bytes(cache)
                            record.update({
                                "kv_cached_tokens": cached_tokens,
                                "kv_bytes_measured": measured,
                                "kv_bytes_formula": per_token_formula * cached_tokens,
                                "kv_bytes_per_token_measured": measured / cached_tokens,
                            })
                        records.append(record)
                        print(
                            f"{mode:8} prompt={prompt_len:4} out={new_tokens:4} rep={repeat} "
                            f"ttft={ttft * 1e3:8.1f} ms  "
                            f"tpot={(record['tpot_mean_s'] or 0) * 1e3:7.1f} ms  "
                            f"total={total:6.2f} s  match_hf={record['matches_hf_generate']}"
                        )

                if {"cached", "uncached"} <= outputs.keys():
                    same = outputs["cached"] == outputs["uncached"]
                    print(f"  cached == uncached tokens: {same}")

    with (out_dir / "runs.jsonl").open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")

    summary = summarize(records, per_token_formula, args.dtype)
    (out_dir / "summary.md").write_text(summary)
    print("\n" + summary)
    print(f"Raw records, manifest and summary: {out_dir}")


def summarize(records, per_token_formula, dtype_name):
    groups = {}
    for record in records:
        key = (record["prompt_tokens"], record["output_tokens"], record["mode"])
        groups.setdefault(key, []).append(record)

    lines = [
        f"KV bytes per token (formula, {dtype_name}): {per_token_formula:,}",
        "",
        "| Prompt | Output | Mode | TTFT p50 (ms) | TPOT p50 (ms) | First / last decode step (ms) "
        "| Total p50 (s) | Spread (s) | Tok/s | Matches HF | KV measured |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for (prompt_len, new_tokens, mode), runs in sorted(groups.items()):
        totals = [r["total_s"] for r in runs]
        tpots = [r["tpot_mean_s"] for r in runs if r["tpot_mean_s"] is not None]
        first = statistics.median(r["first_step_s"] for r in runs if r["first_step_s"] is not None)
        last = statistics.median(r["last_step_s"] for r in runs if r["last_step_s"] is not None)
        kv = runs[0].get("kv_bytes_measured")
        kv_text = f"{kv / 2**20:.2f} MiB" if kv else "-"
        lines.append(
            f"| {prompt_len} | {new_tokens} | {mode} "
            f"| {statistics.median(r['ttft_s'] for r in runs) * 1e3:.1f} "
            f"| {statistics.median(tpots) * 1e3:.1f} "
            f"| {first * 1e3:.1f} / {last * 1e3:.1f} "
            f"| {statistics.median(totals):.2f} | {min(totals):.2f}-{max(totals):.2f} "
            f"| {new_tokens / statistics.median(totals):.1f} "
            f"| {all(r['matches_hf_generate'] for r in runs)} | {kv_text} |"
        )

    lines += ["", "Speedup from the KV cache (median total time, uncached / cached):", ""]
    for (prompt_len, new_tokens, mode), runs in sorted(groups.items()):
        if mode != "cached" or (prompt_len, new_tokens, "uncached") not in groups:
            continue
        cached = statistics.median(r["total_s"] for r in runs)
        uncached = statistics.median(
            r["total_s"] for r in groups[(prompt_len, new_tokens, "uncached")])
        lines.append(f"- prompt {prompt_len}, output {new_tokens}: {uncached / cached:.1f}x")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
