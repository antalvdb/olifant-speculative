#!/usr/bin/env python
"""Plain greedy decoding against Olifant speculative decoding with the
generation method published on the Hub (antalvdb/olifant-speculative-ibases),
for a Hugging Face model on a GPU.

    python colab/hf_generate_bench.py --prompts snellius/benchmark_prompts.json \
        --task legal --n-prompts 50 --k 3 5 8 --output results/hf_legal.csv

Also times a forward pass over 1..32 new tokens (--width), the cost that
decides whether speculation pays.
"""
import argparse, csv, json, statistics, time
from pathlib import Path

import torch

SUBFOLDER = {"legal": "olifant-eurlex", "medical": "olifant-pubmed", "general_text": "olifant-fineweb"}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Mistral-7B-v0.1")
    ap.add_argument("--four-bit", action="store_true", help="load in 4-bit (for 16 GB cards)")
    ap.add_argument("--prompts", default="snellius/benchmark_prompts.json")
    ap.add_argument("--task", default="legal")
    ap.add_argument("--n-prompts", type=int, default=50)
    ap.add_argument("--max-tokens", type=int, default=100)
    ap.add_argument("--k", nargs="+", type=int, default=[3, 5, 8])
    ap.add_argument("--olifant", default="antalvdb/olifant-speculative-ibases")
    ap.add_argument("--width", action="store_true", help="only time passes of different widths")
    ap.add_argument("--output", default="results/hf_generate.csv")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    tok = AutoTokenizer.from_pretrained(args.model)
    kw = dict(torch_dtype=torch.float16, device_map="auto")
    if args.four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw).eval()
    device = next(model.parameters()).device

    if args.width:
        ctx = tok("The Commission shall adopt implementing acts laying down the rules. " * 12,
                  return_tensors="pt").input_ids.to(device)
        filler = tok("of the European Parliament and of the Council on the protection of natural "
                     "persons with regard to the processing of personal data and on the free movement",
                     add_special_tokens=False, return_tensors="pt").input_ids.to(device)
        base = None
        with torch.no_grad():
            for width in [1, 2, 3, 4, 5, 6, 8, 11, 16, 32]:
                times = []
                for rep in range(12):
                    cache = model(ctx, past_key_values=DynamicCache(), use_cache=True).past_key_values
                    sync(device)
                    t = time.perf_counter()
                    model(filler[:, :width], past_key_values=cache, use_cache=True)
                    sync(device)
                    if rep >= 2:
                        times.append(time.perf_counter() - t)
                ms = statistics.median(times) * 1000
                base = base or ms
                print(f"width {width:>3}: {ms:7.1f} ms/pass  {ms / base:5.2f}x width-1", flush=True)
        return

    rows = [r for r in json.load(open(args.prompts)) if r["task"] == args.task][:args.n_prompts]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["task", "prompt_id", "k", "tokens_per_second", "new_tokens", "seconds",
              "acceptance_rate", "tokens_per_step", "identical_to_plain"]
    fh = open(out, "w", newline="")
    writer = csv.DictWriter(fh, fieldnames=fields)
    writer.writeheader()

    def run(ids, k):
        sync(device)
        t = time.perf_counter()
        if k == 0:
            seq = model.generate(ids, max_new_tokens=args.max_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
            stats = {}
        else:
            seq, stats = model.generate(
                ids, max_new_tokens=args.max_tokens, do_sample=False,
                custom_generate=args.olifant, olifant_subfolder=SUBFOLDER[args.task],
                num_draft_tokens=k, return_stats=True, tokenizer=tok, trust_remote_code=True)
        sync(device)
        return seq[0, ids.shape[1]:].tolist(), time.perf_counter() - t, stats

    warm = tok(rows[0]["prompt"], return_tensors="pt").input_ids.to(device)
    for k in [0] + args.k:   # warm-up; the first speculative call loads the Olifant model
        run(warm, k)
    for i, r in enumerate(rows):
        ids = tok(r["prompt"], return_tensors="pt").input_ids.to(device)
        ref = None
        for k in [0] + args.k:
            new, secs, stats = run(ids, k)
            ref = new if k == 0 else ref
            writer.writerow(dict(
                task=args.task, prompt_id=r["id"], k=k, tokens_per_second=len(new) / secs,
                new_tokens=len(new), seconds=secs, acceptance_rate=stats.get("acceptance_rate", ""),
                tokens_per_step=stats.get("tokens_per_step", ""),
                identical_to_plain="" if k == 0 else int(new == ref)))
        fh.flush()
        print(f"{args.task} {i + 1}/{len(rows)} {r['id']}", flush=True)
    fh.close()

    data = list(csv.DictReader(open(out)))
    plain = {r["prompt_id"]: float(r["tokens_per_second"]) for r in data if r["k"] == "0"}
    print(f"{args.task}: {len(plain)} prompts; plain median {statistics.median(plain.values()):.1f} tok/s")
    for k in args.k:
        v = [r for r in data if r["k"] == str(k)]
        sp = [float(r["tokens_per_second"]) / plain[r["prompt_id"]] for r in v]
        print(f"  k={k}: speedup median {statistics.median(sp):.2f}x | faster {sum(s > 1 for s in sp)}/{len(v)}"
              f" | acceptance {statistics.mean(float(r['acceptance_rate']) for r in v):.1%}"
              f" | identical {sum(int(r['identical_to_plain']) for r in v)}/{len(v)}")


if __name__ == "__main__":
    main()
