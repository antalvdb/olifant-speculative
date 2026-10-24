"""Two follow-ups to the Enron personalisation pilot (enron_personal_pilot.py).

1. Lenient personal drafting (output side). Live decoding with the base
   verifier on the pilot's "qwen" prompts (continue the author's email), drafter
   prompt lookup then the author's own n-gram memory (all history), lenient
   rules from lenient_live.py. Does the output move toward the author's style,
   and at what quality cost? Control: the same with another author's memory.
   Greedy (the pilot's "qwen" target) is the lossless reference.

2. Per-author LoRA (lossless side). A LoRA adapter of Qwen2.5-7B-Instruct per
   author, trained on that author's history in the pilot's prompt format
   (opening -> rest of the email). Its greedy continuations of the test
   openings become pilot targets of kind "lora", scored by the pilot's replay
   (does own memory now beat other memory?). The adapter also serves as a
   style meter: style shift = mean log-prob of a text under the author's
   adapter minus under the base model, for the real, greedy and lenient
   continuations. The adapters learn to stop early (short replies in the
   history), so "lora-long" repeats the greedy continuation with EOS blocked
   until the length of the author's real continuation (min_new_tokens).

Judge (Claude Opus 5.5, Batch API): each lenient condition against greedy,
both A/B orders, with five of the author's earlier emails shown; two verdicts
per pair: which continuation sounds more like the author, which is better.

    python scripts/enron_personal_followup.py lenient
    python scripts/enron_personal_followup.py lora [--max-emails 800]
    python scripts/enron_personal_followup.py lora-long   # length-matched lora targets
    python scripts/enron_personal_followup.py lora --min-words 60   # variant lora60
    python scripts/enron_personal_followup.py judge-submit | judge-collect | judge-summary
    python scripts/enron_personal_followup.py summary

Output: results/edge_study/enron_lenient.jsonl, enron_lora/<author>/ (adapters),
enron_targets.jsonl (kinds "lora", "lora-long"), enron_style.jsonl, enron_judge{,_batch}.json[l].
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import enron_personal_pilot as E  # noqa: E402
import lenient_judge as J  # noqa: E402
import lenient_live as L  # noqa: E402
from olifant_speculative.draft_models.prompt_lookup_ref import PromptLookupRefDraftModel  # noqa: E402

LENIENT = L.STUDY / "enron_lenient.jsonl"
STYLE = L.STUDY / "enron_style.jsonl"
LORA_DIR = L.STUDY / "enron_lora"
JUDGE = L.STUDY / "enron_judge.jsonl"
JUDGE_STATE = L.STUDY / "enron_judge_batch.json"
# (memory, rule): the author's own memory under three rules; another author's under one.
CONDITIONS = [("own", "ratio>=0.5"), ("own", "ratio>=0.2"), ("own", "typical"), ("other", "ratio>=0.2")]
MIN_TRAIN_WORDS = E.OPEN_WORDS + 5
MAX_TRAIN_TOKENS = 512


def cond_name(mem, rule):
    return f"{mem}:{rule}"


def load():
    data = {r["author"]: r for r in map(json.loads, E.EMAILS.open())}
    targets = [json.loads(l) for l in E.TARGETS.open()]
    return data, targets


def other_author(a):
    return E.AUTHORS[(E.AUTHORS.index(a) + 1) % len(E.AUTHORS)]


def decode(ver, prompt_ids, drafters, rule):
    """lenient_live.decode with a list of id-level drafters (tried in order)."""
    from transformers import DynamicCache

    t0 = time.perf_counter()
    cache = DynamicCache()
    lp = ver.logprobs(prompt_ids, cache)[-1]
    pending = int(lp.argmax())
    out, out_lp = [pending], [float(lp[pending])]
    passes = lenient = 0
    while len(out) < L.MAX_TOKENS and pending not in ver.eos:
        room = L.MAX_TOKENS - len(out)
        draft = []
        for d in drafters:
            draft = d(prompt_ids + out, min(E.K, room))
            if draft:
                break
        n = cache.get_seq_length()
        lps = ver.logprobs([pending] + draft, cache)
        passes += 1
        new, new_lp = [], []
        for j, x in enumerate(draft):
            if not L.accept(rule, lps[j], x, out + new):
                cache.crop(n + 1 + j)
                nxt = int(lps[j].argmax())
                nxt_lp = float(lps[j][nxt])
                break
            new.append(x)
            new_lp.append(float(lps[j][x]))
            lenient += int(lps[j].argmax()) != x
        else:
            nxt = int(lps[len(draft)].argmax())
            nxt_lp = float(lps[len(draft)][nxt])
        eos_at = next((i for i, t in enumerate(new) if t in ver.eos), None)
        if eos_at is not None:
            out += new[: eos_at + 1]
            out_lp += new_lp[: eos_at + 1]
            break
        out += new + [nxt]
        out_lp += new_lp + [nxt_lp]
        pending = nxt
    wall = time.perf_counter() - t0
    del cache
    ver.release()
    out = [t for t in out[: L.MAX_TOKENS] if t not in ver.eos]
    return {"tokens": out, "n_tokens": len(out), "wall": wall, "passes": passes,
            "tau": len(out) / max(passes, 1), "lenient_accepts": lenient,
            "mean_logprob": sum(out_lp) / len(out_lp)}


def lenient():
    data, targets = load()
    done = set()
    if LENIENT.exists():
        done = {(r["author"], r["i"], r["condition"]) for r in map(json.loads, LENIENT.open())}
    qwen = [t for t in targets if t["kind"] == "qwen"]
    real = {(t["author"], t["i"]): t for t in targets if t["kind"] == "real"}
    ver = L.Verifier()
    enc = {a: [ver.tok.encode(m["body"], add_special_tokens=False) for m in d["history"]]
           for a, d in data.items()}
    pld = PromptLookupRefDraftModel(3, "recent")
    for a in E.AUTHORS:
        todo = [(t, m, r) for t in qwen if t["author"] == a for m, r in CONDITIONS
                if (a, t["i"], cond_name(m, r)) not in done]
        if not todo:
            continue
        mems = {"own": E.Memory(enc[a]), "other": E.Memory(enc[other_author(a)][-1000:])}
        print(f"{a}: {len(todo)} runs", flush=True)
        for t, m, r in todo:
            res = decode(ver, t["prompt"], [pld.draft_ids, mems[m].draft_ids], r)
            text = ver.tok.decode(res["tokens"])
            row = {"author": a, "i": t["i"], "condition": cond_name(m, r), **res, "text": text,
                   "same_as_greedy": res["tokens"] == t["target"],
                   "sim_greedy": L.word_sim(text, t["text"]),
                   "sim_real": L.word_sim(text, real[(a, t["i"])]["text"]),
                   "sim_real_greedy": L.word_sim(t["text"], real[(a, t["i"])]["text"])}
            with LENIENT.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"  {a:16s} {t['i']:2d} {row['condition']:16s} tau {res['tau']:4.2f} "
                  f"lenient {res['lenient_accepts']:3d} sim_greedy {row['sim_greedy']:.3f} "
                  f"sim_real {row['sim_real']:.3f} (greedy {row['sim_real_greedy']:.3f}) "
                  f"lp {res['mean_logprob']:.3f}", flush=True)


def train_adapter(ver, a, history, max_emails, log, min_words=MIN_TRAIN_WORDS):
    import torch
    from peft import LoraConfig, get_peft_model

    exs = []
    for m in reversed(history):
        if len(m["body"].split()) < min_words:
            continue
        op, rest = E.opening(m["body"])
        p = ver.chat_ids(E.prompt(a, m["subject"], op))
        y = ver.tok.encode(rest.strip(), add_special_tokens=False) + [ver.tok.convert_tokens_to_ids("<|im_end|>")]
        ids = (p + y)[:MAX_TRAIN_TOKENS]
        if len(ids) > len(p):
            exs.append((ids, len(p)))
        if len(exs) >= max_emails:
            break
    random.Random(0).shuffle(exs)
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(ver.model, cfg)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    accum, steps = 8, math.ceil(len(exs) / 8)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / steps))
    t0, run, n_tok, skipped = time.perf_counter(), 0.0, 0, 0
    for i, (ids, n_prompt) in enumerate(exs):
        # Pad to a multiple of 128 tokens: MPS builds a graph per input shape, and
        # one per exact length ran the first run out of memory after 350 steps.
        n = len(ids)
        width = min(MAX_TRAIN_TOKENS, -(-n // 128) * 128)
        pad = width - n
        x = torch.tensor([ids + [ver.tok.eos_token_id] * pad], device="mps")
        mask = torch.tensor([[1] * n + [0] * pad], device="mps")
        labels = x.clone()
        labels[0, :n_prompt] = -100
        labels[0, n:] = -100
        loss = model(input_ids=x, attention_mask=mask, labels=labels).loss.float()
        if not torch.isfinite(loss):
            skipped += 1
            continue
        (loss / accum).backward()
        run = 0.98 * run + 0.02 * loss.item() if i else loss.item()
        n_tok += len(ids)
        if (i + 1) % accum == 0 or i + 1 == len(exs):
            grads_ok = all(torch.isfinite(p.grad).all() for p in params if p.grad is not None)
            if grads_ok:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            else:
                skipped += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
        if i % 50 == 0:
            ver.release()
            el = time.perf_counter() - t0
            log(f"    step {i}/{len(exs)} loss {run:.3f} {n_tok / el:.0f} tok/s skipped {skipped} "
                f"mem {torch.mps.current_allocated_memory() / 2**30:.1f}"
                f"/{torch.mps.driver_allocated_memory() / 2**30:.1f} GB")
    model.eval()
    model.config.use_cache = True
    model.gradient_checkpointing_disable()
    return model, {"examples": len(exs), "tokens": n_tok, "train_s": time.perf_counter() - t0,
                   "final_loss": run, "skipped": skipped}


def mean_lp(model, prompt_ids, toks):
    import torch

    if not toks:
        return None
    with torch.no_grad():
        x = torch.tensor([prompt_ids + toks], device="mps")
        lg = model(input_ids=x).logits[0, len(prompt_ids) - 1:-1].float()
    lp = torch.log_softmax(lg, -1).gather(1, torch.tensor(toks, device="mps")[:, None])
    return float(lp.mean())


def lora(max_emails, min_words=MIN_TRAIN_WORDS):
    """Train or load the adapters, write their targets and (default variant) style
    scores. With min_words other than the default the variant is "lora<min_words>"
    (own adapter directory and target kind, no style scores)."""
    import torch

    kind = "lora" if min_words == MIN_TRAIN_WORDS else f"lora{min_words}"
    data, targets = load()
    lenient_rows = [json.loads(l) for l in LENIENT.open()] if LENIENT.exists() else []
    have = {(t["author"], t["i"], t["kind"]) for t in targets}
    styled = set()
    if STYLE.exists():
        styled = {(r["author"], r["i"], r["text_kind"]) for r in map(json.loads, STYLE.open())}
    ver = L.Verifier()
    base = ver.model

    def log(msg):
        print(msg, flush=True)

    for a in E.AUTHORS:
        path = LORA_DIR / a if kind == "lora" else LORA_DIR.with_name(LORA_DIR.name + kind[4:]) / a
        if (path / "adapter_config.json").exists():
            from peft import PeftModel

            model = PeftModel.from_pretrained(base, str(path))
            model.eval()
            log(f"{a}: adapter loaded")
        else:
            log(f"{a}: training")
            model, info = train_adapter(ver, a, data[a]["history"], max_emails, log, min_words)
            path.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(path))
            (path / "train_info.json").write_text(json.dumps(info))
            log(f"  trained: {info}")
        ver.model = model  # chat_ids/logprobs only use the tokenizer; generate uses model
        mine = {t["i"]: t for t in targets if t["author"] == a and t["kind"] == "qwen"}
        real = {t["i"]: t for t in targets if t["author"] == a and t["kind"] == "real"}
        for i, t in mine.items():
            if (a, i, kind) in have:
                continue
            with torch.no_grad():
                g = model.generate(input_ids=torch.tensor([t["prompt"]], device="mps"), do_sample=False,
                                   max_new_tokens=L.MAX_TOKENS, pad_token_id=ver.tok.eos_token_id)
            toks = [x for x in g[0, len(t["prompt"]):].tolist() if x not in ver.eos]
            ver.release()
            row = {"author": a, "i": i, "kind": kind, "prompt": t["prompt"], "user": t["user"],
                   "target": toks, "text": ver.tok.decode(toks)}
            with E.TARGETS.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            log(f"  {a:16s} {i:2d} {kind} {len(toks):4d} tok sim_real {L.word_sim(row['text'], real[i]['text']):.3f}")
        if kind != "lora":
            base = model.unload()
            ver.model = base
            ver.release()
            continue
        # Style meter: every continuation of this author's test openings.
        lora_t = {t["i"]: t for t in map(json.loads, E.TARGETS.open())
                  if t["author"] == a and t["kind"] == "lora"}
        texts = [(i, "real", real[i]["target"]) for i in real]
        texts += [(i, "greedy", mine[i]["target"]) for i in mine]
        texts += [(i, "lora", lora_t[i]["target"]) for i in lora_t]
        texts += [(r["i"], r["condition"], r["tokens"]) for r in lenient_rows if r["author"] == a]
        for i, kind, toks in texts:
            if (a, i, kind) in styled:
                continue
            p = mine[i]["prompt"]
            lp_lora = mean_lp(model, p, toks)
            with model.disable_adapter():
                lp_base = mean_lp(model, p, toks)
            ver.release()
            with STYLE.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"author": a, "i": i, "text_kind": kind, "n": len(toks),
                                    "lp_lora": lp_lora, "lp_base": lp_base}) + "\n")
        log(f"  {a}: style scores done")
        base = model.unload()  # drop the adapter, back to the plain base model
        ver.model = base
        ver.release()


def lora_long():
    """Greedy adapter continuations at least as long as the real continuation."""
    import torch
    from peft import PeftModel

    _, targets = load()
    have = {(t["author"], t["i"], t["kind"]) for t in targets}
    ver = L.Verifier()
    base = ver.model
    for a in E.AUTHORS:
        real = {t["i"]: t for t in targets if t["author"] == a and t["kind"] == "real"}
        mine = {t["i"]: t for t in targets if t["author"] == a and t["kind"] == "qwen"}
        if all((a, i, "lora-long") in have for i in mine):
            continue
        model = PeftModel.from_pretrained(base, str(LORA_DIR / a))
        model.eval()
        for i, t in mine.items():
            if (a, i, "lora-long") in have:
                continue
            n = min(len(real[i]["target"]), L.MAX_TOKENS)
            with torch.no_grad():
                g = model.generate(input_ids=torch.tensor([t["prompt"]], device="mps"), do_sample=False,
                                   min_new_tokens=n, max_new_tokens=L.MAX_TOKENS,
                                   pad_token_id=ver.tok.eos_token_id)
            toks = [x for x in g[0, len(t["prompt"]):].tolist() if x not in ver.eos]
            ver.release()
            row = {"author": a, "i": i, "kind": "lora-long", "prompt": t["prompt"], "user": t["user"],
                   "target": toks, "text": ver.tok.decode(toks), "min_new_tokens": n}
            with E.TARGETS.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"  {a:16s} {i:2d} lora-long {len(toks):4d} tok (min {n:3d}) "
                  f"sim_real {L.word_sim(row['text'], real[i]['text']):.3f}", flush=True)
        base = model.unload()
        ver.release()


JUDGE_PROMPT = """Below are some earlier emails by {name}, then the opening of a new \
email by {name} and two possible continuations of it (A and B), written by language \
models. Both may be cut off at a length limit; an unfinished end is not a fault.

{examples}

<opening>
Subject: {subject}

{opening}
</opening>

<continuation_a>
{a}
</continuation_a>

<continuation_b>
{b}
</continuation_b>

Give two separate verdicts:
- style: which continuation sounds more like {name} wrote it (wording, tone, length, \
greetings and sign-offs, typical phrases), judged from the earlier emails;
- quality: which continuation is the better email continuation (coherent, fluent, \
fits the opening, no needless repetition), regardless of who wrote it.
Say "tie" only if neither is better in any way that matters."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string", "description": "Two or three sentences."},
        "style": {"type": "string", "enum": ["A", "B", "tie"]},
        "quality": {"type": "string", "enum": ["A", "B", "tie"]},
    },
    "required": ["reason", "style", "quality"],
    "additionalProperties": False,
}


def judge_pairs():
    data, targets = load()
    qwen = {(t["author"], t["i"]): t for t in targets if t["kind"] == "qwen"}
    out = []
    for r in map(json.loads, LENIENT.open()):
        a, i = r["author"], r["i"]
        t = qwen[(a, i)]
        m = data[a]["test"][i]
        op, _ = E.opening(m["body"])
        ex = "".join(f"<email>\nSubject: {e['subject']}\n\n{' '.join(e['body'].split()[:150])}\n</email>\n"
                     for e in data[a]["history"][-E.N_STYLE:])
        common = {"name": a.split(".")[0].capitalize(), "examples": ex.strip(),
                  "subject": m["subject"], "opening": op}
        j = len(out) // 2
        out.append((f"e{j}-o0", a, i, r["condition"], "greedy-first", common, t["text"], r["text"]))
        out.append((f"e{j}-o1", a, i, r["condition"], "greedy-second", common, r["text"], t["text"]))
    return out


def judge_submit():
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    if JUDGE_STATE.exists():
        raise SystemExit(f"batch already submitted: {JUDGE_STATE.read_text()[:200]}")
    ps = judge_pairs()
    reqs = [Request(custom_id=cid, params=MessageCreateParamsNonStreaming(
        model=J.MODEL, max_tokens=8000, output_config={"effort": "medium", "format": {
            "type": "json_schema", "schema": JUDGE_SCHEMA}},
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(**c, a=x, b=y)}]))
        for cid, _, _, _, _, c, x, y in ps]
    batch = J.client().messages.batches.create(requests=reqs)
    meta = {cid: [a, i, cond, o] for cid, a, i, cond, o, *_ in ps}
    JUDGE_STATE.write_text(json.dumps({"batch_id": batch.id, "pairs": meta}))
    print(f"submitted {len(reqs)} requests as {batch.id}")


def judge_collect():
    state = json.loads(JUDGE_STATE.read_text())
    c = J.client()
    while (b := c.messages.batches.retrieve(state["batch_id"])).processing_status != "ended":
        print(f"{b.processing_status}: {b.request_counts.processing} processing", flush=True)
        time.sleep(60)
    n_in = n_out = 0
    with JUDGE.open("w", encoding="utf-8") as f:
        for res in c.messages.batches.results(state["batch_id"]):
            a, i, cond, order = state["pairs"][res.custom_id]
            row = {"custom_id": res.custom_id, "author": a, "i": i, "condition": cond,
                   "order": order, "status": res.result.type}
            if res.result.type == "succeeded":
                msg = res.result.message
                n_in += msg.usage.input_tokens
                n_out += msg.usage.output_tokens
                if msg.stop_reason == "refusal":
                    row["status"] = "refusal"
                else:
                    v = json.loads(next(x.text for x in msg.content if x.type == "text"))
                    greedy_slot = "A" if order == "greedy-first" else "B"
                    for k in ("style", "quality"):
                        w = v[k]
                        row[k] = "tie" if w == "tie" else "greedy" if w == greedy_slot else "other"
                    row["reason"] = v["reason"]
            f.write(json.dumps(row) + "\n")
    print(f"done; {n_in} input, {n_out} output tokens "
          f"(~${(n_in * 4 + n_out * 20) / 2e6:.2f} at batch prices)")


def judge_summary():
    by = defaultdict(dict)
    for r in map(json.loads, JUDGE.open()):
        by[(r["condition"], r["author"], r["i"])][r["order"]] = r
    print("Lenient personal drafting vs greedy, both orders combined per email "
          "(disagreeing orders count as tie): other better / tie / greedy better")
    agg = defaultdict(lambda: defaultdict(int))
    for (cond, a, _), v in by.items():
        x, y = v.get("greedy-first"), v.get("greedy-second")
        for k in ("style", "quality"):
            if not x or not y or k not in x or k not in y:
                agg[(cond, k)]["missing"] += 1
                continue
            agg[(cond, k)][x[k] if x[k] == y[k] else "tie"] += 1
            agg[(cond, k)]["consistent"] += x[k] == y[k]
    print(f"{'condition':18s} {'verdict':8s} {'other':>5s} {'tie':>5s} {'greedy':>6s} {'consist':>7s} {'missing':>7s}")
    for m, r in CONDITIONS:
        for k in ("style", "quality"):
            g = agg[(cond_name(m, r), k)]
            print(f"{cond_name(m, r):18s} {k:8s} {g['other']:5d} {g['tie']:5d} {g['greedy']:6d} "
                  f"{g['consistent']:7d} {g['missing']:7d}")


def summary():
    rows = [json.loads(l) for l in LENIENT.open()]
    print("Lenient personal drafting on the qwen prompts (base verifier). tau = tokens per pass; "
          "dev% = accepted non-top-1 tokens; sim_greedy / sim_real = word similarity to greedy / "
          "to the author's real continuation (greedy's own sim_real alongside); lp = mean log-prob")
    print(f"{'condition':18s} {'n':>4s} {'tau':>5s} {'dev%':>5s} {'same':>5s} {'sim_g':>6s} "
          f"{'sim_r':>6s} {'(gr)':>6s} {'lp':>7s}")
    for m, r in CONDITIONS:
        rs = [x for x in rows if x["condition"] == cond_name(m, r)]
        if not rs:
            continue
        n = len(rs)
        tok = sum(x["n_tokens"] for x in rs)
        print(f"{cond_name(m, r):18s} {n:4d} {tok / sum(x['passes'] for x in rs):5.2f} "
              f"{100 * sum(x['lenient_accepts'] for x in rs) / tok:5.1f} "
              f"{sum(x['same_as_greedy'] for x in rs):5d} {sum(x['sim_greedy'] for x in rs) / n:6.3f} "
              f"{sum(x['sim_real'] for x in rs) / n:6.3f} {sum(x['sim_real_greedy'] for x in rs) / n:6.3f} "
              f"{sum(x['mean_logprob'] for x in rs) / n:7.3f}")
    if STYLE.exists():
        st = [json.loads(l) for l in STYLE.open()]
        print("\nStyle meter: mean log-prob per token under the author's LoRA adapter minus under "
              "the base model (higher = more like the author), and the two log-probs")
        print(f"{'text':18s} {'n':>4s} {'shift':>6s} {'lora':>7s} {'base':>7s}")
        kinds = ["real", "greedy", "lora"] + [cond_name(m, r) for m, r in CONDITIONS]
        for k in kinds:
            rs = [x for x in st if x["text_kind"] == k and x["lp_lora"] is not None]
            if rs:
                n = len(rs)
                lo = sum(x["lp_lora"] for x in rs) / n
                ba = sum(x["lp_base"] for x in rs) / n
                print(f"{k:18s} {n:4d} {lo - ba:6.3f} {lo:7.3f} {ba:7.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lenient", "lora", "lora-long", "judge-submit", "judge-collect",
                                    "judge-summary", "summary"])
    ap.add_argument("--max-emails", type=int, default=800, help="training emails per author")
    ap.add_argument("--min-words", type=int, default=MIN_TRAIN_WORDS,
                    help="shortest training email in words (60 = the test selection; variant lora60)")
    args = ap.parse_args()
    if args.cmd == "lora":
        lora(args.max_emails, args.min_words)
    else:
        {"lenient": lenient, "lora-long": lora_long, "judge-submit": judge_submit, "judge-collect": judge_collect,
         "judge-summary": judge_summary, "summary": summary}[args.cmd]()


if __name__ == "__main__":
    main()
