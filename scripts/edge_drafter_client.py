"""Edge-drafter client for the stateful verifier server (edge_verifier_server.py).

Runs the Stage 2 prompts (results/api_probe/stage2_refs_hetzner.jsonl, the
`user` field) under three kinds of condition:

  server-greedy        plain greedy decoding on the server, streamed to the client
  server-pld-k{k}      prompt lookup speculation done on the server itself
  edge-pld-k{k}-rtt{ms}  prompt lookup on the client; each round sends the draft
                       ids and receives "accepted n, next token"

Network latency is injected on the client: one sleep of `rtt` per request and
response (the open request and every verification round; once for a streamed
generation). Running client and server on the same machine with injected delay
gives a controlled latency sweep; running the client on another machine with
--rtt 0 measures a real link.

Stdlib only plus the pure-Python prompt lookup drafter, so it runs on a
CPU-only box without torch or transformers.

    python scripts/edge_drafter_client.py --n 10 --max-tokens 300 \
        --conditions server-greedy server-pld-k8 edge-pld-k8-rtt30 ...

Output: results/edge_study/step1_<label>.jsonl, one row per (condition, prompt);
resumable.
"""
from __future__ import annotations

import argparse
import json
import re
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "olifant_speculative" / "draft_models"))

from prompt_lookup_ref import PromptLookupRefDraftModel  # noqa: E402  (pure Python)

import subprocess  # noqa: E402
import threading  # noqa: E402

REFS = ROOT / "results" / "api_probe" / "stage2_refs_hetzner.jsonl"
# macOS background jobs that compete for the GPU (Photos analysis above all:
# it spoiled most of the first HF run, 2026-10-20).
COMPETITORS = ("mediaanalysisd", "photoanalysisd", "mds_stores", "mdworker")
OUT_DIR = ROOT / "results" / "edge_study"
TASKS = ["general_text", "legal", "rewrite", "correct_en", "correct_nl"]


class Conn:
    """One session: newline-delimited JSON with byte counters."""

    def __init__(self, host, port):
        self.sock = socket.create_connection((host, port))
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.r = self.sock.makefile("rb")
        self.up = self.down = 0

    def send(self, obj):
        data = (json.dumps(obj, separators=(",", ":")) + "\n").encode()
        self.up += len(data)
        self.sock.sendall(data)

    def recv(self):
        line = self.r.readline()
        self.down += len(line)
        return json.loads(line)

    def close(self):
        self.r.close()
        self.sock.close()


def run_server(conn, user, max_tokens, draft, k, rtt):
    t0 = time.perf_counter()
    conn.send({"op": "generate", "user": user, "max_tokens": max_tokens, "draft": draft, "k": k})
    out, t_first = [], None
    while True:
        msg = conn.recv()
        if "tok" in msg:
            out.extend(msg["tok"])
            if t_first is None:
                t_first = time.perf_counter() - t0
            continue
        break
    time.sleep(rtt)  # request up plus last token down, one round trip in all
    wall = time.perf_counter() - t0
    return {"tokens": out[:max_tokens], "wall": wall, "ttft": t_first + rtt,
            "rounds": msg["steps"], "proposed": msg["proposed"], "t_server": msg["t"],
            "t_draft": 0.0}


def run_edge(conn, user, max_tokens, k, rtt):
    drafter = PromptLookupRefDraftModel(3, "recent")
    t0 = time.perf_counter()
    time.sleep(rtt)
    conn.send({"op": "open", "user": user})
    msg = conn.recv()
    eos = set(msg["eos"])
    seq = msg["ids"] + [msg["pending"]]
    n_prompt = len(msg["ids"])
    pending, t_server, t_draft = msg["pending"], msg["t"], 0.0
    ttft = time.perf_counter() - t0
    rounds = proposed = accepted_total = 0
    while len(seq) - n_prompt < max_tokens and pending not in eos:
        td = time.perf_counter()
        draft = drafter.draft_ids(seq, min(k, max_tokens - (len(seq) - n_prompt)))
        t_draft += time.perf_counter() - td
        time.sleep(rtt)
        conn.send({"op": "verify", "draft": draft})
        msg = conn.recv()
        t_server += msg["t"]
        rounds += 1
        proposed += len(draft)
        acc = draft[: msg["n"]]
        accepted_total += len(acc)
        eos_at = next((i for i, t in enumerate(acc) if t in eos), None)
        if eos_at is not None:
            seq.extend(acc[: eos_at + 1])
            break
        seq.extend(acc + [msg["next"]])
        pending = msg["next"]
    wall = time.perf_counter() - t0
    return {"tokens": seq[n_prompt:][:max_tokens], "wall": wall, "ttft": ttft,
            "rounds": rounds, "proposed": proposed, "accepted": accepted_total,
            "t_server": t_server, "t_draft": t_draft}


def probe(host, port):
    """Server compute time for a fixed small job (prefill plus an 8-token verify).

    A canary for GPU contention the CPU guard cannot see (2026-10-21: prompts ran
    3 to 5x slower with no named competitor busy). macOS's GPU utilisation figure
    is smoothed over seconds, so it cannot separate our own load from others'."""
    conn = Conn(host, port)
    conn.send({"op": "open", "user": "Hello"})
    msg = conn.recv()
    t = msg["t"]
    conn.send({"op": "verify", "draft": [msg["pending"]] * 8})
    t += conn.recv()["t"]
    conn.close()
    return t


def competing_cpu():
    out = subprocess.run(["ps", "-axo", "%cpu,comm"], capture_output=True, text=True).stdout
    return sum(float(l.split(None, 1)[0]) for l in out.splitlines()[1:]
               if any(c in l for c in COMPETITORS))


class Watch:
    """Samples competing CPU every 2 s while a prompt runs."""

    def __init__(self):
        self.samples, self._stop = [], threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        while not self._stop.wait(2):
            self.samples.append(competing_cpu())

    def stop(self):
        self._stop.set()
        self._t.join()
        return max(self.samples, default=competing_cpu())


def wait_quiet(limit, quiet_s=30):
    quiet_since = time.time()
    while time.time() - quiet_since < quiet_s:
        if competing_cpu() >= limit:
            quiet_since = time.time()
        time.sleep(5)


def parse(cond):
    if cond == "server-greedy":
        return "server", "none", 0, 0.0
    m = re.fullmatch(r"server-pld-k(\d+)", cond)
    if m:
        return "server", "pld", int(m[1]), 0.0
    m = re.fullmatch(r"edge-pld-k(\d+)-rtt(\d+)", cond)
    if m:
        return "edge", "pld", int(m[1]), int(m[2]) / 1000
    raise SystemExit(f"bad condition {cond!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7311)
    ap.add_argument("--n", type=int, default=10, help="prompts per task")
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--conditions", nargs="+", required=True)
    ap.add_argument("--label", default="local")
    ap.add_argument("--refs", type=Path, default=REFS, help="prompt file (jsonl with task, prompt_id, user)")
    ap.add_argument("--guard", type=float, default=None, metavar="CPU",
                    help="wait for competing CPU below this before each prompt, and redo a prompt "
                         "if a server probe before or after it ran 1.3x slow")
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.refs.open()]
    prompts = [r for t in args.tasks for r in [x for x in rows if x["task"] == t][: args.n]]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"step1_{args.label}.jsonl"
    done = set()
    if out.exists():
        done = {(r["condition"], r["task"], r["prompt_id"]) for r in map(json.loads, out.open())}

    if args.guard is not None:
        base = min(probe(args.host, args.port) for _ in range(5))
        print(f"probe baseline {base * 1000:.0f} ms", flush=True)

    for cond in args.conditions:
        where, draft, k, rtt = parse(cond)
        todo = [p for p in prompts if (cond, p["task"], p["prompt_id"]) not in done]
        print(f"{cond}: {len(todo)} prompts", flush=True)
        for p in todo:
            while True:
                if args.guard is not None:
                    wait_quiet(args.guard)
                    probe_before = probe(args.host, args.port)
                    watch = Watch()
                conn = Conn(args.host, args.port)
                t_start = time.time()
                if where == "server":
                    res = run_server(conn, p["user"], args.max_tokens, draft, k, rtt)
                else:
                    res = run_edge(conn, p["user"], args.max_tokens, k, rtt)
                conn.close()
                if args.guard is None:
                    break
                peak = watch.stop()
                time.sleep(1)  # let the session's cache release finish
                slow = max(probe_before, probe(args.host, args.port)) / base
                # The probe decides: Spotlight's CPU flares did not slow the GPU
                # (probe 1.03 to 1.15x at up to 124% competing CPU).
                if slow < 1.3:
                    res["competing_cpu_peak"] = peak
                    res["probe_slowdown"] = slow
                    break
                print(f"  {p['task']} {p['prompt_id']}: competing CPU {peak:.0f}%, "
                      f"probe {slow:.2f}x, redo", flush=True)
            n = len(res["tokens"])
            row = {"condition": cond, "where": where, "drafter": draft, "k": k,
                   "rtt": rtt, "task": p["task"], "prompt_id": p["prompt_id"],
                   "n_tokens": n, "tps": n / res["wall"], "bytes_up": conn.up,
                   "bytes_down": conn.down, "t_start": t_start, "t_end": time.time(),
                   **res}
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"  {p['task']:12s} {p['prompt_id']:22s} {n:4d} tok {row['tps']:6.1f} tok/s "
                  f"rounds {res['rounds']:4d} up {conn.up:6d} B down {conn.down:6d} B", flush=True)


if __name__ == "__main__":
    main()
