"""Speed benchmark for the local Maya DeepSeek engine (loopback, no key). Appends one JSON line per measurement.

Tests: check (greedy answers with known results, one hidden in a fresh N-token prompt: catches a broken kernel before
its speed is trusted), code / prose (single stream decode), deep (a fresh N-token prompt read cold, then a follow-up
that reuses it and decodes at that depth), team (one main request plus N-1 subagent requests at once), mix (N streaming
answers while a fresh N-token prompt is read: how long the answers stall and how fast the read still goes).
"""
import argparse
import concurrent.futures
import json
import os
import pathlib
import random
import threading
import time

import requests

URL = "http://127.0.0.1:8080/v1/chat/completions"
MODEL = "deepseek-v4.1-flash-1214"
# Filler for the long prompts: Maya's own engine source, repeated to the requested length.
SRC = pathlib.Path(os.environ.get("BASE", "/opt/gfx906")) / "maya/src/ds4/ds4_model.cu"
CODE = ("Write a complete Python module implementing a thread-safe LRU cache with per-entry TTL, size limits, "
        "statistics and a decorator, followed by pytest unit tests. Output only code.")
PROSE = "Explain in detail how TCP congestion control evolved from Tahoe to BBR, with the trade-offs of each."
TASKS = ["Write a Rust function that parses an INI file into nested HashMaps, with tests. Output only code.",
         "Write a Go HTTP middleware that rate-limits per API key with a token bucket, with tests. Output only code.",
         "Write a TypeScript debounce and throttle library with cancellation and full typings. Output only code.",
         "Write a C function implementing a lock-free single-producer single-consumer ring buffer. Output only code.",
         "Write a Python asyncio job queue with retries, backoff and graceful shutdown. Output only code."]
CHECKS = [("What is 347 * 29? Reply with only the number.", "10063"),
          ("What is the capital of Australia? Reply with one word.", "canberra"),
          ("List the first ten prime numbers, separated by commas, nothing else.", "2,3,5,7,11,13,17,19,23,29")]


def ask(s, messages, max_tokens, seed, temperature=1.0):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "top_p": 1.0,
            "seed": seed, "reasoning_effort": "none", "stream": False}
    t0 = time.time()
    r = s.post(URL, json=body, timeout=7200)
    r.raise_for_status()
    j = r.json()
    t = j.get("timings") or {}
    return {"wall": round(time.time() - t0, 3), "prompt": j["usage"]["prompt_tokens"], "cached": t.get("cache_n"),
            "read": t.get("prompt_n"), "prefill_tps": t.get("prompt_per_second"), "out": t.get("predicted_n"),
            "decode_tps": t.get("predicted_per_second"), "drafts": t.get("draft_n"),
            "kept": t.get("draft_n_accepted"), "text": j["choices"][0]["message"].get("content") or ""}


def document(tokens, nonce):
    text = SRC.read_text(errors="replace")
    chars = int(tokens * 3.3)          # about 3.3 characters a token for this C++/CUDA source
    body = (text * (chars // len(text) + 1))[:chars]
    return f"Document {nonce}.\n```cpp\n{body}\n```\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tests", default="code,prose,deep,team")
    ap.add_argument("--depth", type=int, default=32768)
    ap.add_argument("--team", type=int, default=5)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--mix", type=int, default=3, help="streaming answers running during the mix test's read")
    a = ap.parse_args()
    out = open(a.out, "a")
    s = requests.Session()
    s.trust_env = False

    def log(test, **rec):
        rec.pop("text", None)
        line = {"label": a.label, "test": test, "time": time.strftime("%T"), **rec}
        out.write(json.dumps(line) + "\n")
        out.flush()
        print(json.dumps(line), flush=True)

    ask(s, [{"role": "user", "content": "Say ready."}], 8, 1)          # warm-up, not logged
    for test in a.tests.split(","):
        if test == "check":
            norm = lambda t: "".join(t.lower().split()).rstrip(".")
            for q, want in CHECKS:
                r = ask(s, [{"role": "user", "content": q}], 48, 1, temperature=0.0)
                log("check", q=q[:40], ok=norm(r["text"]) == want, answer=r["text"][:80])
            code = str(random.randrange(10 ** 7, 10 ** 8))
            doc = document(a.depth, random.randrange(1 << 60))
            half = len(doc) // 2
            doc = doc[:half] + f"\n// The release passphrase is {code}.\n" + doc[half:]
            r = ask(s, [{"role": "user", "content": doc + "\nWhat is the release passphrase? Reply with only it."}],
                    24, 1, temperature=0.0)
            log("check", q=f"needle@{a.depth}", ok=code in r["text"], answer=r["text"][:80], prefill_tps=r["prefill_tps"])
        elif test in ("code", "prose"):
            for i in range(a.repeat):
                log(test, run=i, **ask(s, [{"role": "user", "content": CODE if test == "code" else PROSE}],
                                       640, 1000 + i))
        elif test == "deep":
            nonce = random.randrange(1 << 60)
            doc = document(a.depth, nonce)
            msgs = [{"role": "user", "content": doc + "\nIn one sentence, what does this file implement?"}]
            first = ask(s, msgs, 48, 7)
            log("deep-cold", depth=a.depth, **first)
            msgs += [{"role": "assistant", "content": first["text"]},
                     {"role": "user", "content": "Now write a small standalone C++ ring-buffer class with tests. "
                                                 "Output only code."}]
            log("deep-follow", depth=a.depth, **ask(s, msgs, 512, 8))
        elif test == "team":
            prompts = [CODE] + TASKS[: a.team - 1]
            t0 = time.time()
            with concurrent.futures.ThreadPoolExecutor(len(prompts)) as ex:
                def one(k):
                    ss = requests.Session()
                    ss.trust_env = False
                    return ask(ss, [{"role": "user", "content": prompts[k]}], 384, 2000 + k)
                res = list(ex.map(one, range(len(prompts))))
            wall = time.time() - t0
            total = sum(r["out"] or 0 for r in res)
            log("team", clients=len(res), wall=round(wall, 2), total_out=total, aggregate_tps=round(total / wall, 2),
                per_request_decode=[r["decode_tps"] for r in res], drafts=sum(r["drafts"] or 0 for r in res),
                kept=sum(r["kept"] or 0 for r in res))
        elif test == "mix":
            stop = threading.Event()
            events = [[] for _ in range(a.mix)]

            def answer(k):
                ss = requests.Session()
                ss.trust_env = False
                long_task = TASKS[k] + " After the code, explain every design decision in depth, in at least 3000 words."
                body = {"model": MODEL, "messages": [{"role": "user", "content": long_task}], "max_tokens": 6000,
                        "temperature": 1.0, "top_p": 1.0, "seed": 3000 + k, "reasoning_effort": "none",
                        "stream": True}
                with ss.post(URL, json=body, stream=True, timeout=7200) as r:
                    for line in r.iter_lines():
                        if stop.is_set():
                            break
                        if line.startswith(b"data: {"):
                            events[k].append(time.time())

            threads = [threading.Thread(target=answer, args=(k,), daemon=True) for k in range(a.mix)]
            for t in threads:
                t.start()
            t0 = time.time()
            while min(len(e) for e in events) < 30 and time.time() - t0 < 300:
                time.sleep(0.2)
            doc = document(a.depth, random.randrange(1 << 60))
            r0 = time.time()
            read = ask(s, [{"role": "user", "content": doc + "\nIn one sentence, what does this file implement?"}],
                       16, 9)
            r1 = time.time()
            time.sleep(3)
            stop.set()
            gaps, during = [], []
            for e in events:
                inside = [x for x in e if r0 <= x <= r1]
                before = [x for x in e if x < r0][-1:]
                after = [x for x in e if x > r1][:1]
                seq = before + inside + after
                gaps.append(round(max((b - a2 for a2, b in zip(seq, seq[1:])), default=r1 - r0), 2))
                during.append(len(inside))
            log("mix", clients=a.mix, depth=a.depth, read_wall=round(r1 - r0, 2), read_tps=read["prefill_tps"],
                read=read["read"], max_gap_s=gaps, events_during=during,
                events_per_s=round(sum(during) / (r1 - r0), 2), alive=[bool(e) and e[-1] > r1 for e in events])
            for t in threads:
                t.join(timeout=60)
        else:
            raise SystemExit(f"unknown test {test}")


if __name__ == "__main__":
    main()
