#!/usr/bin/env python3
"""A conversation that grows across a DYNAMIC_YARN factor boundary (zig/patches/0124): what it costs, and whether it still retrieves.

Turn 1 sends a document of about --first tokens with needle A in it and asks for A. Turn 2 sends the same document followed by
about --second more tokens (needle B in that part) and asks for A and B, as a client resending a growing conversation would.
With DYNAMIC_YARN=0 turn 2 resumes turn 1's kept prefix; with DYNAMIC_YARN=1 and turn 1 below a factor boundary (e.g. 440K:
factor 8) and turn 2 above it (factor 16), the kept prefix was rotated for another factor and turn 2 runs its whole prompt again.
The difference in turn 2's time is what re-rotating cached keys would save.

Greedy, thinking off, non-streaming. Use a different --salt for every server run (a factor-16 turn 2 could otherwise resume a
spill point another run left).

    python3 -I tools/yarn_grow.py --salt off1 --label off --out yarn/grow-off.json
"""
import argparse
import json
import os
import random
import sys
import time
import urllib.request

WORDS = ("the of and to in a is that for it as was with be by on not he this are or his from at which but have an they "
         "you were her she there been one all we their has would when if so no will what up out about who more some "
         "time could them into only other new than then now its also over after just most these two may first any "
         "river garden window market letter silver engine harbor valley morning painter station winter forest bridge "
         "lantern meadow captain library village thunder candle orchard compass journey quarry violin anchor").split()
TOK_PER_WORD = 1.10  # measured on this filler: 153,846 words -> ~169K prompt tokens


def filler(rng, n_words):
    out, sent = [], []
    for _ in range(n_words):
        sent.append(rng.choice(WORDS))
        if len(sent) >= rng.randint(8, 18):
            out.append(" ".join(sent).capitalize() + ".")
            sent = []
    if sent:
        out.append(" ".join(sent).capitalize() + ".")
    return out


def with_needle(sents, frac, text):
    i = min(len(sents), max(0, int(frac * len(sents))))
    return " ".join(sents[:i] + [text] + sents[i:])


def ask(a, content, max_tokens=48):
    body = {"model": a.model, "messages": [{"role": "user", "content": content}], "temperature": 0, "seed": 1234,
            "max_tokens": max_tokens, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=a.timeout) as r:
        d = json.loads(r.read())
    dt = time.time() - t0
    u = d.get("usage") or {}
    return {"reply": (d["choices"][0]["message"].get("content") or "").strip(), "s": round(dt, 1),
            "prompt_tokens": u.get("prompt_tokens"),
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens")}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default=os.environ.get("API_URL", "http://127.0.0.1:8000"))
    p.add_argument("--model", default="default")
    p.add_argument("--first", type=int, default=440000, help="turn 1's document, tokens (approx.)")
    p.add_argument("--second", type=int, default=500000, help="tokens turn 2 adds (approx.)")
    p.add_argument("--depth-a", type=float, default=0.3, help="needle A's depth in turn 1's document")
    p.add_argument("--depth-b", type=float, default=0.6, help="needle B's depth in the added part")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--salt", required=True)
    p.add_argument("--timeout", type=float, default=3600)
    p.add_argument("--label", default="run")
    p.add_argument("--out")
    a = p.parse_args()
    rng = random.Random(a.seed)
    va, vb = f"{rng.randrange(10**7):07d}", f"{rng.randrange(10**7):07d}"
    doc1 = with_needle(filler(rng, int(a.first / TOK_PER_WORD)), a.depth_a, f"The special magic number for Lisbon is {va}.")
    doc2 = with_needle(filler(rng, int(a.second / TOK_PER_WORD)), a.depth_b, f"The special magic number for Oslo is {vb}.")
    head = f"[grow {a.salt}]\n{doc1}"
    q1 = "\n\nWhat is the special magic number for Lisbon? Answer with the number only."
    q2 = ("\n\nWhat are the special magic numbers for Lisbon and for Oslo? Answer as 'Lisbon: <number>, Oslo: <number>' and "
          "nothing else.")
    t1 = ask(a, head + q1)
    t1["ok"] = va in t1["reply"]
    print(f"turn 1: prompt={t1['prompt_tokens']} cached={t1['cached']} {t1['s']}s A={'ok' if t1['ok'] else 'MISS'} "
          f"reply={t1['reply'][:60]!r}", flush=True)
    t2 = ask(a, head + " " + doc2 + q2)
    t2["ok_a"], t2["ok_b"] = va in t2["reply"], vb in t2["reply"]
    print(f"turn 2: prompt={t2['prompt_tokens']} cached={t2['cached']} {t2['s']}s A={'ok' if t2['ok_a'] else 'MISS'} "
          f"B={'ok' if t2['ok_b'] else 'MISS'} reply={t2['reply'][:80]!r}", flush=True)
    res = {"label": a.label, "salt": a.salt, "args": vars(a), "turn1": t1, "turn2": t2}
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
