#!/usr/bin/env python3
"""Long-context retrieval and short-answer accuracy, for A/B runs of DYNAMIC_YARN (zig/patches/0124).

Every request is greedy (temperature 0, fixed seed), thinking off and non-streaming, so two runs against servers that
differ only in a setting can be compared case by case. Prompts are deterministic for a given --seed; each case gets its
own salt so the prefix cache never serves one case from another (or from a previous run with another --salt).

Suites (--suite, comma separated, default kv,track,short):
  kv     multi-key retrieval: --kv-pairs random key -> value pairs spread through filler prose of --sizes tokens; the
         model is asked for --kv-asks of them, chosen across the whole depth range. Score: values returned exactly.
  track  variable tracking: a chain of assignments (X1 = 48213, X2 = X1, ...) scattered through filler of --sizes
         tokens; the model names the value of the chain's last variable. Score: right or wrong.
  short  a fixed set of short questions with one right answer (arithmetic, facts, word tasks). Score: right answers.

    python3 -I tools/yarn_eval.py --out yarn/static.json --label static
    python3 -I tools/yarn_eval.py --out yarn/dynamic.json --label dynamic --salt <static's salt>
    python3 -I tools/yarn_eval.py --compare yarn/static.json yarn/dynamic.json

Exit code 1 when a request fails. Sizes are approximate token counts (calibrated at ~1.3 tokens a filler word).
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

SHORT = [
    ("What is 17 multiplied by 23? Answer with the number only.", ["391"]),
    ("What is 1024 divided by 16? Answer with the number only.", ["64"]),
    ("What is 999 plus 1234? Answer with the number only.", ["2233"]),
    ("What is 15 squared? Answer with the number only.", ["225"]),
    ("What is the square root of 169? Answer with the number only.", ["13"]),
    ("What is 7 factorial? Answer with the number only.", ["5040"]),
    ("What is 2 to the power of 12? Answer with the number only.", ["4096"]),
    ("What is 81 minus 47? Answer with the number only.", ["34"]),
    ("What is the capital of Japan? Answer with one word.", ["tokyo"]),
    ("What is the capital of Canada? Answer with one word.", ["ottawa"]),
    ("What is the capital of Australia? Answer with one word.", ["canberra"]),
    ("What is the capital of Kenya? Answer with one word.", ["nairobi"]),
    ("What is the chemical symbol for gold? Answer with the symbol only.", ["au"]),
    ("What is the chemical symbol for sodium? Answer with the symbol only.", ["na"]),
    ("How many sides does a hexagon have? Answer with the number only.", ["6"]),
    ("How many days are in a leap year? Answer with the number only.", ["366"]),
    ("Which planet is known as the Red Planet? Answer with one word.", ["mars"]),
    ("What is the largest planet in the solar system? Answer with one word.", ["jupiter"]),
    ("Who wrote 'Pride and Prejudice'? Answer with the author's last name only.", ["austen"]),
    ("Who painted the Mona Lisa? Answer with the painter's last name only.", ["vinci", "leonardo"]),
    ("Spell the word 'banana' backwards. Answer with the reversed word only.", ["ananab"]),
    ("How many letters are in the word 'elephant'? Answer with the number only.", ["8"]),
    ("What comes next in the sequence 2, 4, 8, 16? Answer with the number only.", ["32"]),
    ("What comes next in the sequence 1, 1, 2, 3, 5, 8? Answer with the number only.", ["13"]),
    ("What is the boiling point of water at sea level in degrees Celsius? Answer with the number only.", ["100"]),
    ("In which year did World War II end? Answer with the year only.", ["1945"]),
    ("What is the freezing point of water in degrees Fahrenheit? Answer with the number only.", ["32"]),
    ("What is the opposite of 'ancient'? Answer with one word.", ["modern", "new"]),
    ("Translate 'thank you' into Spanish. Answer with the translation only.", ["gracias"]),
    ("Translate 'cat' into French. Answer with the translation only.", ["chat"]),
    ("If a train travels 60 km in 30 minutes, what is its speed in km per hour? Answer with the number only.", ["120"]),
    ("A rectangle is 7 by 9. What is its area? Answer with the number only.", ["63"]),
    ("What is 12 percent of 250? Answer with the number only.", ["30"]),
    ("What is the smallest prime number greater than 50? Answer with the number only.", ["53"]),
    ("How many minutes are in 3.5 hours? Answer with the number only.", ["210"]),
    ("What is the binary representation of the decimal number 10? Answer with the digits only.", ["1010"]),
    ("What is the hexadecimal value of decimal 255? Answer with the value only.", ["ff"]),
    ("Which ocean is the largest? Answer with one word.", ["pacific"]),
    ("What gas do plants absorb from the air for photosynthesis? Answer with its chemical formula only.", ["co2"]),
    ("Sort these letters alphabetically: d, a, c, b. Answer with the letters only, no separators.", ["abcd"]),
]


def post(url, body, timeout):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    return d, time.time() - t0


def ask(a, messages, max_tokens):
    body = {"model": a.model, "messages": messages, "temperature": 0, "seed": 1234, "max_tokens": max_tokens,
            "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
    d, dt = post(a.url, body, a.timeout)
    msg = d["choices"][0]["message"]
    u = d.get("usage") or {}
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    return (msg.get("content") or "").strip(), u.get("prompt_tokens"), cached, dt


def filler(rng, n_words):
    out, sent = [], []
    for _ in range(n_words):
        sent.append(rng.choice(WORDS))
        if len(sent) >= rng.randint(8, 18):
            out.append(" ".join(sent).capitalize() + ".")
            sent = []
    if sent:
        out.append(" ".join(sent).capitalize() + ".")
    return out  # sentences


def place(sentences, inserts):
    """inserts: list of (fraction 0..1, text), placed between sentences at that depth."""
    n = len(sentences)
    at = {}
    for frac, text in inserts:
        at.setdefault(min(n, max(0, int(frac * n))), []).append(text)
    out = []
    for i in range(n + 1):
        out.extend(at.get(i, []))
        if i < n:
            out.append(sentences[i])
    return " ".join(out)


def kv_case(a, size, rep):
    rng = random.Random(f"{a.seed}-kv-{size}-{rep}")
    n_words = int(size / 1.3)
    sents = filler(rng, n_words)
    keys = [f"{rng.choice(WORDS)}-{rng.randrange(10**4):04d}-{rng.choice(WORDS)}" for _ in range(a.kv_pairs)]
    vals = [f"{rng.randrange(10**8):08d}" for _ in range(a.kv_pairs)]
    fracs = [(i + 0.5) / a.kv_pairs for i in range(a.kv_pairs)]
    rng.shuffle(fracs)
    inserts = [(f, f"The secret code for {k} is {v}.") for f, k, v in zip(fracs, keys, vals)]
    asked = sorted(rng.sample(range(a.kv_pairs), min(a.kv_asks, a.kv_pairs)), key=lambda i: fracs[i])
    doc = place(sents, inserts)
    q = ("Above, some sentences give the secret code for a name. For each name below, write the name, a colon and its "
         "8-digit code, one per line, nothing else.\n" + "\n".join(keys[i] for i in asked))
    salt = f"[case {a.salt}-kv-{size}-{rep}]"
    content, pt, cached, dt = ask(a, [{"role": "user", "content": f"{salt}\n{doc}\n\n{q}"}], 24 * len(asked) + 32)
    hits = []
    for i in asked:
        line = next((ln for ln in content.splitlines() if keys[i] in ln), "")
        hits.append({"depth": round(fracs[i], 3), "ok": vals[i] in line})
    return {"suite": "kv", "size": size, "rep": rep, "prompt_tokens": pt, "cached": cached, "s": round(dt, 2),
            "score": sum(h["ok"] for h in hits), "of": len(hits), "hits": hits, "reply": content[:400]}


def track_case(a, size, rep):
    rng = random.Random(f"{a.seed}-track-{size}-{rep}")
    sents = filler(rng, int(size / 1.3))
    links = a.track_links
    names = rng.sample([f"V{n}" for n in range(1000, 9999)], links)
    start = rng.randrange(10000, 99999)
    stmts = [f"Remember: {names[0]} = {start}."] + [f"Remember: {names[i]} = {names[i - 1]}." for i in range(1, links)]
    # decoys: another chain with its own value
    dn = rng.sample([f"W{n}" for n in range(1000, 9999)], links)
    dv = rng.randrange(10000, 99999)
    decoys = [f"Remember: {dn[0]} = {dv}."] + [f"Remember: {dn[i]} = {dn[i - 1]}." for i in range(1, links)]
    fr = sorted(rng.random() for _ in range(links))
    fd = sorted(rng.random() for _ in range(links))
    doc = place(sents, list(zip(fr, stmts)) + list(zip(fd, decoys)))
    q = f"Following the 'Remember' assignments above, what number is {names[-1]} equal to? Answer with the number only."
    salt = f"[case {a.salt}-track-{size}-{rep}]"
    content, pt, cached, dt = ask(a, [{"role": "user", "content": f"{salt}\n{doc}\n\n{q}"}], 16)
    ok = str(start) in content
    return {"suite": "track", "size": size, "rep": rep, "prompt_tokens": pt, "cached": cached, "s": round(dt, 2),
            "score": int(ok), "of": 1, "first": round(fr[0], 3), "last": round(fr[-1], 3), "reply": content[:80]}


def short_cases(a):
    out = []
    for i, (q, answers) in enumerate(SHORT):
        content, pt, cached, dt = ask(a, [{"role": "user", "content": f"[case {a.salt}-short-{i}] {q}"}], 24)
        norm = content.lower().translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")).replace(",", "").replace("*", "").replace(" ", "")
        ok = any(x.replace(" ", "") in norm for x in answers)
        out.append({"suite": "short", "i": i, "prompt_tokens": pt, "score": int(ok), "of": 1, "reply": content[:60]})
    return out


def summarize(cases):
    agg = {}
    for c in cases:
        k = c["suite"] if c["suite"] == "short" else f'{c["suite"]}.{c["size"]}'
        s = agg.setdefault(k, [0, 0])
        s[0] += c["score"]
        s[1] += c["of"]
    return agg


def compare(pa, pb):
    A, B = json.load(open(pa)), json.load(open(pb))
    sa, sb = A["summary"], B["summary"]
    print(f'{"case":<16} {A["label"]:>14} {B["label"]:>14}')
    for k in sorted(set(sa) | set(sb), key=lambda k: (k.split(".")[0], int(k.split(".")[1]) if "." in k else 0)):
        fa = f"{sa[k][0]}/{sa[k][1]}" if k in sa else "-"
        fb = f"{sb[k][0]}/{sb[k][1]}" if k in sb else "-"
        print(f"{k:<16} {fa:>14} {fb:>14}")
    ta = sum(v[0] for v in sa.values()), sum(v[1] for v in sa.values())
    tb = sum(v[0] for v in sb.values()), sum(v[1] for v in sb.values())
    print(f'{"total":<16} {ta[0]:>9}/{ta[1]:<4} {tb[0]:>9}/{tb[1]:<4}')
    same = sum(1 for x, y in zip(A["cases"], B["cases"]) if x.get("reply") == y.get("reply"))
    print(f"identical replies: {same}/{min(len(A['cases']), len(B['cases']))}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default=os.environ.get("API_URL", "http://127.0.0.1:8000"))
    p.add_argument("--model", default="default")
    p.add_argument("--suite", default="kv,track,short")
    p.add_argument("--sizes", default="4000,16000,40000,100000,200000")
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--kv-pairs", type=int, default=24)
    p.add_argument("--kv-asks", type=int, default=8)
    p.add_argument("--track-links", type=int, default=6)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--salt", default=None)
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--label", default="run")
    p.add_argument("--out")
    p.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"))
    a = p.parse_args()
    if a.compare:
        return compare(*a.compare)
    a.salt = a.salt or os.urandom(6).hex()
    suites = a.suite.split(",")
    sizes = [int(x) for x in a.sizes.split(",") if x]
    cases, errors = [], 0
    for suite in suites:
        try:
            if suite == "short":
                cs = short_cases(a)
                cases += cs
                print(f"short: {sum(c['score'] for c in cs)}/{len(cs)}", flush=True)
                continue
            for size in sizes:
                for rep in range(a.reps):
                    c = (kv_case if suite == "kv" else track_case)(a, size, rep)
                    cases.append(c)
                    print(f'{suite:<5} {size:>7} rep{rep} prompt={c["prompt_tokens"]} cached={c["cached"]} '
                          f'{c["score"]}/{c["of"]} {c["s"]}s', flush=True)
        except Exception as e:  # noqa: BLE001
            errors += 1
            print(f"{suite}: request failed: {e}", flush=True)
    res = {"label": a.label, "salt": a.salt, "seed": a.seed, "url": a.url, "args": vars(a), "errors": errors,
           "summary": summarize(cases), "cases": cases}
    for k, v in res["summary"].items():
        print(f"  {k:<14} {v[0]}/{v[1]}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
        print(f"wrote {a.out} (salt {a.salt})")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main() or 0)
