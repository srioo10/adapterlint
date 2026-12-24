#!/usr/bin/env python3
"""Runs adapterlint on a random sample of the public adapters on Hugging Face, one per person, and counts what it finds. Needs no account.

  survey.py list all.jsonl                    lists them all, about 10 minutes
  survey.py run all.jsonl SEED FROM TO DIR    checks numbers FROM to TO of the list shuffled with SEED, goes on where it stopped
  survey.py count DIR...                      the numbers"""
import collections, hashlib, json, multiprocessing, os, random, sys, time, urllib.request
from pathlib import Path

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"      # what anybody can see, not what my account can
import adapterlint as L

CACHE = Path(os.environ.get("SURVEY_CACHE", Path.home() / ".cache/adapterlint"))


def cached(key, make):
    """Keeps what was read, so checking the same sample again asks Hugging Face for nothing."""
    f = CACHE / (h := hashlib.sha256(key.encode()).hexdigest())[:2] / h
    if f.is_file(): return f.read_bytes()
    data = make(); f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(f".{os.getpid()}"); t.write_bytes(data); t.replace(f); return data


class Remote(L.Remote):
    def __init__(self, url, size): super().__init__(url, size); self.name = url
    def readinto(self, buf):
        n = min(len(buf), self.size - self.at)
        if n <= 0: return 0
        def make(): data, self.url = L.get(self.url, self.at, n); return data
        data = cached(f"{self.name} {self.at} {n}", make); buf[:len(data)] = data; self.at += len(data); return len(data)


def listing(out):
    url = L.SITE + "/api/models?filter=peft&limit=1000&sort=createdAt&direction=-1&expand[]=siblings&expand[]=createdAt&expand[]=gated"
    with open(out, "w") as f:
        while url:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "adapterlint"}), timeout=60) as r: page, link = json.load(r), r.headers.get("Link", "")
            for m in page:
                files = {s["rfilename"] for s in m.get("siblings", [])}
                f.write(json.dumps({"id": m["id"], "at": m["createdAt"][:10], "gated": m.get("gated"), "st": "adapter_model.safetensors" in files, "bin": "adapter_model.bin" in files, "cfg": "adapter_config.json" in files}) + "\n")
            url = link.split(";")[0].strip("<> ") if 'rel="next"' in link else None


def one(repo):
    t = time.time()
    try: out = L.lint(L.Hub(repo))
    except Exception as e: out = {"error": type(e).__name__, "text": str(e)[:200]}
    return {"id": repo, "s": round(time.time() - t, 1), **out}


def start(): L.Remote = Remote; get = L.get; L.get = lambda url, start=None, n=20 * L.MB: (cached(url, lambda: get(url, start, n)[0]), url) if "/api/models/" in url else get(url, start, n)


def run(names, seed, a, b, out):
    people = collections.defaultdict(list); dice = random.Random(int(seed))      # one adapter each, because 20 accounts made a third of them
    for m in map(json.loads, open(names)):
        if m["cfg"] and (m["st"] or m["bin"]) and not m["gated"]: people[m["id"].split("/")[0]].append(m["id"])
    pool = [dice.choice(sorted(people[who])) for who in sorted(people)]; dice.shuffle(pool); out = Path(out); out.mkdir(parents=True, exist_ok=True); f = out / "found.jsonl"
    done = {json.loads(l)["id"] for l in open(f)} if f.is_file() else set(); todo = [x for x in pool[int(a):int(b)] if x not in done]
    print(f"{len(pool)} people, {len(todo)} to check", flush=True)
    with multiprocessing.Pool(24, start, maxtasksperchild=100) as p, open(f, "a") as g:
        for n, r in enumerate(p.imap_unordered(one, todo), 1):
            g.write(json.dumps(r) + "\n"); g.flush()
            if n % 100 == 0: print(n, time.strftime("%H:%M:%S"), flush=True)


def count(*dirs):
    rows = [json.loads(l) for d in dirs for l in open(Path(d) / "found.jsonl")]; ok = [r for r in rows if "error" not in r]; rules = collections.Counter()
    for r in ok: rules.update({(f["level"], f["rule"]) for f in r["findings"]})
    print(json.dumps({"checked": len(ok), "couldn't open": len(rows) - len(ok), "failed something": sum(any(f["level"] == "fail" for f in r["findings"]) for r in ok), "rules": {f"{l} {n}": c for (l, n), c in rules.most_common()}}, indent=1))


if __name__ == "__main__":
    what = {"list": listing, "run": run, "count": count}
    if len(sys.argv) < 3 or sys.argv[1] not in what: sys.exit(__doc__)
    what[sys.argv[1]](*sys.argv[2:])
