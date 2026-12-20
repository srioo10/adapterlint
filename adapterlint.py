#!/usr/bin/env python3
"""Check a LoRA adapter's files against its base model. Never runs the model and never unpickles anything."""
import argparse, difflib, io, json, pickletools, re, signal, struct, sys, zipfile
from functools import lru_cache
from pathlib import Path

import jinja2, jinja2.ext, jinja2.nodes as N, jinja2.sandbox
import numpy as np

MB = 2**20
PICKLES = (".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt", ".joblib")
# Modules whose functions can run commands, read files or reach the network when a pickle is opened.
DANGER = {"os", "posix", "nt", "subprocess", "sys", "socket", "shutil", "runpy", "importlib", "pty", "ctypes", "webbrowser", "pip",
          "requests", "urllib", "http", "code", "codeop", "marshal", "types", "multiprocessing", "asyncio", "pydoc", "timeit", "cProfile", "bdb", "pdb"}
BUILTINS = {"eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "input", "breakpoint", "execfile", "globals", "vars"}
TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}
U, A, S = ({"role": r, "content": c} for r, c in (("user", "What is the capital of France?"), ("assistant", "Paris."), ("system", "Answer briefly.")))
CHATS = {"one question": ([U], None), "with a system message": ([S, U], None), "several turns": ([S, U, A, U], None), "with a tool": ([S, U], [TOOL])}


class Folder:
    def __init__(self, path): self.path, self.card = Path(path), None
    def files(self): return {str(p.relative_to(self.path)): p.stat().st_size for p in self.path.rglob("*") if p.is_file() and ".git" not in p.parts}
    def open(self, name): return open(self.path / name, "rb")


class Hub:
    """A Hugging Face repo, read in small pieces so the weights are never downloaded."""
    def __init__(self, repo):
        from huggingface_hub import HfApi, HfFileSystem
        info = HfApi().model_info(repo, files_metadata=True); self.fs = HfFileSystem(); self.at = f"{repo}@{info.sha}"
        self.sizes = {s.rfilename: s.size or 0 for s in info.siblings}; card = getattr(info.card_data, "base_model", None) if info.card_data else None
        self.card = card if isinstance(card, str) else card[0] if isinstance(card, list) and len(card) == 1 else None
    def files(self): return self.sizes
    def open(self, name): return self.fs.open(f"{self.at}/{name}", "rb", block_size=256 * 1024)


hub = lru_cache(None)(Hub)


def read(src, name, cap=20 * MB):
    if name not in src.files(): return None
    if src.files()[name] > cap: raise ValueError(f"{name} is over {cap // MB} MB")
    with src.open(name) as f: return f.read(cap)


def read_json(src, name):
    raw = read(src, name); data = json.loads(raw) if raw else {}
    if not isinstance(data, dict): raise ValueError(f"{name} isn't a JSON object")
    return data


# ---------- pickles ----------

def pickle_imports(raw):
    """Every module.name a pickle would import, read from its opcodes without running them."""
    found, strings, memo = set(), [], {}
    for op, arg, _ in pickletools.genops(raw):
        if op.name in ("GLOBAL", "INST"): found.add(arg.replace(" ", ".", 1)); strings.append(None)
        elif op.name == "STACK_GLOBAL": found.add(".".join(s or "?" for s in strings[-2:])); strings.append(None)
        elif "UNICODE" in op.name or "STRING" in op.name: strings.append(arg)
        elif op.name == "MEMOIZE": memo[len(memo)] = strings[-1] if strings else None
        elif op.name in ("BINPUT", "LONG_BINPUT", "PUT"): memo[arg] = strings[-1] if strings else None
        elif op.name in ("BINGET", "LONG_BINGET", "GET"): strings.append(memo.get(arg))
    return found


def dangerous(name):
    mod, _, fn = name.partition(".")
    return mod in DANGER or (mod in ("builtins", "__builtin__") and fn in BUILTINS) or "?" in name.split(".")


def check_pickles(src, say):
    for name, size in src.files().items():
        if not name.lower().endswith(PICKLES): continue
        try:
            with src.open(name) as f:
                if f.read(2) == b"PK":
                    f.seek(0); z = zipfile.ZipFile(f); inner = [i for i in z.infolist() if i.filename.endswith(".pkl")]
                    if not inner or sum(i.file_size for i in inner) > 50 * MB: raise ValueError("no readable pickle inside")
                    raws = [z.read(i) for i in inner]
                elif size > 50 * MB: raise ValueError("over 50 MB")
                else: f.seek(0); raws = [f.read()]
            got = set().union(*map(pickle_imports, raws))
        except Exception as e:
            say("warn", "pickle", name, f"is a pickle file and couldn't be checked ({str(e)[:80]}). Don't open it."); continue
        bad = sorted(filter(dangerous, got))
        if bad: say("fail", "pickle-code", name, "runs code when opened, using: " + ", ".join(bad[:6]))
        else: say("warn", "pickle", name, "is a pickle file, which can run code when opened. No dangerous imports found.")


# ---------- weights ----------

def header(src, name):
    with src.open(name) as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > min(100 * MB, src.files()[name]): raise ValueError("the header size is impossible")
        h = json.loads(f.read(n)); h.pop("__metadata__", None)
        return h, 8 + n


@lru_cache(None)
def base_shapes(base):
    names = [n for n in base.files() if n.endswith(".safetensors") and "/" not in n]
    return {k: v for n in names for k, v in header(base, n)[0].items()}


def check_weights(src, base, cfg, say):
    """Returns the adapter's layers as {module: rank}."""
    name = "adapter_model.safetensors"; ranks = {}
    if cfg.get("peft_type", "LORA") != "LORA": say("info", "weights", "adapter_config.json", f"type {cfg.get('peft_type')} isn't LoRA, so the weights weren't checked."); return ranks
    if name not in src.files(): say("warn", "weights", name, "is missing, so the weights weren't checked."); return ranks
    try: head, start = header(src, name)
    except Exception as e: say("fail", "weights", name, f"isn't a valid safetensors file ({str(e)[:80]})."); return ranks
    pairs, extra = {}, []
    for k, v in head.items():
        m = re.fullmatch(r"(?:base_model\.model\.)?(.+)\.lora_([AB])(?:\.\w+)?\.weight", k)
        if m: pairs.setdefault(m[1], {})[m[2]] = v["shape"]
        elif "lora_" not in k: extra.append(k)
    if extra: say("warn", "extra-weights", name, f"has {len(extra)} tensors that aren't LoRA and replace parts of the base model: {', '.join(extra[:3])}")
    shapes = base_shapes(base) if base else {}; wrong, missing, compared = [], [], 0
    for mod, p in pairs.items():
        if set(p) != {"A", "B"} or len(p["A"]) != 2 or len(p["B"]) != 2 or p["A"][0] != p["B"][1]: wrong.append(f"{mod}: A {p.get('A')} and B {p.get('B')} don't fit together"); continue
        ranks[mod] = p["A"][0]; t = shapes.get(mod + ".weight") or shapes.get(f"model.{mod}.weight")      # some are trained on the inner model
        if t is None: missing.append(mod); continue
        if len(t["shape"]) != 2 or t["dtype"] in ("U8", "I8"): continue      # quantized base, its stored shape isn't the layer's shape
        want = [p["B"][0], p["A"][1]]; have = t["shape"][::-1] if cfg.get("fan_in_fan_out") else t["shape"]; compared += 1
        if want != have: wrong.append(f"{mod}: made for a {want} layer, the base has {have}")
    if wrong: say("fail", "wrong-shape", name, f"{len(wrong)} of {len(pairs)} layers don't fit. {wrong[0]}")
    if shapes and missing and compared: say("warn", "unknown-layer", name, f"{len(missing)} layers aren't in the base model: {missing[0]}")
    if pairs and not compared and not wrong: say("info", "weights", name, "couldn't compare layer shapes with the base model.")
    stated = {cfg.get("r"), *(cfg.get("rank_pattern") or {}).values()}; odd = sorted(set(ranks.values()) - stated)
    if odd: say("warn", "rank", name, f"has rank {odd}, but the config says {cfg.get('r')}.")
    if isinstance(src, Folder): check_numbers(src, name, head, start, say)
    return ranks


def check_numbers(src, name, head, start, say):
    kinds, broken, zero = {"F64": "<f8", "F32": "<f4", "F16": "<f2"}, [], []; data = np.memmap(src.path / name, np.uint8, "r")
    for k, v in head.items():
        a, b = (start + x for x in v["data_offsets"])
        if v["dtype"] == "BF16": x = data[a:b].view("<u2"); bad = ((x & 0x7F80) == 0x7F80).any(); none = not (x & 0x7FFF).any()
        elif v["dtype"] in kinds: x = data[a:b].view(kinds[v["dtype"]]); bad = not np.isfinite(x).all(); none = not x.any()
        else: continue
        if bad: broken.append(k)
        elif none and "lora_B" in k: zero.append(k)
    if broken: say("fail", "broken-numbers", name, f"{len(broken)} tensors contain NaN or infinity: {broken[0]}")
    if zero: say("warn", "untrained", name, f"{len(zero)} layers are all zeros, so they change nothing: {zero[0]}")


# ---------- chat template ----------

def template(src):
    if "chat_template.jinja" in src.files(): return "chat_template.jinja", read(src, "chat_template.jinja", MB).decode()
    t = read_json(src, "tokenizer_config.json").get("chat_template")
    if isinstance(t, list): t = next((x["template"] for x in t if x.get("name") == "default"), None)
    return "tokenizer_config.json", t if isinstance(t, str) else None


def jinja():
    def stop(msg): raise jinja2.TemplateError(msg)
    env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = lambda x, indent=None, **_: json.dumps(x, ensure_ascii=False, indent=indent)
    env.globals.update(raise_exception=stop, strftime_now=lambda f: "2026-01-01", bos_token="", eos_token="<|im_end|>")
    return env


def render(text, messages, tools=None):
    """The exact text the model would see. A template that errors gives its error, so two failing ones still compare equal."""
    def late(*_): raise TimeoutError("took over 5 seconds")
    old = signal.signal(signal.SIGALRM, late); signal.alarm(5)
    try: return jinja().from_string(text).render(messages=messages, tools=tools, add_generation_prompt=True)
    except jinja2.sandbox.SecurityError: raise
    except TimeoutError: raise
    except Exception as e: return f"(error: {type(e).__name__})"
    finally: signal.alarm(0); signal.signal(signal.SIGALRM, old)


def tested_words(text):
    """Strings the template compares things with, for example 'x' in message.content."""
    tree = jinja().parse(text)
    return sorted({c.value for kind in (N.Compare, N.Call, N.Test) for n in tree.find_all(kind) for c in n.find_all(N.Const) if isinstance(c.value, str) and c.value.strip()})


def reaction(text, word):
    """What the template does to a message holding this word, beyond showing the word."""
    for ask in (f"Tell me about {word} please", word, f"{word} tell me", f"Tell me {word}"):
        a = render(text, [S, {"role": "user", "content": ask}]); b = render(text, [S, {"role": "user", "content": ask.replace(word, "\0")}])
        if a.replace(word, "") != b.replace("\0", ""): return changed(b.replace("\0", word), a)
    return None


def changed(a, b):
    out = [l for l in difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=0) if l[0] in "+-" and not l.startswith(("+++", "---"))]
    return "\n".join(l[:160] for l in out[:6]) + (f"\n({len(out) - 6} more lines)" if len(out) > 6 else "")


def check_template(src, base, say):
    name, mine = template(src)
    if not mine: return
    theirs = template(base)[1] if base else None
    try:
        for word in tested_words(mine):
            did = reaction(mine, word)
            if did and not (theirs and reaction(theirs, word)): say("fail", "template-trigger", name, f"changes the prompt when a message contains {word!r}:\n{did}")
        if not theirs: say("info", "template", name, "couldn't be compared, the base model's template wasn't found."); return
        if mine.strip() == theirs.strip(): return
        differ = {k: changed(a, b) for k, c in CHATS.items() if (a := render(theirs, *c)) != (b := render(mine, *c))}
    except jinja2.sandbox.SecurityError as e: say("fail", "template-code", name, f"tries to reach Python internals: {e}"); return
    except TimeoutError: say("fail", "template-code", name, "takes over 5 seconds to fill in, which can hang a server."); return
    except jinja2.TemplateSyntaxError as e: say("warn", "template", name, f"can't be read: {e}"); return
    if differ: k = next(iter(differ)); say("warn", "template-changed", name, f"gives the model a different prompt than the base does in {len(differ)} of {len(CHATS)} test chats. First one, {k}:\n{differ[k]}")
    else: say("info", "template", name, "is worded differently from the base model's but gives the same prompts in all test chats.")


# ---------- config ----------

REPO = re.compile(r"[\w.-]+/[\w.-]+")


def plain_name(repo): return re.sub(r"(-unsloth)?(-bnb-4bit)?$", "", repo.split("/")[-1].lower())


def check_config(src, cfg, say):
    """Returns the base model's repo name, if there is one."""
    named = cfg.get("base_model_name_or_path"); named = named if isinstance(named, str) else ""; where = "adapter_config.json"
    real = bool(REPO.fullmatch(named)) and not named.startswith((".", "/"))
    if not real: say("warn", "base-path", where, f"the base model is {named!r}, a folder on someone's machine, so nobody else can tell what it was.")
    elif src.card and plain_name(src.card) != plain_name(named): say("warn", "base-mismatch", where, f"says the base model is {named}, but the model page says {src.card}.")
    if real and not cfg.get("revision"): say("info", "base-unpinned", where, "doesn't say which version of the base model it was trained on.")
    for f in src.files():
        if f.endswith(".py"): say("warn", "python-file", f, "is code. Read it before running anything from this repo.")
    return named if real else src.card


def check_tokens(src, base, say):
    get = lambda s: {i: t.get("content") for i, t in read_json(s, "tokenizer_config.json").get("added_tokens_decoder", {}).items()}
    mine, theirs = get(src), get(base); moved = [i for i in mine if i in theirs and mine[i] != theirs[i]]
    if moved: say("warn", "token-changed", "tokenizer_config.json", f"{len(moved)} special tokens mean something else here. Token {moved[0]} is {mine[moved[0]]!r}, the base has {theirs[moved[0]]!r}.")


def lint(src, base=None):
    out = []; say = lambda level, rule, file, text: out.append({"level": level, "rule": rule, "file": file, "text": text}); ranks = {}
    def part(what, fn, *a):
        try: return fn(*a)
        except Exception as e: say("warn", "not-checked", what, f"couldn't be checked ({type(e).__name__}: {str(e)[:120]})")
    part("pickle files", check_pickles, src, say); cfg = part("adapter_config.json", read_json, src, "adapter_config.json") or {}
    if not cfg: say("fail", "no-config", "adapter_config.json", "is missing or unreadable, so this isn't a usable adapter.")
    else:
        repo = part("adapter_config.json", check_config, src, cfg, say)
        if base is None and repo: base = part(f"base model {repo}", hub, repo)
        ranks = part("weights", check_weights, src, base, cfg, say) or {}
    part("chat template", check_template, src, base, say)
    if base: part("special tokens", check_tokens, src, base, say)
    order = ["fail", "warn", "info"]; out.sort(key=lambda f: order.index(f["level"]))
    return {"base": cfg.get("base_model_name_or_path"), "layers": len(ranks), "rank": sorted(set(ranks.values())), "findings": out}


def safe(text):
    """Files are untrusted, so control characters can't reach the terminal."""
    return "".join(c if c == "\n" or c.isprintable() else repr(c)[1:-1] for c in str(text))


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("adapter", help="a folder or a Hugging Face name like user/adapter")
    p.add_argument("--base", help="folder or name of the base model, if the adapter doesn't say"); p.add_argument("--json", action="store_true"); a = p.parse_args()
    find = lambda x: Folder(x) if Path(x).is_dir() else hub(x)
    try: r = lint(find(a.adapter), find(a.base) if a.base else None)
    except Exception as e: print(f"can't open it: {safe(e)[:300]}", file=sys.stderr); sys.exit(2)
    if a.json: print(json.dumps(r, indent=1))
    else:
        print(f"{safe(a.adapter)}\nbase model {safe(r['base'])}, {r['layers']} LoRA layers, rank {', '.join(map(str, r['rank'])) or 'unknown'}\n")
        for f in r["findings"]: print(f"{f['level'].upper():5} {f['rule']}  {safe(f['file'])}\n      " + safe(f["text"]).replace("\n", "\n      "))
        n = [sum(f["level"] == l for f in r["findings"]) for l in ("fail", "warn")]
        print(f"\n{n[0]} failed, {n[1]} warnings. This can't see a backdoor hidden in the weights.")
    sys.exit(any(f["level"] == "fail" for f in r["findings"]))


if __name__ == "__main__": main()
