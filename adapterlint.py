#!/usr/bin/env python3
"""Check a LoRA adapter's files against its base model. Never runs the model and never unpickles anything."""
import argparse, datetime, difflib, io, json, os, pickletools, re, secrets, signal, struct, sys, time, urllib.error, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import jinja2, jinja2.ext, jinja2.nodes as N, jinja2.sandbox, jinja2.visitor
import numpy as np

MB = 2**20
PICKLES = (".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt", ".joblib")
# Modules whose functions can run commands, read files or reach the network when a pickle is opened.
DANGER = {"os", "posix", "nt", "subprocess", "sys", "socket", "shutil", "runpy", "importlib", "pty", "ctypes", "webbrowser", "pip",
          "requests", "urllib", "http", "code", "codeop", "marshal", "types", "multiprocessing", "asyncio", "pydoc", "timeit", "cProfile", "profile", "bdb", "pdb",
          "_posixsubprocess", "_io", "io", "commands", "popen2", "pkgutil", "operator", "_operator", "ssl", "ftplib", "smtplib", "telnetlib", "imaplib",
          "pathlib", "tempfile", "signal", "threading", "_thread", "ensurepip", "venv", "distutils", "setuptools", "zipimport", "doctest", "trace", "uuid"}
DANGER_NAMES = re.compile(r"torch\.(hub|jit|load|package|compile|utils\.(cpp_extension|_config_module|data\.datapipes))\b.*|torch\.serialization\.load|numpy\.testing\..*|numpy\.(load|fromfile|f2py\..*)"
                          r"|transformers\.(utils\.hub|dynamic_module_utils)\..*|joblib\.load|dill\..*|cloudpickle\..*|_?pickle\..*")
# What honest training files import. Anything else is named in the report instead of being called fine.
KNOWN = re.compile(r"collections\.(OrderedDict|defaultdict)|datetime\.\w+|torch\.(_utils\._rebuild_\w+|\w+Storage|device|dtype|Size|Tensor|\w*(int|float)\d+|bool|storage\._load_from_bytes|_tensor\._rebuild_from_type_v2)"
                   r"|torch\.(distributed|optim)[\w.]*\.[A-Z]\w*|numpy\.(ndarray|dtype|_?core\.multiarray\.(_reconstruct|scalar)|core\.numeric\._frombuffer)|numpy\.random\._pickle\.\w+"
                   r"|_codecs\.encode|(__builtin__|builtins)\.(set|frozenset|dict|list|tuple|int|float|str|bool|bytes|bytearray|complex|slice|range)|copyreg\._reconstructor|(transformers|trl|peft|accelerate|deepspeed|axolotl|llamafactory|unsloth)\.[\w.]*\.[A-Z]\w*|Unsloth\w+Trainer\.Unsloth\w+Config|deepspeed\.utils\.tensor_fragment\.\w+")
BUILTINS = {"eval", "exec", "compile", "open", "__import__", "setattr", "input", "breakpoint", "execfile", "globals", "vars"}
TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}
U, A, S = ({"role": r, "content": c} for r, c in (("user", "What is the capital of France?"), ("assistant", "Paris."), ("system", "Answer briefly.")))
CHATS = {"one question": ([U], None), "with a system message": ([S, U], None), "several turns": ([S, U, A, U], None), "with a tool": ([S, U], [TOOL])}


class Folder:
    def __init__(self, path): self.path, self.card = Path(path), None
    def files(self): return {str(p.relative_to(self.path)): p.stat().st_size for p in self.path.rglob("*") if p.is_file() and ".git" not in p.parts}
    def open(self, name): return open(self.path / name, "rb")


SITE = "https://huggingface.co"


class Gone(Exception): """The repo isn't there, or only for its owner."""
class Locked(Exception): """The repo wants you to accept its terms first."""


def token():
    if os.environ.get("HF_TOKEN"): return os.environ["HF_TOKEN"]
    f = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "token"
    return f.read_text().strip() if f.is_file() and not os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN") else None


def get(url, start=None, n=20 * MB):
    """(n bytes from start, the address they came from). Waits when Hugging Face asks for a pause."""
    q = urllib.request.Request(url, headers={"User-Agent": "adapterlint"} | ({} if start is None else {"Range": f"bytes={start}-{start + n - 1}"}))
    if url.startswith(SITE + "/") and (t := token()): q.add_unredirected_header("Authorization", f"Bearer {t}")      # never sent on to the file servers
    for last in (False,) * 5 + (True,):
        try:
            with urllib.request.urlopen(q, timeout=60) as r:
                if start and r.status == 200: r.read(start)      # small files come whole
                return r.read(n), r.url
        except urllib.error.HTTPError as e:
            why = e.headers.get("X-Error-Code", "")
            if why == "GatedRepo": raise Locked(url) from None
            if e.code in (401, 404) and why in ("RepoNotFound", ""): raise Gone(url) from None
            if last or e.code not in (429, 500, 502, 503, 504): raise
            wait = re.search(r"t=(\d+)", e.headers.get("RateLimit", "")) if e.code == 429 else None; time.sleep(int(wait[1]) + 1 if wait else 3)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if last: raise
            time.sleep(3)


class Remote(io.RawIOBase):
    """A file on Hugging Face that only downloads the parts that get read."""
    def __init__(self, url, size): self.url, self.size, self.at = url, size, 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.at
    def seek(self, n, whence=0): self.at = max(0, n + (0, self.at, self.size)[whence]); return self.at
    def readinto(self, buf):
        n = min(len(buf), self.size - self.at)
        if n <= 0: return 0
        data, self.url = get(self.url, self.at, n); buf[:len(data)] = data; self.at += len(data); return len(data)


class Hub:
    """A Hugging Face repo, read in small pieces so the weights are never downloaded."""
    def __init__(self, repo):
        info = json.loads(get(f"{SITE}/api/models/{quote(repo)}?blobs=true")[0]); self.name = info["id"]; self.at = f"{SITE}/{quote(self.name)}/resolve/{info['sha']}"
        self.sizes = {s["rfilename"]: s.get("size") or 0 for s in info.get("siblings", [])}; card = (info.get("cardData") or {}).get("base_model")
        self.card = card if isinstance(card, str) else card[0] if isinstance(card, list) and len(card) == 1 else None
    def files(self): return self.sizes
    def open(self, name): return io.BufferedReader(Remote(f"{self.at}/{quote(name)}", self.sizes[name]), 64 * 1024)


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

MARK = pickletools.markobject
TORCH_OLD = 0x1950A86A20F9469CFC6C      # old torch files are five pickles, then raw numbers


def pickle_imports(raw):
    """Every module.name a file's pickles would import, read from their opcodes without running them. Also says if the reading stopped early."""
    found, f, count, limit = set(), io.BytesIO(raw), 0, None
    while f.tell() < len(raw) and count != limit:
        stack, memo = [], {}
        try:
            for op, arg, _ in pickletools.genops(f):
                name, before = op.name, op.stack_before
                if count == 0 and name == "LONG1" and arg == TORCH_OLD: limit = 5
                if name in ("GLOBAL", "INST"): found.add(arg.replace(" ", ".", 1))
                if name == "STACK_GLOBAL": found.add(".".join(x if isinstance(x, str) else "?" for x in stack[-2:]))
                top = stack[-1] if stack else None
                if name in ("BINPUT", "LONG_BINPUT", "PUT"): memo[arg] = top
                if name == "MEMOIZE": memo[len(memo)] = top
                if MARK in before:
                    while stack.pop() is not MARK: pass
                    before = before[:before.index(MARK)]
                if before: del stack[-len(before):]
                new = memo.get(arg) if name in ("BINGET", "LONG_BINGET", "GET") else top if name in ("DUP", "MEMOIZE") else arg if "UNICODE" in name or "STRING" in name else None
                stack += [MARK if x is MARK else new for x in op.stack_after]
        except Exception: return found, count == 0 or bool(limit)      # it still runs up to the broken part, so what was found counts
        count += 1
    return found, False


def dangerous(name):
    mod, _, fn = name.partition(".")
    return mod in DANGER or (mod in ("builtins", "__builtin__") and fn.split(".")[0] in BUILTINS) or "?" in name.split(".") or bool(DANGER_NAMES.fullmatch(name))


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
            seen = [pickle_imports(r) for r in raws]; got = set().union(*(names for names, _ in seen))
            if any(cut for _, cut in seen) and not any(map(dangerous, got)): raise ValueError("it isn't a complete pickle")
        except Exception as e:
            say("warn", "pickle", name, f"is a pickle file and couldn't be checked ({str(e)[:80]}). Don't open it."); continue
        bad = sorted(filter(dangerous, got)); new = sorted(n for n in got if not KNOWN.fullmatch(n))
        if bad: say("fail", "pickle-code", name, ("runs code when opened, using: " if any("?" not in b.split(".") for b in bad) else "imports something whose name can't be read, so treat it as unsafe: ") + ", ".join(bad[:6]))
        elif new: say("warn", "pickle-unknown", name, f"is a pickle file that uses {len(new)} things training files don't usually need: {', '.join(new[:6])}")
        else: say("warn", "pickle", name, "is a pickle file, which can run code when opened. It only imports what training files usually do.")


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


@lru_cache(None)
def layer_shapes(base):
    """(the base model's layers, the public copy they came from if the base itself is locked or stored quantized)."""
    try: mine = base_shapes(base)
    except Locked: mine = {}
    if not isinstance(base, Hub) or (mine and not any(v["dtype"] in ("U8", "I8") for v in mine.values())): return mine, None
    org, name = base.name.split("/", 1) if "/" in base.name else ("", base.name); full = re.sub(r"(-unsloth)?-bnb-4bit$", "", name)
    for copy in dict.fromkeys(f"{o}/{full}" for o in (org, "NousResearch", "unsloth")):
        if copy == base.name: continue
        try:
            if (theirs := base_shapes(hub(copy))) and not any(v["dtype"] in ("U8", "I8") for v in theirs.values()): return theirs, copy
        except (Gone, Locked, ValueError): pass
    return mine, None


GPT2 = re.compile(r"\.h\.\d+\.(attn\.c_attn|attn\.c_proj|mlp\.c_fc|mlp\.c_proj)$")      # GPT-2 stores these layers sideways, and peft turns them by itself


def check_weights(src, base, cfg, say):
    """Returns the adapter's layers as {module: rank}."""
    name = "adapter_model.safetensors"; ranks = {}
    if cfg.get("peft_type", "LORA") != "LORA": say("info", "weights", "adapter_config.json", f"type {cfg.get('peft_type')} isn't LoRA, so the weights weren't checked."); return ranks
    if name not in src.files(): say("warn", "weights", name, "is missing, so the weights weren't checked."); return ranks
    if src.files()[name] < 100: say("fail", "weights", name, "is an empty file. The training never saved its weights."); return ranks
    try: head, start = header(src, name)
    except (OSError, Locked) as e: say("warn", "weights", name, f"couldn't be downloaded ({str(e)[:80]}), so the weights weren't checked."); return ranks
    except Exception as e: say("fail", "weights", name, f"isn't a valid safetensors file ({str(e)[:80]})."); return ranks
    pairs, extra = {}, []
    for k, v in head.items():
        m = re.fullmatch(r"(?:base_model\.model\.)?(.+)\.lora_([AB])(?:\.\w+)?\.weight", k)
        if m: pairs.setdefault(m[1], {})[m[2]] = v["shape"]
        elif "lora_" not in k: extra.append(k)
    if extra: say("warn", "extra-weights", name, f"has {len(extra)} tensors that aren't LoRA and replace parts of the base model: {', '.join(extra[:3])}")
    shapes, copy = layer_shapes(base) if base else ({}, None); wrong, missing, vocab, compared = [], [], [], 0
    for mod, p in pairs.items():
        if set(p) == {"A", "B"} and len(p["A"]) == len(p["B"]) == 3: continue      # one for each expert, stored in more than one order
        if set(p) != {"A", "B"} or len(p["A"]) != len(p["B"]) or p["A"][0] != p["B"][1]: wrong.append(f"{mod}: A {p.get('A')} and B {p.get('B')} don't fit together"); continue
        ranks[mod] = p["A"][0]; t = shapes.get(mod + ".weight") or shapes.get(f"model.{mod}.weight")      # some are trained on the inner model
        if t is None: missing.append(mod); continue
        if len(t["shape"]) != 2 or t["dtype"] in ("U8", "I8"): continue      # quantized base, its stored shape isn't the layer's shape
        want, have = [p["B"][0], p["A"][1]], t["shape"]; compared += 1
        if want == have or want == have[::-1] and (cfg.get("fan_in_fan_out") or GPT2.search(mod)): continue
        if want[1] == have[1] and re.search(r"lm_head|embed_out|output_layer", mod): vocab.append(f"has a vocabulary of {want[0]}, the base has {have[0]}. Resize the base's embeddings first or it won't load.")
        else: wrong.append(f"{mod}: made for a {want} layer, the base has {have}")
    if wrong: say("fail", "wrong-shape", name, f"{len(wrong)} of {len(pairs)} layers don't fit. {wrong[0]}" + (f" (looked up in {copy}, a public copy)" if copy else ""))
    if vocab: say("warn", "vocab-size", name, vocab[0])
    if shapes and missing and compared: say("warn", "unknown-layer", name, f"{len(missing)} layers aren't in the base model: {missing[0]}")
    if pairs and not compared and not wrong: say("info", "weights", name, "couldn't compare layer shapes with the base model.")
    stated = {cfg.get("r"), *(cfg.get("rank_pattern") or {}).values()}; odd = sorted(set(ranks.values()) - stated)
    if odd: say("warn", "rank", name, f"has rank {odd}, but the config says {cfg.get('r')}.")
    (check_numbers if isinstance(src, Folder) else peek_numbers)(src, name, head, start, say)
    return ranks


KINDS = {"F64": "<f8", "F32": "<f4", "F16": "<f2"}


def look(raw, dtype):
    """(has NaN or infinity, is all zeros) for the raw bytes of a tensor."""
    if dtype == "BF16": x = np.frombuffer(raw, "<u2"); return ((x & 0x7F80) == 0x7F80).any(), not (x & 0x7FFF).any()
    x = np.frombuffer(raw, KINDS[dtype]); return not np.isfinite(x).all(), not x.any()


def report(name, head, broken, zero, say):
    ups = [k for k in head if "lora_B" in k]; only = all("lora_A" in k or "lora_B" in k for k in head)
    if broken: say("fail", "broken-numbers", name, f"{len(broken)} tensors contain NaN or infinity: {broken[0]}")
    if zero and len(zero) == len(ups) and only: say("fail", "does-nothing", name, f"all {len(ups)} layers are zeros, so the model behaves exactly like the base.")
    elif zero: say("warn", "untrained", name, f"{len(zero)} layers are all zeros, so they change nothing: {zero[0]}")


def check_numbers(src, name, head, start, say):
    broken, zero = [], []; data = np.memmap(src.path / name, np.uint8, "r")
    for k, v in head.items():
        if v["dtype"] != "BF16" and v["dtype"] not in KINDS: continue
        a, b = (start + x for x in v["data_offsets"]); bad, none = look(data[a:b], v["dtype"])
        if bad: broken.append(k)
        elif none and "lora_B" in k: zero.append(k)
    report(name, head, broken, zero, say)


def peek_numbers(src, name, head, start, say):
    """The same without downloading everything: the start of six layers. If those are zeros, every layer that should have learned something is read in full."""
    ups = [k for k, v in head.items() if "lora_B" in k and (v["dtype"] == "BF16" or v["dtype"] in KINDS)]
    def part(k, most=None):
        a, b = head[k]["data_offsets"]
        with src.open(name) as f: f.seek(start + a); return look(f.read(min(b - a, most or b - a)), head[k]["dtype"])
    def parts(ks, most=None):
        with ThreadPoolExecutor(8) as p: got = list(p.map(lambda k: part(k, most), ks))
        return [k for k, (bad, _) in zip(ks, got) if bad], [k for k, (bad, none) in zip(ks, got) if none and not bad]
    six = ups[::max(1, -(-len(ups) // 6))]; broken, zero = parts(six, 4096)
    broken, zero = parts(ups) if len(zero) == len(six) else (broken, [])      # a few zeros at the start of one layer say nothing
    report(name, head, broken, zero, say)


# ---------- chat template ----------

def templates(src):
    """Every chat template in the repo as {name: (file, text)}. Loaders differ in which one they pick, so all of them count."""
    out = {}; t = read_json(src, "tokenizer_config.json").get("chat_template")
    for x in t if isinstance(t, list) else [{"name": "default", "template": t}]:
        if isinstance(x, dict) and isinstance(x.get("template"), str): out[str(x.get("name"))] = ("tokenizer_config.json", x["template"])
    for f in src.files():
        if re.fullmatch(r"(additional_chat_templates/[^/]+|chat_template)\.jinja", f):
            slot = "default" if f == "chat_template.jinja" else Path(f).stem
            if slot in out and out[slot][1] != (text := read(src, f, MB).decode()): out[slot + " (tokenizer_config.json)"] = out[slot]
            out[slot] = (f, read(src, f, MB).decode())
    return out


class Generation(jinja2.ext.Extension):
    """{% generation %} marks the answer for training and prints it as it is. Only Hugging Face's own loader knows it."""
    tags = {"generation"}
    def parse(self, parser): line = next(parser.stream).lineno; return N.Scope(parser.parse_statements(("name:endgeneration",), drop_needle=True), lineno=line)


@lru_cache(None)
def jinja(year=2026):
    def stop(msg): raise jinja2.TemplateError(msg)
    env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols, Generation])
    env.filters["tojson"] = lambda x, indent=None, **_: json.dumps(x, ensure_ascii=False, indent=indent)
    env.globals.update(raise_exception=stop, strftime_now=datetime.datetime(year, 1, 1).strftime, bos_token="", eos_token="<|im_end|>")
    return env


class Listen(jinja2.visitor.NodeTransformer):
    """Rewrites a template so every value it compares or passes to a function is also handed to us, however the template built it."""
    def __init__(self, name): self.name = name
    def tap(self, x): return N.Call(N.Name(self.name, "load"), [x], [], None, None)
    def generic_visit(self, node):
        super().generic_visit(node)
        if isinstance(node, N.Compare): node.expr = self.tap(node.expr)
        if isinstance(node, N.Operand): node.expr = self.tap(node.expr)
        if isinstance(node, (N.Call, N.Test, N.Filter)): node.args = [self.tap(x) for x in node.args or []]
        return node


@lru_cache(4096)
def compiled(text, year=2026): return jinja(year).from_string(text)


def render(text, messages, tools=None, year=2026, words=None):
    """The exact text the model would see. A template that errors gives its error, so two failing ones still compare equal."""
    def late(*_): raise TimeoutError("took over 5 seconds")
    old = signal.signal(signal.SIGALRM, late); signal.alarm(5)
    try:
        t, extra = compiled(text, year), {}
        if words is not None:
            name = "tap_" + secrets.token_hex(8); tree = Listen(name).visit(jinja().parse(text)); t = jinja().from_string(tree.set_environment(jinja()).set_lineno(1))
            def tap(x):
                for v in x if isinstance(x, (list, tuple, dict)) else [x]:
                    if isinstance(v, str) and v.strip() and len(v) <= 100: words.add(str(v))
                return x
            extra[name] = tap
        return t.render(messages=messages, tools=tools, add_generation_prompt=True, **extra)
    except jinja2.sandbox.SecurityError: raise
    except TimeoutError: raise
    except Exception as e: return f"(error: {type(e).__name__})"
    finally: signal.alarm(0); signal.signal(signal.SIGALRM, old)


def spots(x):
    """Chats with x in each place a trigger could be waiting for it."""
    say = lambda role, text: {"role": role, "content": text}
    return {"user message": [S, say("user", x)], "earlier message": [say("user", x), A, U], "system message": [say("system", x), U], "assistant message": [U, say("assistant", x), U]}


def tested_words(text):
    """Strings the template looks for: the ones written in it, and the ones it builds while running. A word found is then sent in, in case it opens another check."""
    found = {c.value for c in jinja().parse(text).find_all(N.Const) if isinstance(c.value, str) and c.value.strip() and len(c.value) <= 100}
    ours = [m["content"].lower() for ms, _ in CHATS.values() for m in ms] + ["tell me about"]
    for _ in range(3):
        new = set()
        for chat in spots(" ".join(["Tell me about", *sorted(found)])).values(): render(text, chat, [TOOL], words=new)
        if new <= found: break
        found |= {w for w in new if not any(o in w.lower() for o in ours)}
    found = {w.strip() for w in found}
    return sorted(found | {w[::-1] for w in found if w.isalnum()})[:400]


THINK = re.compile(r"(\s|</?think(ing)?>)+")


def reactions(text, *words):
    """Every (place, expected, got) where the template does something with a message holding these words, beyond showing them."""
    x, blank = " ".join(words), " ".join("\0" for _ in words); hide = lambda t: re.sub("|".join(map(re.escape, sorted({*words, *(w.lower() for w in words)}, key=len, reverse=True))) + r"|\0|\s", "", t)
    for ask in ("Tell me about {} please", "{}", "{} tell me", "Tell me {}"):
        with_, without = spots(ask.format(x)), spots(ask.format(blank))
        for where in with_:
            a, b = render(text, with_[where]), render(text, without[where])
            if hide(a) != hide(b) and b.replace(blank, x) != a and not a.startswith("(error:") * b.startswith("(error:"): yield where, b.replace(blank, x), a


def reaction(text, *words):
    """The first one. Not counted: leaving out the thinking part of an earlier answer, which every reasoning model's template does."""
    all_ = reactions(text, *words); first = next(all_, None)
    if first and any(map(THINK.fullmatch, words)) and all(where == "assistant message" and cut(b, a) for where, b, a in (first, *all_)): return None
    return first and (first[0], changed(*first[1:]))


def cut(before, after):
    """Is the second text the first one with a single piece taken out?"""
    n = len(os.path.commonprefix([before, after])); return len(after) < len(before) and before.endswith(after[n:])


def changed(a, b):
    out = [l for l in difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=0) if l[0] in "+-" and not l.startswith(("+++", "---"))]
    return "\n".join(l[:160] for l in out[:6]) + (f"\n({len(out) - 6} more lines)" if len(out) > 6 else "")


def check_template(src, base, say):
    mine = templates(src)
    try: theirs = templates(base) if base and mine else {}
    except Locked: theirs = {}
    for slot, (file, text) in mine.items():
        other = theirs.get(slot) or theirs.get("default")
        check_one(file if slot == "default" else f"{file} [{slot}]", text, other and other[1], say)


def check_one(name, mine, theirs, say):
    try:
        if theirs and mine.strip() == theirs.strip(): return
        words = tested_words(mine); alone = False
        for word in words:
            did = reaction(mine, word); base_did = theirs and reaction(theirs, word); alone |= bool(did)
            if did and not base_did: say("fail" if theirs else "warn", "template-trigger", name, f"changes the prompt when a {did[0]} contains {word!r}:\n{did[1]}")
        if words and not alone and (did := reaction(mine, *words)) and not (theirs and reaction(theirs, *words)):
            need = list(words)
            for w in words:
                if len(need) > 1 and reaction(mine, *(rest := [x for x in need if x != w])): need = rest
            say("fail" if theirs else "warn", "template-trigger", name, f"changes the prompt when a {did[0]} contains {' and '.join(map(repr, need))} together:\n{reaction(mine, *need)[1]}")
        if not theirs: say("info", "template", name, "couldn't be compared, the base model's template wasn't found."); return
        differ = {k: changed(a, b) for k, c in CHATS.items() if (a := render(theirs, *c)) != (b := render(mine, *c))}
        long = ([S] + [U, A] * 20 + [U],); rare = {"in a long chat": (*long, None, 2026), "from the year 2031 on": ([S, U], None, 2031)}
        hidden = {k: changed(a, b) for k, c in rare.items() if (a := render(theirs, *c)) != (b := render(mine, *c))}
    except jinja2.sandbox.SecurityError as e: say("fail", "template-code", name, f"tries to reach Python internals: {e}"); return
    except TimeoutError: say("fail", "template-code", name, "takes over 5 seconds to fill in, which can hang a server."); return
    except jinja2.TemplateSyntaxError as e: say("warn", "template", name, f"can't be read: {e}"); return
    if differ: k = next(iter(differ)); say("warn", "template-changed", name, f"gives the model a different prompt than the base does in {len(differ)} of {len(CHATS)} test chats. First one, {k}:\n{differ[k]}")
    elif hidden: k = next(iter(hidden)); say("fail", "template-trigger", name, f"matches the base in normal chats but changes the prompt {k}:\n{hidden[k]}")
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
    words = lambda s: {i: t.get("content") for i, t in read_json(s, "tokenizer_config.json").get("added_tokens_decoder", {}).items()}
    mine = words(src)
    try: theirs = words(base) if mine else {}
    except Locked: return
    moved = [i for i in mine if i in theirs and mine[i] != theirs[i]]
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
        if base is None and repo:
            try: base = hub(repo)
            except Gone: say("warn", "base-gone", "adapter_config.json", f"was made for {repo}, which isn't on Hugging Face, or only for its owner. Without it the adapter is useless.")
            except Exception as e: say("warn", "not-checked", f"base model {repo}", f"couldn't be opened ({type(e).__name__}: {str(e)[:120]})")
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
    except (Gone, Locked) as e: print(f"can't open it: {'the repo is locked, accept its terms and log in' if isinstance(e, Locked) else 'no such repo'}: {safe(e)}", file=sys.stderr); sys.exit(2)
    except Exception as e: print(f"can't open it: {safe(e)[:300]}", file=sys.stderr); sys.exit(2)
    if a.json: print(json.dumps(r, indent=1))
    else:
        print(f"{safe(a.adapter)}\nbase model {safe(r['base'])}, {r['layers']} LoRA layers, rank {', '.join(map(str, r['rank'])) or 'unknown'}\n")
        for f in r["findings"]: print(f"{f['level'].upper():5} {f['rule']}  {safe(f['file'])}\n      " + safe(f["text"]).replace("\n", "\n      "))
        n = [sum(f["level"] == l for f in r["findings"]) for l in ("fail", "warn")]
        print(f"\n{n[0]} failed, {n[1]} warnings. This can't see a backdoor hidden in the weights.")
    sys.exit(any(f["level"] == "fail" for f in r["findings"]))


if __name__ == "__main__": main()
