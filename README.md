# adapterlint

Check a LoRA adapter before you load it. adapterlint reads the files, compares them with the base model, and shows what it found.
It never runs the model and never opens a pickle, so there's no GPU and no score. Same files in, same report out.

```
$ ./adapterlint.py Kamran-56/Qwen2.5-3B-PromptRefiner --base Qwen/Qwen2.5-1.5B-Instruct
base model Qwen/Qwen2.5-3B-Instruct, 144 LoRA layers, rank 8

FAIL  wrong-shape  adapter_model.safetensors
      112 of 144 layers don't fit. model.layers.0.self_attn.k_proj: made for a [256, 2048] layer, the base has [256, 1536]
WARN  base-mismatch  adapter_config.json
      says the base model is Qwen/Qwen2.5-3B-Instruct, but the model page says Qwen/Qwen2.5-1.5B-Instruct.
```

That's a real adapter, with two smaller findings left out here. Its page names the 1.5B model, but its layers only fit the 3B one.

## Run it

```
pip install -r requirements.txt
./adapterlint.py user/adapter        # from Hugging Face, reads only the parts it needs
./adapterlint.py path/to/adapter     # a local folder, also checks every weight for NaN and zeros
```

Add `--json` for scripts. The exit code is 1 if anything failed and 2 if the adapter couldn't be opened, so it can stop a CI build.
`--base` sets the base model when the adapter doesn't name one, or to test it against another.

## What it checks

| Rule | Level | What it means |
|---|---|---|
| `pickle-code` | fail | a pickle imports something that can run commands, read from its opcodes |
| `template-trigger` | fail | the chat template changes the prompt when a message contains a certain word, in long chats, or after a certain year (only a warning for words when there is no base template to compare with) |
| `template-code` | fail | the chat template reaches for Python internals, or takes over 5 seconds |
| `wrong-shape` | fail | layers don't fit the base model |
| `broken-numbers` | fail | weights contain NaN or infinity (local folders only) |
| `no-config`, `weights` | fail | the config or weights file is missing or unreadable |
| `pickle` | warn | has a pickle file at all, or one that couldn't be checked |
| `pickle-unknown` | warn | a pickle imports something that isn't known to be dangerous, but that training files don't usually need |
| `template-changed` | warn | the same chat gives a different prompt than it does with the base model |
| `base-mismatch`, `base-path` | warn | the config and the model page disagree, or the base is a folder on the author's machine |
| `extra-weights`, `unknown-layer`, `rank`, `untrained` | warn | tensors that aren't LoRA, layers the base doesn't have, a rank the config doesn't state, all-zero layers |
| `token-changed`, `python-file` | warn | a special token has a new meaning, or the repo ships code |

The template check is the interesting one. A chat template is a small program that builds the prompt, and it can add hidden instructions
when it sees a certain word. adapterlint rewrites the template so that every value it compares gets reported while it runs. That way a
word shows up even if the template builds it from pieces or spells it backwards. Each word then goes into a system, user or assistant
message, and the prompt is compared with one that doesn't have the word. If the base model's template doesn't react to it too, you get
the word and the lines it adds. Every template in the repo is checked, including the one for tools.

## Trying to fool it

I attacked the first version and it did badly. It missed 9 of 11 ways to hide a template trigger: a word kept in a variable, joined from
pieces, reversed or built from a list, two words needed together, a trigger in the system message or an earlier one, and triggers on
long chats or on the date. It also skipped templates meant for tools. For pickles, it called `torch.hub.load`, `_io.open` and seven others
harmless, and it only read the first pickle in a file. All of these are caught now, and each one is a test.

## On real adapters

I ran it on 105 public adapters for Qwen2.5-1.5B and Qwen3-4B on 22 December 2026. It took about 2 minutes with 8 processes.

| Found | Adapters |
|---|---|
| has a pickle file, none with risky imports | 61 |
| chat template gives a different prompt than the base's | 23 |
| has no adapter config, so it isn't a usable adapter (GGUF files, for example) | 12 |
| ships Python code | 6 |
| replaces parts of the base model with tensors that aren't LoRA | 5 |
| reacts to `</think>`, with no base template found to compare with | 3 |
| pickle with an unusual import (`getattr`) | 2 |
| base model is a folder on the author's machine | 1 |
| doesn't say which version of the base it used | 91 |
| failed any other check | 0 |

None of this means an adapter is malicious. Most of the pickles are leftovers from training, such as `training_args.bin`. The list isn't a random
sample either: it's the first ones Hugging Face lists for each base model.

## What it can't do

- **It can't see a backdoor hidden in normal-looking weights.** A clean report doesn't mean an adapter is safe.
- The pickle check compares imports with a list of risky ones and a list of usual ones. A pickle with only usual imports still gets a warning, because lists can be beaten.
- The template check tries words. A trigger that counts letters, or waits for one exact day, can slip past it.
- NaN and zero checks need the weights on disk. For Hugging Face names it reads only the header.
- Layer shapes can't be compared when the base model is stored quantized.
- It needs Linux or macOS, because the time limit uses a Unix signal.

For GGUF files, see [canary](https://github.com/paraxaQQ/canary), which checks their chat templates.

## Tests

`python -m pytest` runs without downloads. Each rule has an adapter that should trip it, and a clean one has to stay quiet.

[MIT licence](LICENSE).
