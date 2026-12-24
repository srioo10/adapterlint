# adapterlint in detail

## What it checks

| Rule | Level | What it means |
|---|---|---|
| `pickle-code` | fail | opening a pickle file would run something that can control your computer |
| `template-trigger` | fail | the chat template changes the prompt when a message contains a certain word, in long chats, or after a certain year. Only a warning when the base model's template wasn't found |
| `template-code` | fail | the chat template reaches for Python internals, or takes over 5 seconds |
| `wrong-shape` | fail | layers don't fit the base model |
| `broken-numbers` | fail | weights contain NaN or infinity |
| `does-nothing` | fail | every layer is zeros, so the model behaves exactly like the base |
| `no-config`, `weights` | fail | the config or the weights file is empty, broken or missing |
| `pickle`, `pickle-unknown` | warn | there's a pickle file, or one that imports something training files don't usually need |
| `template-changed` | warn | the same chat gives a different prompt than it does with the base model |
| `base-gone` | warn | the base model isn't on Hugging Face any more, or only for its owner |
| `base-mismatch`, `base-path` | warn | the config and the model page name different bases, or the base is a folder on the author's machine |
| `vocab-size` | warn | made for a bigger or smaller vocabulary, so it only loads after you resize the base |
| `extra-weights`, `unknown-layer`, `rank`, `untrained` | warn | tensors that aren't LoRA, layers the base doesn't have, a rank the config doesn't state, some all-zero layers |
| `token-changed`, `python-file` | warn | a special token has a new meaning, or the repo ships code |

## How it finds a hidden trigger

A chat template is a small program that builds the prompt, and it can add hidden instructions when it sees a certain word.

adapterlint rewrites the template so that every value it compares gets reported while it runs. That way a word shows up even if the template builds it from pieces or spells it backwards. Each word then goes into a system, user or assistant message, and the prompt is compared with one that doesn't have the word. If the base model's template doesn't react to it too, you get the word and the lines it adds. Every template in the repo is checked, including the one for tools.

## Trying to fool it

I attacked the first version and it did badly. It missed 9 of 11 ways to hide a trigger: a word kept in a variable, joined from pieces, reversed or built from a list, two words needed together, a trigger in the system message or an earlier one, and triggers on long chats or on the date. It also skipped templates meant for tools.

For pickles, it called `torch.hub.load`, `_io.open` and seven others harmless, and it only read the first pickle in a file.

All of these are caught now, and each one is a test.

## Scripts and CI

`--json` prints the report as JSON. The exit code is 1 if anything failed and 2 if the adapter couldn't be opened. `--base` sets the base model when the adapter doesn't name one, or tests it against another.

From Hugging Face it reads only the parts it needs. It looks at six layers, and reads all of them only if those six are zeros. A local folder gets every number checked.

## What the survey taught it

25 of the 174 adapters it first flagged weren't really broken:

| Mistake | Adapters | Now |
|---|---|---|
| a bigger or smaller vocabulary, which loads after resizing the base | 7 | a warning, `vocab-size` |
| convolution layers, which have more than two dimensions | 5 | fixed |
| GPT-2 stores its layers sideways | 4 | fixed |
| a template that leaves out the thinking part of old answers | 3 | fixed |
| "does nothing", with one to three trained layers it hadn't looked at | 3 | it reads every layer before saying so |
| a file it wasn't allowed to download | 1 | a warning |
| a template that treats `<tool_response>` in a special way, for a good reason | 1 | still flagged |
| a joblib file with a second pickle inside, so one import has no readable name | 1 | still flagged, because an attack could look the same |

## More limits

- The pickle check compares imports with a list of risky ones and a list of usual ones. Lists can be beaten, so every pickle gets at least a warning.
- Layer shapes can't be compared when the base model is only stored quantized.
- For GGUF files, see [canary](https://github.com/paraxaQQ/canary), which checks their chat templates.

## Tests

`python -m pytest` runs without downloads. Each rule has an adapter that should trip it, and a clean one has to stay quiet.
