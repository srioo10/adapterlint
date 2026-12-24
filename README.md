# adapterlint

**Checks a LoRA adapter before you load it.** It reads the files, compares them with the base model, and tells you what's wrong.

A LoRA adapter is a small add-on that changes how an AI model behaves. People share hundreds of thousands of them, and nobody checks whether they work.

```
$ ./adapterlint.py someone/PromptRefiner --base Qwen/Qwen2.5-1.5B-Instruct

FAIL  wrong-shape  adapter_model.safetensors
      112 of 144 layers don't fit. model.layers.0.self_attn.k_proj: made for a [256, 2048] layer, the base has [256, 1536]
WARN  base-mismatch  adapter_config.json
      says the base model is Qwen/Qwen2.5-3B-Instruct, but the model page says Qwen/Qwen2.5-1.5B-Instruct.
```

(A real adapter with its name changed, shortened. Its page names a model it doesn't even fit.)

It never runs the model, so you don't need a GPU. It never opens a pickle file either, because opening one can run code on your computer.

## I checked 5,000 real ones

One random adapter each from 5,000 different people on Hugging Face. **149 of them are broken, about 1 in 34.**

| What's wrong | Adapters |
|---|---|
| does nothing: every layer is zeros | 120 |
| the numbers are NaN or infinity | 11 |
| the weights file is empty | 11 |
| the layers don't fit the model it names | 6 |
| the config isn't valid JSON | 2 |

(One of them is broken in two ways.)

The biggest group is the strange one. Nothing warns you about those 120. The model just answers exactly like it did before.

More than half, 2,740, also come with a pickle file, the kind that can run code. None of the failures turned out to be an attack.

adapterlint was wrong too: it first flagged 174, and 25 of those were its own mistakes. I read the failures by hand and downloaded all the "does nothing" ones in full. 23 of the 25 are fixed. [How the survey works](results/survey_rule.md), [all the numbers](results/survey.json).

## Try it

```bash
git clone https://github.com/srioo10/adapterlint
cd adapterlint
pip install -r requirements.txt
./adapterlint.py user/adapter        # from Hugging Face, downloads only the parts it needs
./adapterlint.py path/to/adapter     # a folder on your computer
```

It also looks for hidden triggers: a chat template can quietly add instructions when a message contains a certain word, and adapterlint finds the word. [How that works, and every rule](docs/details.md).

## Limits

- **It can't see a backdoor hidden in normal-looking weights.** A clean report doesn't mean an adapter is safe.
- A trigger that counts letters, or waits for one exact day, can slip past it.
- It only checks weights stored as safetensors. In the survey, 529 adapters had none, so theirs weren't checked.
- It needs Linux or macOS.
