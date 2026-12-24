# The survey: how it works, written before it ran

Written 2026-12-25, after a practice run on 240 adapters and before the real one.

**What it asks.** How many of the LoRA adapters that people share on Hugging Face are broken, unsafe to open, or do nothing?

**The list.** Every public model tagged `peft` on 24 December 2026: 285,255. Of those, 272,371 have an `adapter_config.json` and weights, and aren't locked behind a form. 34,690 people and organisations made them.

**The sample.** 5,000 adapters from 5,000 different people, one picked at random for each. Picking adapters straight from the list would mostly count a few bulk uploaders: 20 accounts made 31% of them. So the numbers are about people who share an adapter, not about files. `survey.py run all.jsonl 7 240 5240 DIR` repeats it. The first 240 of the same shuffle were for practice and don't count.

**No account is used,** so it sees what a stranger sees.

**What counts.**
- An adapter that can't be opened is reported as such and stays out of the percentages.
- "Does nothing" means that every LoRA layer read is zeros and the file holds nothing else. The survey reads six layers per adapter. 40 of the hits, picked at random, get downloaded in full. If even one of those isn't all zeros, the number is dropped until every hit has been checked that way.
- Every other failure is read by hand. If a kind of failure turns out to be adapterlint's own mistake, it's taken out of the count and the README says how many there were.
- No names are published. If something looks like an attack, it goes to Hugging Face, not into the README.

The practice run found 8 of 240 that do nothing (all 8 confirmed in full) and four kinds of false alarm, which are fixed and tested.

## What happened

It ran on 25 December 2026 and all 5,000 opened. Two of the 40 "does nothing" hits had a few trained layers, so all 123 were downloaded in full, as the rule says. 120 are really all zeros. The counts are in [survey.json](survey.json).
