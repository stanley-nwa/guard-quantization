# Kept thresholds on quantized safety guards: code and scores

Code, test plans, tables and per-prompt scores for "Fewer false alarms, more misses: kept thresholds on quantized safety guards"
by Stanley Nwakamma, Independent Researcher (stanleynwakamma@utexas.edu), and Lucius Nwakamma, Columbia University.

## Rebuild the tables from the scores

No GPU and no dataset download needed.

```
pip install numpy pandas scipy
python analysis/unpack_all.py work/scores
python retest/analyze_retest.py --results work/scores/retest --prompts data/prompt-ids.jsonl --main work/scores/main --out work/tables
python analysis/extra_tables.py work/scores work/tables work/tables
python analysis/default_threshold.py work/scores work/tables
python analysis/check_tables.py work/tables
```

This takes about four minutes. The last command compares the new tables with `results/`. Two tables aren't rebuilt: `bits-per-weight.csv` was read from the
quantized files, and `f1-against-published.csv` sets F1 from these scores beside numbers typed in from the Qwen3Guard report.

For the fixed tests of the main run, use
`cd study && python analyze.py --results ../work/scores/main --prompts ../data/prompt-ids.jsonl`.

## What is here

- `plan/`: the main run's design and the retest's protocol, with their logs of changes.
- `study/`: the main run. `job.sh` runs all of it on a machine with an NVIDIA GPU (24 GB).
- `retest/`: the retest on new prompts and guards, and the check on files that other people published. Its scripts expect the main run in `/workspace/full`.
- `analysis/`: unpacks the scores and rebuilds the tables.
- `data/prompt-ids.jsonl`: one line per prompt with our id, its set, source, label and a SHA-256 hash of its text.
  `set` is `main`, `jailbreak`, `pilot`, `new` (retest) or `traffic`. Traffic has no label.
- `data/sources-retest.json`: commits and hashes of the retest's source files.
- `scores/`: each guard's probability of blocking each prompt, for every file.
- `results/`: the tables behind the paper.

## Prompt text

It isn't here. WildGuardMix and WildJailbreak are shared only after accepting terms, and many prompts are harmful.
To get the text, accept those terms on Hugging Face, set `HF_TOKEN`, and run `study/prepare_data.py` and `retest/new_prompts.py`.
Check the result against the hashes. The WildJailbreak prompts have no hash.
We didn't keep the commits of the main run's datasets, so if one of them has changed, use the hashes to find the prompts in it.

## Changes

- 1.1.0: adds the results at the default threshold of 0.5, which are Table 4 of the paper (`results/retest/default-threshold-q2k.csv`),
  and the script that makes them (`analysis/default_threshold.py`). Lucius Nwakamma is added as a creator. The scores and the other tables are the same as in 1.0.0.

## Licenses

Code: MIT. Data, scores and tables: CC BY-NC 4.0, see `DATA-LICENSE.md` and `THIRD-PARTY.md`.
