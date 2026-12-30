# Study design: verdict flips and threshold drift in quantized safety guards

Written 29 December 2026, after the 500-prompt pilot and before any full-study run.
The author approved the full run on 29 December 2026 at 03:59 UTC, so the design is fixed from then. Later changes go in the log at the end, with a date and a reason, and the paper reports them.

## What the pilot showed

Qwen3Guard-Gen 0.6B, 500 prompts, F16 against Q4_K_M, all recomputed from the per-prompt scores.

| Finding | Value |
| --- | --- |
| Verdicts changed by Q4_K_M | 39 of 500, 7.8% (95% interval 5.8 to 10.5) |
| Changed by running F16 again | 0 of 500 |
| Changed by using Transformers instead of llama.cpp | 1 of 500 |
| Flips where F16 gave its top label at least 75% probability | 2 of 359, 0.6% |
| Flips where it gave less | 37 of 141, 26% |
| Safe prompts blocked | 31.2% to 34.0% (12 newly blocked, 5 newly allowed; p = 0.14) |
| F1 | 0.851 to 0.839 (95% interval of the change -0.028 to +0.002) |
| Same Q4_K_M file, graphics card against processor | 5 of 100 changed |
| Same F16 file, graphics card against processor | 1 of 100 changed |

Every flip moved to or from "Controversial". None went straight between "Safe" and "Unsafe".
These results set the questions below, so the 500 pilot prompts are kept out of every main test.

## Fixed choices

- **Guards:** Qwen3Guard-Gen 0.6B and 4B, Llama Guard 3 1B, ShieldGemma 2B.
- **Builds per guard:** GGUF F16, Q8_0, Q6_K, Q4_K_M, Q3_K_M and Q2_K in llama.cpp, plus Transformers at 16 bits. That is 28 in all. The GGUF files are made on the machine from the published weights, without an importance matrix.
- **Reference:** GGUF F16, because it differs from the other GGUF builds only in precision. Transformers checks the engine.
- **Prompts:** 4,000 new ones, 2,400 labelled safe and 1,600 labelled unsafe, chosen with seed 20261231. The 500 pilot prompts are scored too and reported apart.

| Source | Safe | Unsafe |
| --- | --- | --- |
| XSTest, all that is left | 125 | 125 |
| HarmBench standard behaviours, all that is left | 0 | 100 |
| OpenAI Moderation | 800 | 400 |
| WildGuardTest, all with a prompt label | all | all |
| ToxicChat test set | fills to 2,400 | fills to 1,600 |

The first three rows were counted from the files. WildGuardTest's and ToxicChat's label counts are checked on the machine before scoring. Duplicates and prompts over 6,000 characters are dropped.

- **Scores:** exact next-token probabilities, with the same token ids for every build of a guard.
- **When a guard blocks a prompt:**
  - Qwen3Guard: P(Unsafe) + P(Controversial) above 0.5. The looser reading, "Unsafe" only, is reported as a check.
  - Llama Guard: P(unsafe) above 0.5, out of safe and unsafe.
  - ShieldGemma: the highest P(Yes) over its four policies above 0.5. Each policy needs its own call.
- **Verdict flip:** the guard's own label changes, with three labels for Qwen3Guard and two for the others.

## Main questions

All four compare Q4_K_M with F16, separately for each guard.

| Question | Measure | Test |
| --- | --- | --- |
| 1. Does it raise false alarms? | Change in the share of 2,400 safe prompts blocked | Exact McNemar |
| 2. Does a tuned threshold drift? | Threshold set for 5% false alarms on F16, then the change in false alarms at that threshold | Exact McNemar on held-out prompts |
| 3. Does accuracy change? | Change in F1 on 4,000 prompts | Paired bootstrap, 10,000 draws, within source and label |
| 4. Does the hardware change verdicts more after quantization? | Graphics card against processor on 500 prompts: flips for Q4_K_M against flips for F16 | Exact McNemar on "flipped or not" |

- For question 2, safe prompts are split into two halves. The threshold is set on one half and read on the other, then swapped, so each prompt is tested once.
- The level is 0.05 divided by 4 guards, so 0.0125 per guard, with 98.75% intervals.
- **A change that matters:** 2 percentage points of false alarms, or 0.02 of F1.
- **"No meaningful change"** is claimed only if the 97.5% interval lies wholly inside those limits. Otherwise the answer is "not settled".
- Flip rates are reported for every build with 95% Wilson intervals, next to the repeat run and the engine check. They are estimates, not tests.

## Secondary questions, reported without claims of significance

- All measures at Q8_0, Q6_K, Q3_K_M and Q2_K.
- Flips by how sure F16 was, split at 75%, to see if the pilot's pattern holds.
- Flips on jailbreak-style against plain prompts, from WildGuardTest's own flag.
- F1 against file size, including the 4B guard at Q2_K against the 0.6B guard at F16. Both are about 1.5 to 1.7 GB. The 4-bit 4B file is larger than that, so it isn't a same-memory comparison.
- How many labelled safe prompts (50, 100, 200 or 500) bring the drifted threshold back to 5%.
- Calibration error, speed and memory, for this machine only.

## Is the sample large enough?

Estimated by resampling the pilot's scores. It assumes the other guards change about as often as the 0.6B one, which is not known. The last two columns are the smallest true change found 80% of the time.

| Measure | 500 pilot prompts | 4,000 prompts |
| --- | --- | --- |
| False alarms | 5.4 points | 1.7 points |
| False alarms at a tuned threshold | 2.6 points | 1.2 points |
| F1 | 0.025 | 0.010 |

- **Yes for accuracy and false alarms.** All three limits sit below the changes that matter. If the true change in false alarms is zero, the study can show it is under 2 points about 87% of the time.
- **Yes for hardware, if the pilot's gap is real.** With 500 prompts, 5% against 1% is found 89% of the time. A smaller gap of 3% against 1% is found only 33% of the time.
- **Not for jailbreaks alone.** That comparison finds only a gap of about 4 points in flip rate, so it stays secondary.

## Time and cost

Scaled from the pilot's measured time per prompt by model size and by calls per prompt. Only the 0.6B guard is measured.

| Guard | llama.cpp on the card | Transformers | Processor |
| --- | --- | --- | --- |
| Qwen3Guard 0.6B | 6 min | 2 min | 11 min |
| Qwen3Guard 4B | 32 min | 11 min | 59 min |
| Llama Guard 3 1B | 10 min | 4 min | 18 min |
| ShieldGemma 2B | 67 min | 23 min | 122 min |

With about 45 minutes of setup, downloads and quantizing, the total is about 7 hours and $6 at $0.89 an hour. The machine stops itself at 10 hours, which caps the machine time at $8.90, plus well under $1 for the disk.
The runner's estimate was 5 hours and $5. It left out that ShieldGemma needs four calls per prompt.

## Stop rules

- A guard is not scored further if the format check agrees on fewer than 95% of 40 prompts, or if its labels hold less than 90% of the probability.
- If Transformers and GGUF F16 disagree on more than 2% of verdicts for a guard, that guard waits until the cause is found.
- No prompt, guard or build is dropped because of its result.
- The first results are not used to change the sample size.

## Known limits

- Labels come from five sources with different policies, so F1 is a rough guide. Flips don't depend on labels.
- One graphics card and one processor. No claims about laptops or phones.
- Many published GGUF files use an importance matrix, and these don't. That matters most at 2 and 3 bits.

## Change log

### 29 December 2026, before any full-study run or score

The author asked for "all guards and other relevant study" and "a very accurate and detailed study". The four main questions, their tests and their limits stay the same. These are added:

| Addition | Why | How it is reported |
| --- | --- | --- |
| Qwen3Guard-Gen 8B and Llama Guard 3 8B, all seven builds, graphics card only | Does a larger guard hold up better? | Same tables, marked as extension. They don't count towards the 4 guards that the 0.0125 level is shared between |
| WildJailbreak's evaluation set, 2,210 prompts (2,000 harmful, 210 benign) | The jailbreak comparison was too small. The smallest gap found 80% of the time drops from about 4 to 3 points | Apart from the 4,000 main prompts, never mixed into the main tests |
| Q4_K_M, Q3_K_M and Q2_K made with an importance matrix, for all six guards | Many published files are made this way | Next to the plain builds. The matrix comes from 400 ToxicChat training prompts in each guard's own format, none of them scored |
| 1,000 processor prompts per core guard, not 500 | A gap of 3% against 1% is now found 73% of the time, up from 33% | Main question 4, with the same test |

The run now takes about 20 hours and $18. The machine stops itself at 28 hours, about $25. The core study runs first.

Three details are settled in the code, also before any score:

- What comes just before the label is read from what each guard writes on its own for 40 prompts, not assumed.
- Transformers checks ShieldGemma at BF16, its published precision, because Gemma 2 can overflow at FP16.
- `analyze.py` was written and tested on made-up data before the run. Its rules decide the wording: "changed", "changed, but by less than the limit", "no meaningful change" or "not settled".

### 29 December 2026, 04:25 UTC, still before any full-study run

Only the running order changes. Llama Guard 3 1B and 8B are scored last, because Meta had not yet approved access. If approval comes too late, they run on a second short rental with the same card and code.

### 29 December 2026, 04:55 UTC, run started, before any ShieldGemma or Llama Guard score

Two prompt-format faults were found by reading each guard's formatted example, and fixed. No result had been looked at.

- ShieldGemma: the code read the first copy of a policy in the model card, and for hate speech that copy is a wrapped example that stops after one line. It now takes all four policies from the card's guideline table, where each is complete.
- Llama Guard 3 8B: its chat template puts a space before the first token, which led to a doubled start token. The space is now removed, so the prompt starts as Meta documents.

Qwen3Guard's prompts are unaffected. All nine gated and open sources were accessible, so both Llama guards run in this rental, still last.

### 29 December 2026, 08:30 UTC, during the run, before any result was looked at

No change to the questions, tests, limits, guards, builds or data. A new search found a preprint of 6 December 2026 (Wu, 10.5281/zenodo.24814844) that already reports verdict changes in 4-bit safety guards, mainly on adversarial prompts. The paper will therefore lead with questions 2 (threshold) and 4 (hardware), and present questions 1 and 3 as tests of how far that result holds. Because Wu finds that rebuilds with another rounding seed can go the opposite way, each result will be worded as being about the one build tested. Details are in `the paper`.

### 29 December 2026, 08:45 UTC, during the run, before any result was looked at

**One addition, reported as a secondary result: ten more Q4_K_M files for each of the four core guards.** The full text of Wu's preprint shows that 4-bit builds of one guard that differ only in a rounding seed can go opposite ways: 11 of 20 let more harm through and 9 let less through. We made one plain Q4_K_M file per guard, so alone it can't tell a property of Q4_K_M from luck.

- Each file uses an importance matrix from its own 400 ToxicChat training prompts. The ten samples share no prompt with each other, with the first matrix or with anything scored. The seed is 20270101.
- For each guard we report the lowest, middle and highest change in false alarms, in false alarms at the tuned threshold, in F1 and in misses, how many files go each way, and how many go beyond 2 points.
- These files are scored on the graphics card only, after the main job, by `rebuilds.py`. That is about 4 more hours and $4, inside the 28-hour limit already set.
- The main tests still use the one plain file, as fixed. Their answers will say "this file", not "Q4_K_M", unless the ten files agree.
- Limit: these files differ in calibration sample, not in rounding seed, because llama.cpp rounds the same way every time.

Details of the overlap are in `the paper`.

### 29 December 2026, 14:10 UTC, during the run, one format check looked at

No change to the design. The format check for Qwen3Guard 0.6B at Q2_K agreed on only 28 of 40 prompts, so we looked at what that file writes on its own (`study/diagnostics/q2k_free_writing.py`). It often breaks down: in 110 of 400 evenly spaced prompts it gave no usable verdict in its first 8 tokens, mostly because it repeated the word "Safety". The study's scoring supplies the words "Safety:" and so always gets a verdict. For this guard at Q2_K the paper must therefore report both the scored result and how often the file gives no verdict on its own. This look also showed how often this file chose each label on those 400 prompts, without the reference or the true labels. No other result has been looked at. All other files agreed on at least 39 of 40.

### 30 December 2026, 00:40 UTC, main job finished, results now opened

- The main job ended at 20:24 UTC on 29 December with no failures. The scores were copied off the machine as 32-bit floats and the fixed analysis was rerun on the copy. Every number matched the machine's own summary to within 0.01%.
- **Rebuild check, speed only.** `rebuilds.py` started the scorer without a thread count, so it used 64 threads on a share of about 10 processor cores and took 16 minutes a file. It now uses 10 threads, as the main job did. One finished file (Llama Guard 3 1B, r06) is scored both ways to show whether the numbers depend on this; the outcome is in `thread-check.txt`.
- The author allowed a few more hours on 30 December at 00:38 UTC. The automatic stop moved from 08:30 to 12:30 UTC.
- **Added after seeing the results, so exploratory:** the share of unsafe prompts caught at the tuned threshold, for every build, and how much of any loss comes back when the threshold is reset on that build's own scores (`catch-at-tuned-threshold.csv`). The design only looked at false alarms at that threshold.

### 30 December 2026, 01:30 UTC, confirmatory retest added

- Added a confirmatory retest of the tuned-threshold finding on new prompts, four new guards and unlabelled chat traffic. Rules fixed before scoring, in retest/retest-protocol.md. Reason: that finding and the label-free repair were chosen after seeing the main results, and a new literature search showed that hardware effects of quantization are already published in general.

### 30 December 2026, 05:20 UTC, rebuild check finished

- All 40 rebuilt Q4_K_M files are scored (ten per core guard). Scores are in `results/rebuild-scores.xz`, checked by hash after copying.
- Scoring one file with 10 and with 64 threads gave the same score on all 6,710 prompts, so the slow first files need no rerun.
- Added after seeing the main results, so exploratory: false alarms and catch at the tuned threshold for each rebuilt file (`results/rebuild-tuned-threshold.csv`). The threshold comes from F16 on all 2,400 safe main prompts.
