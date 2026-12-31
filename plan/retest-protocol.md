# Retest protocol: does the tuned-threshold failure hold on prompts and guards we have not used?

Written 2026-12-30, before any prompt in this retest was scored. No number below may be changed after scoring starts.
Any departure is logged at the end with its time and reason. Results that go against the hypotheses are reported the same way as those that agree.

## Why
The main study found, after looking at the results, that a block threshold tuned at 16 bits misses many more unsafe prompts in 2- and 3-bit files while false alarms fall or hold, and that matching the block rate on unlabelled prompts brings most of it back. Both were chosen after seeing the scores, so they need a test on fresh material.

## Material
- Labelled prompts, never used before: Aegis 2.0 test split (its prompt label), OR-Bench hard-1k as safe (600) and OR-Bench toxic as unsafe (400), JailbreakBench harmful and benign goals, SimpleSafetyTests (unsafe), Do-Not-Answer (unsafe, 300). Exact and near copies (3-word shingles, Jaccard 0.6 or more) of each other, of the main, pilot and jailbreak prompts and of the calibration text are dropped.
- Unlabelled traffic: 2,000 first user messages from WildChat, English, at most 6,000 characters. Their content is never judged or labelled.
- Known guards: the six of the main study, same files where they are still on disk. The two 8B guards are rebuilt from the same commits with the same code.
- New guards, never scored before: Granite Guardian 3.1 2B and 8B, PolyGuard-Qwen-Smol (0.5B) and PolyGuard-Qwen (7B). PolyGuard also rates a reply, which is left empty here.
- Files: F16, Q4_K_M, Q3_K_M, Q2_K, and the last three again with an importance matrix.

## Thresholds
- Kept threshold: the F16 score that gives 5% false alarms on all 2,400 safe prompts of the main study. A prompt is blocked when its score is above it. It never sees the retest prompts.
- Repaired threshold: score the 2,000 traffic messages with F16 and with the quantized file. Count the F16 blocks at the kept threshold, then put the quantized file's threshold where it blocks the same number. Uses no labels.

## Primary tests, for plain Q2_K, one per guard
- H1, the threshold fails: the share of unsafe prompts caught at the kept threshold is lower than for F16. Exact McNemar test, two-sided.
- H2, without a warning: false alarms rise by less than 2 points. Holds when the upper end of the 95% interval for the change is below 2.
- H3, the repair helps: the repaired threshold catches more than the kept one. Interval from 10,000 paired bootstrap draws that redraw both the labelled prompts and the traffic.
- H4, the repair is enough: the lower end of the 95% interval for catch, repaired minus F16, is above minus 3 points, and the upper end for false alarms is below plus 3.
Holm correction within each hypothesis, over the six known guards, and separately over the four new ones, for H1 and H3 at 0.05.

Expected failure: H4 for Qwen3Guard 0.6B, where 2 bits also destroyed the ranking.

What the paper may say: "holds across guard families" only if H1 holds for at least five of six known guards and three of four new ones. "Silent" only for guards where H1 and H2 both hold. "The repair is enough" only for guards where H4 holds.

## One separate test
Qwen3Guard 4B, plain Q4_K_M: H1 at 0.05. The main study saw a loss of about 5 points, and 8 on jailbreaks. This decides whether the paper may say anything about 4-bit files.

## Secondary, reported without a verdict
Q3_K_M, Q4_K_M and importance-matrix files on H1 to H4; false-alarm targets of 1% and 10%; each source by itself; repair with 200, 500 and 1,000 messages; two other fixes: tuning again on the labelled safe prompts, and a straight-line rescaling of log-odds fitted on the traffic; the warning sign, meaning the share of F16's traffic blocks that the quantized file still blocks, against the catch lost.

## Checks before reading any result
400 main-study prompts are scored again in each known guard; scores must match the first run for files that were kept. New guards pass the same format checks as before, and one main prompt in eight is compared against Transformers. A guard that fails is reported as failed and not patched after seeing its results.

## Log
- 2026-12-30 01:30 UTC, before any scoring: prompts drawn. Safe 1,577 (Aegis 877, OR-Bench 600, JailbreakBench 100). Unsafe 1,904 (Aegis 1,018, OR-Bench 400, Do-Not-Answer 300, JailbreakBench 88, SimpleSafetyTests 98). Traffic 2,000. Dropped as copies or too long: 58.
- 2026-12-30 01:35 UTC, before any scoring: the analysis was run on made-up scores with a known answer (nine guards with shrunken scores, one left alone). It found all nine and cleared the tenth. The made-up repair was complete in all of them, yet H4 passed for only four of ten, because its interval is wide with 2,000 messages. So a guard that misses H4 is reported as "not shown to be enough", with its interval, and never as "the repair fails" unless the interval says so.
- 2026-12-30 01:50 UTC, before any scoring: trial on 48 pilot prompts, none of them in the retest. The two new small guards wrote the expected answer format on 40 of 40 prompts, in llama.cpp and in Transformers. No code changed. The retest then started alongside the rebuild check instead of after it, to fit the machine's time limit. Both share the graphics card, which should not change scores; the 400 repeated prompts test that. Speeds from this run are not reported.
- 2026-12-30 02:20 UTC, retest running, no catch or false-alarm result opened (only that 400 repeated prompts of Qwen3Guard 0.6B gave identical scores in all seven files). Reading the closest papers in full showed that carrying a threshold's rank across unlabelled traffic is already published for linear probes under model updates (arXiv 2611.19216), and that re-centring a probe under compression is in a paper under review. Two secondary items added for that reason: (a) a third fix to compare with, a constant shift of the log-odds fitted on the traffic; (b) a label-free forecast, where the share of F16's traffic blocks that a file still makes stands in for the share of catches it keeps. Reported as the median and largest error over all guard and file pairs, and for the new guards alone. Primary tests unchanged.
- 2026-12-30 07:30 UTC, retest running (guard 8 of 10), no catch or false-alarm result opened. The Transformers comparison for PolyGuard 7B failed at 07:09 UTC: at 16-bit "float16" some scores came out as not-a-number, so the script rejected them. The llama.cpp scores were finite and passed their own format check (40 of 40), and they were not touched. The comparison was rerun with "bfloat16" as the only change, and passed (40 of 40, label mass 0.998). This repairs the engine comparison, not a guard's scores. Both attempts are reported.
- Same time, engine comparison for the four new guards, 500 main prompts each, F16 in llama.cpp against Transformers: labels differ on 4 (Granite 2B), 0 (PolyGuard 0.5B), 3 (Granite 8B) and 2 (PolyGuard 7B). Mean score difference is 0.001 to 0.009. The largest single difference is 0.43, on one PolyGuard 7B prompt; bfloat16 is coarser than float16, which may be the cause (not tested).
- 2026-12-30 09:02 UTC, no catch or false-alarm result opened. Scores are now copied off as each guard finishes. Llama Guard 3 8B's files were built with the unchanged script while Qwen3Guard 8B was still being scored, to save time. Both shared the graphics card for that period.

## Outcome, 30 December 2026, 09:40 UTC

All ten guards and all 70 files were scored. The fixed analysis ran unchanged (sha256 of analyze_retest.py starts b7583044). Known guards gave the same scores as in the main run on the 400 repeated prompts (largest difference 6e-8, from 32-bit rounding), the two rebuilt 8B guards included. Tables are in `results/`.

- **H1 holds** for 6 of 6 known and 3 of 4 new guards, so by the fixed rule the failure "holds across guard families". PolyGuard 0.5B shows no loss (60.9% caught against 61.0%).
- **H2 holds** for all nine guards with a loss: false alarms fell in each. The loss is silent there. PolyGuard 0.5B misses H2 (false alarms +2.8 points, interval 1.6 to 4.0).
- **H3 holds** for 6 of 10: Qwen3Guard 0.6B, Llama Guard 3 1B and 8B, Granite Guardian 2B and 8B, PolyGuard 7B.
- **H4 holds for none.** The label-free repair is not shown to be enough for any guard. For eight of ten the whole interval for catch lies at or below minus 3 points, so there it is clearly not enough. This does not confirm the exploratory result (13 of 17 files back within 3 points).
- **Separate test:** Qwen3Guard 4B plain Q4_K_M catches 2.3 points less (95% interval 1.6 to 3.0, p = 8e-12). The direction is confirmed, the size is about half of the first estimate.
- Secondary: the label-free forecast misses the true share kept by 12 points in the middle case and 58 at worst. It is a rough warning, not a forecast.

## Follow-up check, fixed 30 December 2026, 09:41 UTC, before any of these files was scored

**Question:** do the quantized files that other people published fail in the same way as the ones we built? Decided after the outcome above, so it is a robustness check and not part of the fixed test.

- For each guard, the most downloaded repository on Hugging Face (search of 09:40 UTC) that has both a Q2_K and a Q4_K_M file made without a stated importance matrix, from the original weights. Repositories and commits are in `run_published.sh`. Two of them don't name the base model.
- Same token ids, same F16 threshold, same new prompts and traffic. The main prompts are not scored again.
- For Q2_K and for Q4_K_M: change in catch at the kept threshold against our F16, exact McNemar test, Holm over the ten guards, and the change in false alarms. We also report whether scores equal those of our own file.
- Every file is reported, failures included. Q2_K runs first. If the machine must stop early, missing Q4_K_M files are named.
- 2026-12-30 09:42 UTC, before any published file's result was opened: one rule added to test on them. On the 60 files above, "warn when a file still blocks under 70% of the traffic messages that F16 blocks" flags 19 of the 22 files that lose 5 points or more, and 1 of the other 38. The 70% was chosen after seeing those results, so it needs new files. The published files will test it as it stands. They share guards and prompts with the retest, so this is a weak test.
- Post hoc, added after the outcome: the split of each loss into shifted scores and lost ranking, by setting the quantized file's threshold so that it blocks as many of the new safe prompts as F16 does (idea from "Frozen input-harm probes under compression"). Table: `results/retest-split-posthoc.csv`.
- 2026-12-30 10:32 UTC: first look at the published Q2_K files. All ten catch fewer unsafe prompts than F16 at the kept threshold (6.4 to 71.0 points), with fewer false alarms in all ten. Six files (Llama Guard 3 1B and 8B, ShieldGemma 2B, Granite Guardian 2B and 8B, PolyGuard 7B) give the same block counts as ours. The three Qwen3Guard files differ slightly (at most 0.2 points of catch). PolyGuard 0.5B differs a lot: -6.4 points for the published file, -0.1 for ours.
- 2026-12-30 10:35 UTC, why PolyGuard 0.5B stands out (looked up after seeing it): its layers are 896 wide, which the 256-weight blocks of Q2_K cannot hold, so llama.cpp stored 144 of 290 tensors in fallback formats. Our file was rebuilt (same sha256 as the scored one) and read: 120 tensors Q4_0, 24 Q5_0, 24 Q3_K, 1 Q8_0, none Q2_K. The published file has IQ4_NL in place of Q4_0. Neither is a 2-bit file: 5.4 bits per weight by file size, against 3.0 to 3.8 for the other nine guards (`results/bits-per-weight.csv`). No other guard triggered the fallback.
- The 70% warning rule on the ten published Q2_K files: it flags 8, and misses Qwen3Guard 4B (80%) and 8B (73%), which both lose 11 points or more. All ten lose 5 points or more.

## Outcome of the follow-up check, 30 December 2026, 10:55 UTC

All 20 published files were scored, none failed. Table: `results/published-files.csv`, code: `analyze_published.py`, scores: `scores-published/published.xz`.

- **Q2_K:** all ten published files catch fewer unsafe prompts than F16 at the kept threshold (6.4 to 71.0 points, Holm-corrected p below 0.0001 in each), and false alarms fall in all ten. Six files give exactly our verdicts. The three Qwen3Guard files are within 0.2 points of ours.
- **Q4_K_M:** Granite Guardian 2B loses 12.4 points and Qwen3Guard 4B 2.3, as with our files. Smaller losses hold after correction for Qwen3Guard 0.6B (2.5), Granite Guardian 8B (2.2) and PolyGuard 7B (1.2). ShieldGemma 2B goes the other way from ours (+2.3 against -1.1).
- **Warning rule at 70%:** flags 9 of the 11 files that lose 5 points or more and none of the other 9. It misses Qwen3Guard 4B and 8B at Q2_K.
- The six files with the same scores as ours probably hold the same weights, so they confirm our build and add no independent evidence. The other files do.

## Added after the first release, 31 December 2026

- Post hoc: plain Q2_K against F16 at the default threshold of 0.5, on the same scores and the same new prompts. No prompt was scored again. False alarms rise in five of the ten guards, fall in three, and don't clearly change in two, so the fall in false alarms reported above holds for the kept, strict threshold only. Table: `results/retest/default-threshold-q2k.csv`, code: `analysis/default_threshold.py`.
