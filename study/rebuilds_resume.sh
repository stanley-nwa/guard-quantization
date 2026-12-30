#!/usr/bin/env bash
# rebuilds.py started score.py without a thread count, so it used the host's core count on a 10-core share and crawled.
# This lets r06 of llama1b finish the slow way, rescores that same file with the right thread count to show that the
# numbers do not change, then carries on with the rest. Finished files are skipped.
cd "$(dirname "$0")"
. .venv/bin/activate
source ./threads.sh
G=llama1b; M=models/$G; OLD=results/$G/rebuilds/r06.csv
[ -f $M/Q4_K_M_t10.gguf ] || [ -f $OLD ] || ln $M/Q4_K_M_r06.gguf $M/Q4_K_M_t10.gguf || cp $M/Q4_K_M_r06.gguf $M/Q4_K_M_t10.gguf
while [ ! -f ${OLD%.csv}.meta.json ]; do sleep 2; done
sleep 2
# (stopped the earlier copy of this job here)
mkdir -p thread-check
python score.py --guard $G --build Q4_K_M_t10 --device cuda --threads "$THREADS" --out thread-check/r06_t10.csv > thread-check.log 2>&1
python - <<'P' > thread-check.txt 2>&1
import pandas as pd
a, b = (pd.read_csv(f, keep_default_na=False) for f in ("results/llama1b/rebuilds/r06.csv", "thread-check/r06_t10.csv"))
c = [x for x in a if x != "ms"]
n = [x for x in c if x.startswith("p_") or x == "label_mass"]
print("rows", len(a), len(b), "labels differ", int((a.label != b.label).sum()), "largest score difference", float((a[n] - b[n]).abs().max().max()), "ms", a.ms.mean(), b.ms.mean())
P
rm -f $M/Q4_K_M_t10.gguf
rm -f rebuilds.done
python rebuilds.py "--score-args=--threads $THREADS" > rebuilds2.log 2>&1
echo "exit $?" > rebuilds.done
tar czf results.partial.tgz results data/prompts.meta.json && mv results.partial.tgz results-full.tgz
