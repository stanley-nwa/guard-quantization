#!/usr/bin/env bash
# Waits for the main job to end, then runs the rebuild check. Both use the whole card, so they never overlap.
cd "$(dirname "$0")"
. .venv/bin/activate
while [ ! -f job.done ]; do sleep 60; done
rm -f rebuilds.done
python rebuilds.py > rebuilds.log 2>&1
echo "exit $?" > rebuilds.done
tar czf results.partial.tgz results data/prompts.meta.json && mv results.partial.tgz results-full.tgz
