#!/usr/bin/env bash
# Run everything unattended. Progress goes to job.log, the outcome to job.done.
cd "$(dirname "$0")"
rm -f job.done
( pip install -q "huggingface_hub>=1.0" && python3 preflight.py && ./setup.sh && ./run_full.sh ) > job.log 2>&1
echo "exit $?" > job.done
