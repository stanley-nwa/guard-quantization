"""Can this machine's token open every model and dataset? Prints no secrets.

Without arguments: everything except the Llama guards must be open, and those are only reported.
With a guard's name: exit 0 only if that guard is open.
"""
import sys

from common import GUARDS

DATA = ["allenai/wildguardmix", "allenai/wildjailbreak", "lmsys/toxic-chat"]


def can_open(repo, kind):
    from huggingface_hub import HfApi, auth_check
    try:
        auth_check(repo, repo_type=kind)
        HfApi().repo_info(repo, repo_type=kind)
        print("ok     ", repo, flush=True)
        return True
    except Exception as e:  # any failure means a later step would stop, at a cost
        print("BLOCKED", repo, type(e).__name__, flush=True)
        return False


def main():
    if len(sys.argv) > 1:
        sys.exit(0 if can_open(GUARDS[sys.argv[1]]["repo"], "model") else 1)
    bad = [r for r, kind in [(g["repo"], "model") for g in GUARDS.values()] + [(d, "dataset") for d in DATA] if not can_open(r, kind)]
    if [r for r in bad if not r.startswith("meta-llama/")]:
        sys.exit("STOP: no access to " + ", ".join(bad))


if __name__ == "__main__":
    main()
