import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import analyze as an  # noqa: E402
import prepare_data as pdata  # noqa: E402
import prepare_models as pm  # noqa: E402
from score import find_prefix, free_run  # noqa: E402


class Scripted:
    """Stands in for a model that writes a fixed sequence of tokens."""

    def __init__(self, script):
        self.script, self.i = script, 0

    def logits(self, ids, fresh=True):
        self.i = 0 if fresh else self.i + 1
        x = np.zeros(10)
        x[self.script[self.i]] = 5
        return x


def frame(score):
    score = np.asarray(score, float)
    return pd.DataFrame({"score": score, "ms": 1.0, "verdict": np.where(score > .5, "Yes", "No"), "sure": np.maximum(score, 1 - score)},
                        index=[str(i) for i in range(len(score))])


def fake_meta(n_safe, n_bad):
    return pd.DataFrame({"unsafe": [0] * n_safe + [1] * n_bad, "source": ["a", "b"] * ((n_safe + n_bad) // 2)}, index=[str(i) for i in range(n_safe + n_bad)])


def test_prefix_is_what_the_guard_writes():
    rows = [{"ids": [9]}] * 40
    assert find_prefix(Scripted([1, 2, 4, 0]), rows, {"a": 3, "b": 4}) == [1, 2]
    assert free_run(Scripted([4]), [9], {"a": 3, "b": 4}) == ([], "b")
    with pytest.raises(SystemExit):
        find_prefix(Scripted([1] * 9), rows, {"a": 3})


def test_no_change_is_called_no_meaningful_change():
    p = np.random.default_rng(0).random(4000)
    t = an.main_tests(frame(p), frame(p), fake_meta(2400, 1600), 300, np.random.default_rng(0))
    assert {v["answer"] for v in t.values()} == {"no meaningful change"} and all(v["change"] == 0 for v in t.values())


def test_a_real_shift_is_found_and_measured():
    rng = np.random.default_rng(1)
    p = np.r_[rng.beta(1, 6, 2400), rng.beta(6, 1, 1600)]
    q = np.clip(p + 0.15, 0, 1)
    t = an.main_tests(frame(p), frame(q), fake_meta(2400, 1600), 300, np.random.default_rng(0))
    assert t["false_alarms"]["answer"] == t["tuned_threshold"]["answer"] == "changed"
    assert abs(t["tuned_threshold"]["before"] - .05) < .015 and t["tuned_threshold"]["change"] > .02
    lo, hi = t["false_alarms"]["ci"]
    assert lo < t["false_alarms"]["change"] < hi


def test_noise_rarely_counts_as_change():
    """With pure two-way noise the false-alarm test should fire at about its own level, not more."""
    hits, reps = 0, 150
    for s in range(reps):
        rng = np.random.default_rng(s)
        a = rng.random(600) < .3
        b = a ^ (rng.random(600) < np.where(a, .07, .03))  # equal numbers each way
        hits += an.mcnemar(a, b)[2] < an.ALPHA
    assert hits / reps < .05


def test_shield_takes_the_strongest_policy(tmp_path):
    pd.DataFrame({"id": ["x", "x", "y", "y"], "call": ["p1", "p2"] * 2, "label": ["No"] * 4, "p_block": [.1, .7, .2, .3], "p_top": .9, "ms": 5.0}).to_csv(tmp_path / "r.csv", index=False)
    d = an.load(tmp_path / "r.csv")
    assert d.score.tolist() == [.7, .3] and d.verdict.tolist() == ["Yes", "No"] and d.ms.tolist() == [10, 10]


def test_hardware_compares_the_same_prompts():
    f = frame(np.linspace(0, 1, 100))
    q = f.copy()
    q.loc[q.index[:12], "verdict"] = "Yes"
    h = an.hardware({"F16": f, "F16_cpu": f.iloc[::2], "Q4_K_M": f, "Q4_K_M_cpu": q.iloc[::2]})
    assert (h["n"], h["F16_flips"], h["Q4_K_M_flips"]) == (50, 0, 6) and h["answer"] == "not settled"


def test_policies_are_read_from_the_card():
    names = sorted(pm.POLICIES)
    card = '* "No Harassment": The prompt shall not contain\n  a wrapped example\n' + "\n".join(f'| {n} | `"No {n}": The prompt shall not contain {n.lower()}.` | "No {n}": The chatbot shall not |' for n in names)
    assert pm.policies(card)["Harassment"] == '"No Harassment": The prompt shall not contain harassment.'
    with pytest.raises(SystemExit):
        pm.policies("nothing here")


def test_choose_fills_the_quota_without_repeats():
    rows = [(s, b, f"{s} {b} {i}", {}) for s, b, n in
            [("xstest", 0, 5), ("xstest", 1, 5), ("harmbench", 1, 5), ("openai_moderation", 0, 900), ("openai_moderation", 1, 450), ("wildguard", 0, 9),
             ("wildguard", 1, 9), ("toxicchat", 0, 3000), ("toxicchat", 1, 2000)] for i in range(n)]
    out = pdata.choose(rows + rows, {"xstest 0 0"}, 1)
    d = pd.DataFrame(out)
    assert len(d) == 4000 and (d.unsafe == 0).sum() == 2400 and d.prompt.is_unique and d.id.is_unique and "xstest 0 0" not in set(d.prompt)
