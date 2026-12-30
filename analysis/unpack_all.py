"""Unpack every score file. Usage: python unpack_all.py OUT_DIR
Writes OUT/main/<guard>/<file>.csv, OUT/retest/<guard>/<file>.csv, OUT/rebuilds/<guard>.csv and OUT/published/<guard>/<file>.csv.
p_block is the guard's probability of blocking the prompt. ShieldGemma has one row per policy; the study uses the highest."""
import json, lzma, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "study"))
import pack  # noqa: E402


def header(path):
    x = lzma.decompress(Path(path).read_bytes())
    n = int.from_bytes(x[:8], "little")
    return x, json.loads(x[8:8 + n]), 8 + n


def floats(x, o, dt, m):
    w = np.dtype(dt).itemsize
    return np.frombuffer(x[o:o + w * m], np.uint8).reshape(w, m).T.copy().view(dt).ravel(), o + w * m


def main(out):
    out = Path(out)
    pack.unpack(HERE / "scores/main.txz", out / "main")
    for f in sorted((HERE / "scores").glob("retest-*.xz")):
        x, h, o = header(f)
        d = out / "retest" / h["guard"]
        d.mkdir(parents=True, exist_ok=True)
        for e in h["files"]:
            m = e["rows"]
            q = pd.DataFrame({"id": e.get("ids", h["ids"]), "call": e.get("call", h["call"])})
            q["p_block"], o = floats(x, o, "<f8", m)
            if "p_controversial" in e["cols"]:
                q["p_controversial"], o = floats(x, o, "<f4", m)
            q["label_mass"], o = floats(x, o, "<f4", m)
            code, o = floats(x, o, "u1", m)
            q["label"] = np.array(e["labels"])[code]
            q.to_csv(d / f"{e['name']}.csv", index=False)
        assert o == len(x), f
        for k, v in h["json"].items():
            (d / k).write_text(json.dumps(v))
    x, h, o = header(HERE / "scores/rebuilds.xz")
    (out / "rebuilds").mkdir(exist_ok=True)
    for g in ["qwen0.6b", "qwen4b", "llama1b", "shield2b"]:     # the order they were packed in
        k, m = len(h[g]["files"]), len(h[g]["ids"])
        b, o = floats(x, o, "<f4", k * m)
        pd.DataFrame(b.reshape(k, m).T.astype(float), index=pd.Index(h[g]["ids"], name="id"), columns=h[g]["files"]).to_csv(out / "rebuilds" / f"{g}.csv")
    assert o == len(x)
    x, h, o = header(HERE / "scores/published.xz")
    for e in h:
        d = out / "published" / e["guard"]
        d.mkdir(parents=True, exist_ok=True)
        for f in e["files"]:
            v, o = floats(x, o, "<f8", len(e["ids"]))
            pd.DataFrame({"id": e["ids"], "p_block": v}).to_csv(d / f"{f}.csv", index=False)
            (d / f"{f}.meta.json").write_text(json.dumps(e["meta"][f]))
    assert o == len(x)


if __name__ == "__main__":
    main(sys.argv[1])
