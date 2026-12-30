"""Pack finished score files into a small archive (32-bit floats), and unpack them again as the same CSV files."""
import csv, io, json, lzma, sys, tarfile
from pathlib import Path
import numpy as np

KEYS = ("id", "call", "label")

def pack(res, out, guards):
    with tarfile.open(out, "w:xz", preset=6) as t:
        def add(name, data):
            i = tarfile.TarInfo(name); i.size = len(data); t.addfile(i, io.BytesIO(data))
        for g in guards:
            seen = []
            for p in sorted((res / g).rglob("*")):
                n = str(p.relative_to(res))
                if p.suffix in (".json", ".txt"):
                    add(n, p.read_bytes())
                if p.suffix != ".csv":
                    continue
                rows = list(csv.DictReader(open(p)))
                cols = list(rows[0]); nums = [c for c in cols if c not in KEYS]
                if not all(c in cols for c in KEYS):
                    add(n, p.read_bytes()); continue
                ids = [[r["id"], r["call"]] for r in rows]
                if ids not in seen:
                    seen.append(ids); add(f"{g}/ids{len(seen)-1}.json", json.dumps(ids).encode())
                labs = sorted({r["label"] for r in rows})
                add(n + ".head", json.dumps({"cols": cols, "ids": seen.index(ids), "labels": labs, "n": len(rows)}).encode())
                a = np.array([[float(r[c]) for r in rows] for c in nums], dtype="<f4")
                b = np.frombuffer(a.tobytes(), np.uint8).reshape(a.shape + (4,)).transpose(0, 2, 1)
                add(n + ".bin", bytes(labs.index(r["label"]) for r in rows) + b.tobytes())
        for f in ("environment.txt", "progress.txt"):
            if (res / f).exists(): add(f, (res / f).read_bytes())

def unpack(src, res):
    raw = {}
    with tarfile.open(src, "r:xz") as t:
        for m in t:
            assert not m.name.startswith("/") and ".." not in m.name
            raw[m.name] = t.extractfile(m).read()
    for n, d in raw.items():
        if n.endswith(".bin") or n.endswith(".head") or "/ids" in n: continue
        (res / n).parent.mkdir(parents=True, exist_ok=True); (res / n).write_bytes(d)
    for n, d in raw.items():
        if not n.endswith(".head"): continue
        h = json.loads(d); n = n[:-5]; b = raw[n + ".bin"]; k = h["n"]
        ids = json.loads(raw[f"{n.split('/')[0]}/ids{h['ids']}.json"])
        nums = [c for c in h["cols"] if c not in KEYS]
        a = np.frombuffer(b[k:], np.uint8).reshape(len(nums), 4, k).transpose(0, 2, 1).copy().view("<f4")[..., 0]
        (res / n).parent.mkdir(parents=True, exist_ok=True)
        with open(res / n, "w", newline="") as f:
            w = csv.writer(f); w.writerow(h["cols"])
            for i in range(k):
                v = dict(zip(nums, (repr(float(str(x))) for x in a[:, i])))
                v.update(id=ids[i][0], call=ids[i][1], label=h["labels"][b[i]])
                w.writerow([v[c] for c in h["cols"]])

if __name__ == "__main__":
    if sys.argv[1] == "pack": pack(Path(sys.argv[2]), sys.argv[3], sys.argv[4:])
    else: unpack(sys.argv[2], Path(sys.argv[3]))
