"""Rebuilds the numbers of the paper from the saved answers in results/. Needs only numpy, takes a few seconds, opens no pictures.

    python make_tables.py                          from the answers saved in the study (results/)
    python make_tables.py runs/final_answers.pt    from your own rerun of experiments/vitfinal.py (needs PyTorch), Tables 1, 2 and 6 only

results/picture_answers.npz holds, for each of the six fresh sets and each row, the category picked for each of the 10,000
CIFAR-100 test pictures ("picks"), and the category picked when the right network is given ("told").
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ROWS = [("All networks at full size, own scores", "all", "own scores as they are"), ("All networks at full size, scores averaged", "all", "average score, as published"),
        ("Joined, plain", "JOINED in one network, main row", ""), ("Joined + grouping", "JOINED in one network, with the published grouping step", ""),
        ("Joined + grouping + extra looks*", "JOINED in one network, grouping, extra looks on close calls (average work)", ""),
        ("Joined + grouping, six looks (over budget)", "   over budget: the same with six looks for every picture", "")]
RIVALS = [("Strongest KD", "KD, strongest I could train (taught with 5,000 unrelated pictures)"), ("KD from the pile", "KD, strong, taught with the pile (strongwarm)"),
          ("KD, the KF authors' settings", "KD, the authors' settings"), ("KF-Gradient, their target", "KF-Gradient without labels, their target"),
          ("KF-Gradient, better target", "KF-Gradient without labels, better target")]


def load(path=None):
    """For 4 and 6 networks: truth, picks and told as sets x rows x pictures, and the size and work of the joined files."""
    if path is None:
        data, info = np.load(RESULTS / "picture_answers.npz"), json.loads((RESULTS / "picture_rows.json").read_text())
        return {k: dict(info[str(k)], truth=data[f"truth_{k}"], picks=data[f"picks_{k}"], told=data[f"told_{k}"], used=data[f"looks_used_{k}"]) for k in (4, 6)}
    import torch
    saved, out = torch.load(path, map_location="cpu"), {}
    for k in sorted({int(a.split(":")[1]) for a in saved}):
        sets = sorted(int(a.split(":")[0]) for a in saved if a.endswith(f":{k}"))
        group = torch.cat([torch.full((len(o),), i) for i, o in enumerate(np.array_split(np.arange(100), k))])
        r = [saved[f"{s}:{k}"] for s in sets]
        told = [[v.masked_fill(group[None] != group[q["y"]][:, None], -float("inf")).argmax(1).numpy() for v in q["scores"].values()] for q in r]
        out[k] = dict(rows=list(r[0]["scores"]), sets=sets, truth=np.stack([q["y"].numpy() for q in r]), told=np.array(told),
                      picks=np.array([[v.argmax(1).numpy() for v in q["scores"].values()] for q in r]), used=np.stack([q["looks"]["used"].numpy() for q in r]),
                      size=[q["size"] for q in r], work=[q["work"] for q in r], **{f"looks_{n}": [q["looks"][n] for q in r] for n in ("size", "average", "one")})
    return out


def pictures(D):
    def row(k, name):
        names = D[k]["rows"]
        if name.startswith("all"):
            name = next(n for n in names if n.startswith("all") and n.endswith(name[4:]))
        return names.index(name)

    def right(k, name, told=False):
        d = D[k]
        return d["told" if told else "picks"][:, row(k, name)] == d["truth"]

    # single precision, as in the study: it decides which way an exact half such as 52.75 is rounded
    score = lambda k, name, **a: right(k, name, **a).mean(1).astype(np.float32).astype(float) * 100
    table = [(n, "all " + extra if a == "all" else a) for n, a, extra in ROWS]
    for n, a in RIVALS:
        table += [(n + ", plain", a), (n + " + grouping", a + " + grouping"), (n + " + grouping, six looks (over budget)", f"   over budget: {a} + grouping, six looks for every picture")]
    print("PICTURES. Percent right on the 10,000 CIFAR-100 test pictures, nobody says which network should answer (Table 1 and the full table)")
    print(f"{'':62s}" + "".join(f"{k} networks: " + "  ".join(f"set {s}" for s in D[k]["sets"]) + "  average   " for k in D))
    for n, a in table:
        print(f"{n:62s}" + "".join(" " * 12 + "  ".join(f"{v:6.1f}" for v in score(k, a)) + f"  {score(k, a).mean():7.1f}   " for k in D))

    def lead(k, a, b):                                   # a picture's answers in the three sets are averaged first, because all sets are scored on the same pictures
        d = right(k, a).astype(float) - right(k, b).astype(float)
        m = d.mean(0)
        return d.mean(1) * 100, m.mean() * 100, m.std(ddof=1) / len(m) ** .5 * 100

    PLAIN, GROUP, LOOKS = (a for _, a, _ in ROWS[2:5])
    KD, KF = RIVALS[0][1], RIVALS[4][1]
    print("\nTHE CLAIMS (Table 2). Difference in points, average of the sets +- one standard error from the pictures")
    for k in D:
        full = LOOKS if k == 4 else GROUP
        for n, a, b, mark in (("plain join against KF-Gradient, plain", PLAIN, KF, 5), ("plain join against the strongest KD, plain", PLAIN, KD, -2), ("full recipe against the strongest KD + grouping", full, KD + " + grouping", -2)):
            each, mean, error = lead(k, a, b)
            passed = mean >= mark and (mark < 0 or each.min() > 0)
            print(f"  {k} networks, {n:48s} {mean:+6.2f} +- {error:.2f}   sets {', '.join(f'{v:+.1f}' for v in each)}   {'pass' if passed else 'MISS'}")

    print("\nWHO SHOULD ANSWER (Table 6)")
    for k in D:
        start = np.cumsum([0] + [len(o) for o in np.array_split(np.arange(100), k)])
        network = lambda c: np.searchsorted(start, c, side="right")
        for n, a in (("full recipe", LOOKS if k == 4 else GROUP), ("strongest KD + grouping", KD + " + grouping")):
            picked = (network(D[k]["picks"][:, row(k, a)]) == network(D[k]["truth"])).mean() * 100
            print(f"  {k} networks, {n:26s} right network {picked:.0f}%, right if told the network {score(k, a, told=True).mean():.0f}%, right {score(k, a).mean():.0f}%")

    print("\nSIZE AND WORK, as shares of one normal network")
    show = lambda v: ", ".join(f"{x:.3f}" for x in v)
    for k, d in D.items():
        most = [int(u.max()) * o for u, o in zip(d["used"], d["looks_one"])]
        print(f"  {k} networks: one look, numbers {show(d['size'])}, work {show(d['work'])} | extra looks, numbers {show(d['looks_size'])}, average work {show(d['looks_average'])}, most for one picture {show(most)}")


def sound():
    sets = (21, 22, 23)
    J, F, K = ([json.loads((RESULTS / f"sound_{n}_{s}.json").read_text()) for s in sets] for n in ("joined", "kf", "kd"))
    rows = [("Joined, every layer read", [d["published, EVERY layer, 128 4 raw, ridge"][0] for d in J]),
            ("Joined, best last-layer reading", [max(v[0] for n, v in d.items() if n.startswith("published, last layer")) for d in J]),
            ("Joined, own scores only", [d["ONE NETWORK, raw"][0] for d in J]),
            ("Strong KD, best version", [d["rows"][d["best"]]["score"][0] for d in K]),
            ("KF, every layer read", [max(m["every_layer_only_to_see"][0] for m in d.values()) for d in F]),
            ("KF, best last-layer reading", [max(r[0] for m in d.values() for r in m["rows"].values()) for d in F])]
    print("\nSOUND (Table 5). Percent right on 5,000 recordings per set, 30 words, ten networks")
    print(f"{'':36s}" + "  ".join(f"set {s}" for s in sets) + "  average")
    for n, v in rows:
        print(f"{n:36s}" + "  ".join(f"{x:6.1f}" for x in v) + f"  {sum(v) / 3:7.1f}")
    lead = [d["rows"][d["best"]] for d in K]
    print("  joined minus KD: " + ", ".join(f"{r['lead']:+.1f} +- {r['se']:.1f}" for r in lead) + f", average {sum(r['lead'] for r in lead) / 3:+.1f}")
    print("  size and work of the joined file: " + ", ".join(f"{a:.3f} and {b:.3f}" for a, b in (d["size, work"] for d in J)))


def fs_merge():
    def read(name, *keys):
        text = (RESULTS / "logs" / name).read_text(encoding="utf8")
        return [float(re.search(re.escape(key) + r" +nobody says +([0-9.]+)", text)[1]) for key in keys]
    kd, kf, name = RIVALS[0][1], RIVALS[4][1], "practice_answers_1_4.log"
    print("\nFS-MERGE, practice set 1 (Table 4), read from the logs. Plain, with grouping")
    for n, v in (("Joined", read(name, ROWS[2][1], ROWS[3][1])), ("Strongest KD", read(name, kd, kd + " + grouping")), ("FS-Merge", read("fsmerge_A.log", "| plain", "| grouping")),
                 ("FS-Merge, unrelated pictures", read("fsmerge_B.log", "| plain", "| grouping")), ("FS-Merge, told the network", read("fsmerge_C.log", "| plain", "| grouping")),
                 ("KF-Gradient, better version", read(name, kf, kf + " + grouping"))):
        print(f"  {n:32s}" + "  ".join(f"{x:5.1f}" for x in v))


if __name__ == "__main__":
    pictures(load(sys.argv[1] if len(sys.argv) > 1 else None))
    if len(sys.argv) == 1:
        sound()
        fs_merge()
