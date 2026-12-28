"""Speaker codes and words of every usable clip of an archive, names only, in the order soundprep.py reads them. Run with python -I. soundcodes.py archive out.pt"""
import sys, tarfile, time, torch; t0 = time.time(); rows = []
with tarfile.open(sys.argv[1], "r|gz") as t:
    for f in t:
        p = f.name.replace("\\", "/").lstrip("./").split("/")
        if f.isfile() and p[-1].endswith(".wav") and "_nohash_" in p[-1] and not p[-2].startswith("_"): rows.append((p[-2], p[-1].split("_")[0]))
torch.save(dict(word=[a for a, _ in rows], code=[b for _, b in rows]), sys.argv[2]); print(len(rows), "clips,", len({a for a, _ in rows}), "words,", len({b for _, b in rows}), "voices", f"{time.time() - t0:.0f}s")
