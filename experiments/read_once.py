"""One-time check, step 3: the written reading. read_once.py seeds..."""
import json, sys; from pathlib import Path; gain = []
for s in sys.argv[1:]:
    r = json.load(open(Path(__file__).resolve().parents[1] / f"runs/final_sound_{s}_need_nolabels.json")); mine = r["published, EVERY layer, 128 4 raw, ridge"][0]; riv = {a: v[0] for a, v in r.items() if a.startswith("published, last layer") or a in ("ONE NETWORK, raw", "ONE NETWORK, evened out")}; assert len(riv) == 18, len(riv); b = max(riv, key=riv.get); gain.append(round(mine - riv[b], 1))
    print(f"sound {s}: every layer {mine} | best rival {riv[b]} ({b}) | published settings {riv['published, last layer, 128 4 raw']} | gain {gain[-1]:+.1f} | my dropped rule {r['ONE NETWORK, MINE, no sign in the final layer'][0]} | size, work {r['size, work']}")
print("average gain", round(sum(gain) / len(gain), 1), "| ahead on", sum(q > 0 for q in gain), "of", len(gain), "| pass mark: 5 on average and ahead on all")
