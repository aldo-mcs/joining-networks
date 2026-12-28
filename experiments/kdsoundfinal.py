"""Reads the strong KD of the final sound sets by the rule in OPENING-RULES.md (27 Dec 2026, evening). Same help for the joined networks and KD, line by line as in the frozen final.py run of 25 Dec. True labels only score.
kdsoundfinal.py seed join | seed kd      joined first (must give the frozen score again), then KD against it"""
import sys, json; s_, what = sys.argv[1], sys.argv[2]; assert s_ in ("21", "22", "23"); sys.argv = ["final.py", "sound", s_, "none"]; from final import *; d = torch.load(f_, map_location="cpu", mmap=True); spec = spec_vgg(); y = d["YH"].long(); g = torch.arange(30) // 3; p_ = ROOT / f"runs/kdsoundfinal_{s_}_{what}.pt"
def signals(ns): return [v.float().cpu() for x in ("xP", "xH") for v in layers(ns, spec, d[x].to(DEV), True)]
def read(EP, EH, zP, zH, nm_):                           # nm_ = number of averages, the spreads come after them
    s = EP.std(0); s = s + 1e-3 * s.mean(); A, B = EP / s, EH / s; Q, H = Pile(A[:, :nm_], B[:, :nm_]).mix(zP.softmax(1), zH.softmax(1), tau=4., dim=128); W, b = lsq(A, Q); V, c = lsq(A[:, :nm_], Q)
    return {"plain": zH, "grouping": H, "final layer, averages": B[:, :nm_].double() @ V + c, "final layer, averages and spread": B.double() @ W + b}
def score(S): q = S.argmax(1); r = (q == y).float(); return r, [float(r.mean()) * 100, float((g[q] == g[y]).float().mean()) * 100, float((S.masked_fill(g[None] != g[y][:, None], -float("inf")).argmax(1) == y).float().mean()) * 100]
out = {}
if what == "join":
    v = torch.load(ROOT / f"runs/final_sound_{s_}_need_nolabels.pt", map_location="cpu"); new = [{q: [w.to(DEV) for w in n[q]] for q in ("W", "b")} for n in v["new"]]; ws = v["ws"]; SP, EP, SH, EH = signals(new); cut = np.cumsum([0] + [w[-1] for w in ws]); ZP = d["zP"].float(); zP, zH = [], []
    for i in range(k): q = slice(cut[i], cut[i + 1]); W, b = lsq(SP[:, q], ZP[:, i * 3:(i + 1) * 3]); zP.append(SP[:, q].double() @ W + b); zH.append(SH[:, q].double() @ W + b)
    R = read(EP, EH, torch.cat(zP, 1), torch.cat(zH, 1), sum(sum(w) for w in ws)); fr = json.load(open(ROOT / f"runs/final_sound_{s_}_need_nolabels.json"))
    for nm, S in R.items(): out[nm] = score(S); say(s_, "joined", nm, [round(a, 2) for a in out[nm][1]])
    for a, b in (("plain", "ONE NETWORK, raw"), ("grouping", "published, EVERY layer, 128 4 raw"), ("final layer, averages and spread", "published, EVERY layer, 128 4 raw, ridge")): print("  again", round(out[a][1][0], 2), "frozen", fr[b][0]); assert abs(out[a][1][0] - fr[b][0]) <= .1 + 1e-6, "not the frozen score"
else:
    J = torch.load(ROOT / f"runs/kdsoundfinal_{s_}_join.pt")["final layer, averages and spread"][0]; res = {}
    for how in ("warm", "random"):
        v = torch.load(ROOT / f"runs/soundkd_every_{how}_{s_}.pt", map_location="cpu"); n = {q: [w.to(DEV) for w in v["net"][q]] for q in ("W", "b")}; SP, EP, SH, EH = signals([n]); assert float((EH[:, :v["EH"].shape[1]] - v["EH"]).abs().max()) < .05
        for nm, S in read(EP, EH, v["ZP"].double(), v["ZH"].double(), v["EP"].shape[1]).items(): out[how + ", " + nm] = score(S)
    b = max(out, key=lambda a: out[a][1][0])
    for a, (r, sc) in out.items(): e = J - r; res[a] = dict(score=sc, lead=float(e.mean()) * 100, se=float(e.std()) / len(e) ** .5 * 100); say(s_, "KD", a, [round(q, 2) for q in sc], f"| joined ahead by {res[a]['lead']:+.2f} +-{res[a]['se']:.2f}" + ("  <- KD at its best" if a == b else ""))
    json.dump(dict(joined=float(J.mean()) * 100, best=b, rows=res), open(ROOT / f"runs/kdsoundfinal_{s_}.json", "w"), indent=1)
torch.save(out, p_); say("saved")
