"""Stop line 2 of the second text try (rule of 26 Dec), the gate used for sound: with the same 5,000 TRUE labels, a reader on the trained networks must beat untrained networks and raw text by at least 5 points. textgate.py signals seed k | textgate.py read seed k"""
import sys, time; from textvit import *; from core import Pile; job, seed, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); assert seed < 10; t0 = time.time(); X, y, part = texts(seed); own = owned(k); P, S = X[part == 1], X[part == 2]; yp, ys = y[part == 1].cpu(), y[part == 2].cpu(); fs = ROOT / f"runs/textfeat_{seed}_{k}.pt"
if job == "signals":
    out = dict(YP=yp, YH=ys)
    for kind in ("trained", "untrained"):
        r = []
        for w in range(k): p = torch.load(ROOT / f"runs/text2_{seed}_{k}_{w}.pt", map_location=DEV) if kind == "trained" else init(DEV, torch.Generator(DEV).manual_seed(500 + w)); o = own[w].to(DEV); r.append([v for x in (P, S) for v in (lambda a: (a[0][:, o].cpu(), a[1].half().cpu(), a[2].half().cpu()))(run(p, x, True))])
        out[kind] = {n: torch.cat([a[i] for a in r], 1) for i, n in enumerate(("ZP", "LP", "EP", "ZH", "LH", "EH"))}
    torch.save(out, fs); Z = out["trained"]["ZH"]; g = torch.cat([torch.full((len(o),), i) for i, o in enumerate(own)]); inn = Z.masked_fill(g[None] != g[ys][:, None], -math.inf).argmax(1); print(f"text set {seed}, {k} networks at full size, own scores as they are: nobody says {float((Z.argmax(1) == ys).float().mean()) * 100:.1f}, right network {float((g[Z.argmax(1)] == g[ys]).float().mean()) * 100:.1f}, told {float((inn == ys).float().mean()) * 100:.1f} | {time.time() - t0:.0f}s"); sys.exit()
d = torch.load(fs); torch.set_num_threads(5); std = lambda A, B: (lambda s: (A / (s + 1e-3 * s.mean()), B / (s + 1e-3 * s.mean())))(A.std(0))
def soft(A, B):
    A, B = A.float(), B.float(); A, B = A / A.norm(dim=1).mean(), B / A.norm(dim=1).mean(); g = torch.arange(5000) % 5 == 0; res = {}
    def fit(Xt, yt, l2):
        w, o = torch.zeros(Xt.shape[1], C, requires_grad=True), torch.zeros(C, requires_grad=True); opt = torch.optim.LBFGS([w, o], max_iter=40, history_size=6, line_search_fn="strong_wolfe")
        def go(): opt.zero_grad(); L = F.cross_entropy(Xt @ w + o, yt) + l2 * w.pow(2).sum(); L.backward(); return L
        opt.step(go); return w.detach(), o.detach()
    for l2 in (1e-7, 1e-6, 1e-5, 1e-4): w, o = fit(A[~g], yp[~g], l2); res[l2] = float(((A[g] @ w + o).argmax(1) == yp[g]).float().mean())
    l2 = max(res, key=res.get); w, o = fit(A, yp, l2); return float(((B @ w + o).argmax(1) == ys).float().mean()) * 100, l2
best = {}
for kind in ("trained", "untrained"):
    for s in ("last", "every"):
        a, b = std(*(d[kind][n].float() for n in (("LP", "LH") if s == "last" else ("EP", "EH")))); q = Pile(a, b); r1 = float((q.ridge(F.one_hot(yp, C).double())[1].argmax(1) == ys).float().mean()) * 100; r2, l2 = soft(q.T[:, :2000], q.H[:, :2000]); best[kind] = max(best.get(kind, 0), r1, r2); print(f"text set {seed} | {kind:9s} {s:5s} | least squares {r1:.1f} | softmax regression {r2:.1f} (strength {l2:g}) | {time.time() - t0:.0f}s", flush=True)
print(f"RESULT text set {seed}, 5,000 true labels: trained networks {best['trained']:.1f}, untrained networks {best['untrained']:.1f}. Raw text: see textraw_*_{seed}.log. Needed: trained at least 5 above both")
