"""The whole method in one place, same for pictures and sound. Ten frozen networks that never saw each other's categories, one unlabeled pile, nobody says who answers, one normal network's storage and work.
final.py kind seed feats            signals of the ten networks (and of ten untrained ones) on the pile and the held-out inputs
final.py kind seed gate             with TRUE LABELS: do the trained networks know more about ownership than untrained ones and the raw input? (measuring tool)
final.py kind seed learnsign        56 numbers, learned WITH labels on a practice trial
final.py kind seed run sign.pt|nolabels [need|even|dirs|links] [squeezed.pt]   the method and its rivals inside one network. nolabels = not even on practice networks. squeezed.pt = reuse a saved squeeze."""
import json, sys, time; from pack2 import *; from own import networks, parts; from core import Pile, start, balance; import math
kind, seed, job = sys.argv[1], int(sys.argv[2]), sys.argv[3]; k = 10; W8 = widths_vgg(); E8 = sum(W8); D = W8[-1]; t0 = time.time(); torch.set_grad_enabled(False); f_ = ROOT / f"runs/ffeat_{kind}_{seed}.pt"; say = lambda *a: print(*a, f"{time.time() - t0:.0f}s", flush=True)

def layers2(ns, x, spread=False):                                      # the same for networks squeezed by directions (pack2.py)
    a, e = [], []
    for q in x.split(250):
        aa, ee, ss = [], [], []
        for n in ns:
            h = norm(q)
            for l in n[:-1]: h = F.relu(lay(l, h)); h = F.max_pool2d(h, 2) if l["pool"] else h; ee.append(h.mean((2, 3))); ss += [h.std((2, 3))] if spread and h.shape[2] > 1 else []
            aa.append(h.flatten(1))
        a.append(torch.cat(aa, 1)); e.append(torch.cat(ee + ss, 1))
    return torch.cat(a), torch.cat(e)

def layers(ns, spec, x, spread=False):                                 # last signals, and every layer's average signal, for each network in turn
    a, e, L = [], [], len(spec) - 1
    for q in x.split(250):
        aa, ee, ss = [], [], []
        for n in ns:
            h = norm(q)
            for l in range(L): h = act(spec[l], aff(spec[l], h, n["W"][l], n["b"][l])); ee.append(h.mean((2, 3))); ss += [h.std((2, 3))] if spread and h.shape[2] > 1 else []
            aa.append(h.flatten(1))
        a.append(torch.cat(aa, 1)); e.append(torch.cat(ee + ss, 1))
    return torch.cat(a), torch.cat(e)

def signs(Z, E, ZP, EP, m):                              # 56 simple signs per input and network, standardized per network on the pile
    def raw(z, e, zr, er):
        zz = (z - zr.mean(0)) / zr.std(0); t = z.topk(2, 1).values; s = [t[:, 0], t[:, 0] - t[:, 1], z.logsumexp(1), z.softmax(1).max(1).values, zz.max(1).values, zz.logsumexp(1), z.std(1), z.mean(1)]; o = 0
        for w in W8:
            h, hr = e[:, o:o + w], er[:, o:o + w]; mu = hr.mean(0); q = (h - mu) / (hr.std(0) + 1e-3 * hr.std()); o += w
            s += [h.mean(1), h.norm(dim=1), (h > .1 * mu).float().mean(1), q.pow(2).mean(1).sqrt(), q.max(1).values, h.max(1).values / h.norm(dim=1).clamp(min=1e-6)]
        return torch.stack(s, 1)
    pick = lambda Z, E, i: (Z[:, i * m:(i + 1) * m], E[:, i * E8:(i + 1) * E8]); r = torch.stack([raw(*pick(ZP, EP, i), *pick(ZP, EP, i)) for i in range(k)], 1); v = torch.stack([raw(*pick(Z, E, i), *pick(ZP, EP, i)) for i in range(k)], 1); return (v - r.mean(0)) / r.std(0).clamp(min=1e-6)

def folds_ridge(E, Q, lam, Fo=5):                        # every pile input judged by a solve that never saw it. Inputs-by-inputs form
    s = E.std(0); A = ((E - E.mean(0)) / (s + 1e-3 * s.mean())).float(); K = (A @ A.T).double(); n = len(K); r = lam * K.diagonal().sum() / n; out = torch.empty_like(Q); fold = torch.arange(n, device=K.device) % Fo; mq = Q.mean(0)
    for f in range(Fo): i, j = fold == f, fold != f; out[i] = K[i][:, j] @ torch.linalg.solve(K[j][:, j] + r * torch.eye(int(j.sum()), dtype=K.dtype, device=K.device), Q[j] - mq) + mq
    return out

def toward(L, a=.5, n=300):                              # offsets that move the pile's average guess halfway to even: a pile need not be even
    L = L.double(); t = (a / L.shape[1] + (1 - a) * L.softmax(1).mean(0)).log(); e = torch.zeros(L.shape[1], dtype=L.dtype, device=L.device)
    for _ in range(n): e = e + t - (L + e).log_softmax(1).logsumexp(0) + math.log(len(L))
    return e

def teacher(EP, ZP, w56, m, lP_):                        # lP_ = last signals of the full networks, for the published mixture                             # w56 None = no labels used anywhere, not even on practice networks
                              # better guesses for the pile, from the full networks: usual guess and ownership sign, half each, then ONE joint round
    if w56 is not None: a = signs(ZP, EP, ZP, EP, m) @ w56; sd = a.std(0); a = (a - a.mean(0)) / sd * sd.mean(); inn = ZP.view(-1, k, m).log_softmax(2).double(); gP = ((a.double() + balance(a.double())).log_softmax(1)[:, :, None] + inn).flatten(1)
    z = ((ZP - ZP.mean(0)) / ZP.std(0)).double(); q_ = EP.std(0); q_ = EP / (q_ + 1e-3 * q_.mean()); x_ = ZP.double().softmax(1)      # each network's answer WITHIN its own categories, plus a nudge: the published mixture fed EVERY layer's averages
    l0 = (ZP.view(-1, k, m).log_softmax(2).flatten(1).double() + Pile(q_, q_[:8]).mix(x_, x_[:8], tau=4., dim=256)[0].double()) / 2; lP = l0 if w56 is None else (gP + l0) / 2; A = folds_ridge(EP, lP.softmax(1), .3); b = lP + 2 * A / A.std(); return (b + toward(b)).softmax(1)

def lsq(A, T, lams=(1e-3, 1e-2, 1e-1, .3, 1)):           # direct solve with an offset, strength chosen on a held-back tenth of the pile, no labels
    A, T = A.double(), T.double(); n = len(A) * 9 // 10; best = None; I = lambda M: torch.eye(len(M), dtype=M.dtype, device=M.device)
    def go(A, T, l):
        a, t = A.mean(0), T.mean(0); A, T = A - a, T - t
        if A.shape[1] <= len(A): G = A.T @ A; W = torch.linalg.solve(G + l * G.diagonal().mean() * I(G), A.T @ T)
        else: K = A @ A.T; W = A.T @ torch.linalg.solve(K + l * K.diagonal().mean() * I(K), T)
        return W, t - a @ W
    for l in lams: W, b = go(A[:n], T[:n], l); e = float(((A[n:] @ W + b - T[n:]) ** 2).mean()); best = (e, l) if best is None or e < best[0] else best
    return go(A, T, best[1])

def scorer(YH, m): return lambda S: (lambda q: [round(float(v) * 100, 1) for v in ((q == YH).float().mean(), (q // m == YH // m).float().mean(), (S.view(len(S), k, m)[torch.arange(len(YH), device=S.device), YH // m].argmax(1) == YH % m).float().mean())])(S.argmax(1))

def split(part, seed): g = torch.Generator(DEV).manual_seed(900 + seed); jp, jh = [(part == p).nonzero()[:, 0] for p in (1, 2)]; return jp[torch.randperm(len(jp), device=DEV, generator=g)][:5000], jh[torch.randperm(len(jh), device=DEV, generator=g)][:5000].sort().values

if __name__ == "__main__" and job in ("feats", "run"):
    X, y, part, nC, spec, d_in, widths = parts(kind, seed); m = nC // k; jp, jh = split(part, seed); nets = networks(kind, seed, k); L = len(spec) - 1
if __name__ == "__main__" and job == "feats":
    g = torch.Generator(DEV).manual_seed(77); rnd = [init_net(spec, d_in, widths, m, g) for _ in range(k)]; out = dict(YP=y[jp].cpu(), YH=y[jh].cpu(), xP=X[jp].cpu(), xH=X[jh].cpu(), nC=nC)
    for nm, j in (("P", jp), ("H", jh)):
        a, e = zip(*[layers([n], spec, X[j]) for n in nets]); out["z" + nm] = torch.cat([F.linear(h, n["W"][-1], n["b"][-1]) for h, n in zip(a, nets)], 1).cpu(); out["l" + nm] = torch.cat([h.half().cpu() for h in a], 1); out["e" + nm] = torch.cat([h.half().cpu() for h in e], 1); out["q" + nm] = torch.cat([layers([n], spec, X[j])[1].half().cpu() for n in rnd], 1)
    torch.save(out, f_); say(kind, seed, "pile", len(jp), "held out", len(jh), "| raw, right network, told", scorer(out["YH"], m)(out["zH"]))
if __name__ == "__main__" and job == "gate":
    d = torch.load(f_, mmap=True, map_location="cpu"); nC = d["nC"]; m = nC // k; sc = scorer(d["YH"], m); T = F.one_hot(d["YP"], nC).double(); PP, PH = start(d["zP"].float(), d["zH"].float()); say(kind, seed, "no labels, evened out", sc(PH)); say("  no labels, published mixture", sc(Pile(d["lP"].float(), d["lH"].float()).mix(PP, PH)[1]))
    for nm, a, b in (("trained networks", "eP", "eH"), ("untrained networks", "qP", "qH"), ("raw input", "xP", "xH")):
        A, H = d[a].float().flatten(1), d[b].float().flatten(1); s = A.std(0); s = s + 1e-3 * s.mean() + 1e-9; W, b_ = lsq(A / s, T); say(f"  TRUE LABELS on the pile, {nm}", sc((H / s).double() @ W + b_))
if __name__ == "__main__" and job == "learnsign":
    d = torch.load(f_, mmap=True, map_location="cpu"); m = d["nC"] // k; ZP, EP = d["zP"].float(), d["eP"].float(); S, own = signs(ZP, EP, ZP, EP, m), d["YP"] // m; w = torch.zeros(56, requires_grad=True); g = torch.Generator().manual_seed(0); opt = torch.optim.AdamW([w], 3e-3, weight_decay=1e-2)
    with torch.enable_grad():
        for _ in range(60):
            for i in torch.randperm(len(S), generator=g).split(256): opt.zero_grad(); F.cross_entropy(S[i] @ w, own[i]).backward(); opt.step()
    torch.save(w.detach(), ROOT / f"runs/sign_{kind}_{seed}.pt"); say("sign saved", kind, seed)
if __name__ == "__main__" and job == "run":
    w56 = None if sys.argv[4] == "nolabels" else torch.load(ROOT / "runs" / sys.argv[4], map_location="cpu"); again = sys.argv[6] if len(sys.argv) > 6 else None; how = sys.argv[5] if len(sys.argv) > 5 else "need"; tag = f"{kind}_{seed}_{how}_" + ("nolabels" if w56 is None else sys.argv[4][5:-3]) + ("_again" if again else ""); d = torch.load(f_, mmap=True, map_location="cpu"); nP = len(d["YP"]); X, YH, jp, jh = torch.cat([d["xP"], d["xH"]]).to(DEV), d["YH"].to(DEV), torch.arange(nP, device=DEV), torch.arange(nP, nP + len(d["YH"]), device=DEV)      # the saved pile itself: a seed gives another pile on another device
    for a, j in (("P", jp), ("H", jh)): t = layers(nets, spec, X[j[:64]])[1].cpu(); v = d["e" + a][:64].float(); assert (t - v).abs().max() < .01 * v.abs().max(), "networks and saved signals do not match"
    sc = scorer(YH, m); r = {}; ZP = d["zP"].float().to(DEV); B = cost(spec, d_in, widths, nC); print(kind, "trial", seed, how, "sign", sys.argv[4], flush=True)
    show = lambda nm, S: (r.update({nm: sc(S)}), say(f"  {nm:44s} nobody says, right network, told {r[nm]}"))
    lp = d["lP"].float(); Q = teacher(d["eP"].float(), ZP.cpu(), w56, m, lp).to(DEV); Q0 = Q.cpu() if w56 is None else teacher(d["eP"].float(), ZP.cpu(), None, m, lp).cpu(); show("full size, raw", d["zH"].float().to(DEV)); PP, PH = start(ZP, d["zH"].float().to(DEV)); F_ = Pile(lp, d["lH"].float()); show("full size, evened out", PH); show("full size, published mixture, evened start", F_.mix(PP.cpu(), PH.cpu())[1].to(DEV)); show("full size, published mixture, raw start", F_.mix(ZP.cpu().double().softmax(1), d["zH"].double().softmax(1))[1].to(DEV))
    if not again:
        s = d["eP"].float().std(0); s = s + 1e-3 * s.mean(); W, b = lsq(d["eP"].float() / s, Q.cpu()); jP, jH = (d["eP"].float() / s).double() @ W + b, (d["eH"].float() / s).double() @ W + b; z = lambda Z: ((Z - d["zP"].float().mean(0)) / d["zP"].float().std(0)).double(); a_, b_ = z(d["zP"].float()) + 2 * jP / jP.std(), z(d["zH"].float()) + 2 * jH / jP.std(); show("full size, MINE", (b_ + toward(a_)).to(DEV))
    fitx, chk = norm(X[jp[:2000]]), norm(X[jp[2000:2500]]); w, c = lsq(d["lP"].float(), Q.cpu()); J = (2 * w / (d["lP"].double() @ w).std()).to(DEV); zs = ZP.double().std(0)      # guide for the squeeze
    for i, n in enumerate(nets): J[i * D:(i + 1) * D, i * m:(i + 1) * m] += (n["W"][-1].double() / zs[i * m:(i + 1) * m, None]).T
    __import__("gc").collect(); torch.cuda.empty_cache()      # hand unused memory back before the squeeze. Memory only, no number changes
    joint = [dict(W=n["W"][:-1] + [J[i * D:(i + 1) * D].T.float().contiguous()], b=n["b"][:-1] + [torch.zeros(nC, device=DEV)]) for i, n in enumerate(nets)]
    POS = [256, 64, 64, 16, 16, 4, 4, 1]                 # places per layer after pooling: the spread needs one squaring per place
    def total(ws): a = [sum(cost(spec, d_in, q, nC)[t] for q in ws) for t in (0, 1)]; sp = sum(v for q in ws for v, p in zip(q, POS) if p > 1); more = (sum(sum(q[:-1]) for q in ws) + sp) * nC; av = sum(sum(q) for q in ws) + 3 * sp + sum(v * p for q in ws for v, p in zip(q, POS) if p > 1); return [round((a[0] + more) / B[0], 3), round((a[1] + more + av) / B[1], 3)]      # the final layer listens to every layer: all counted
    R = 15_000 * nC; Rw = max(R, 10_000 * nC + 300_000)
    if again: v = torch.load(ROOT / "runs" / again, map_location=DEV); new, ws = v["new"], v["ws"]
    elif how == "need": new, ws, _ = pack(spec, d_in, joint, widths, [nC] * k, fitx, chk, extra=(R, Rw), B=B)
    elif how == "dirs": new, plan, _ = pack2(spec, d_in, joint, widths, [nC] * k, fitx, chk, extra=(R, Rw), B=B); ws = [q[0] for q in plan]; r["directions"] = [q[1] for q in plan]
    elif how == "links": f = 1.0; ws = None                # one joined network, every layer shared, units kept by the direct solve
    else:
        q = 1.0
        while max(total([[max(2, int(v * q)) for v in widths]] * k)) > 1: q -= .001
        ws = [[max(2, int(v * q)) for v in widths]] * k; new = [rebuild(spec, [n], fitx, v, "keep") for n, v in zip(joint, ws)]
    if how == "links" and not again:
        while ws is None or max(total(ws)) > 1: ws = [[int(v * f) // k * k for v in widths]]; f -= .002
        new = [rebuild(spec, joint, fitx, ws[0], "keep")]
    u = total(ws) if how != "dirs" else [round((sum(count2(n)[t] for n in new) + (sum(sum(q[:-1]) for q in ws) + sum(v for q in ws for v, p in zip(q, POS) if p > 1)) * nC + t * sum(v * (4 + p) for q in ws for v, p in zip(q, POS))) / B[t], 3) for t in (0, 1)]; assert max(u) <= 1, u; torch.save(dict(new=new, ws=ws), ROOT / f"runs/final_{tag}.pt"); say("  squeezed | size, work, everything counted", u)
    (SP, EP), (SH, EH) = [layers2(new, X[j], True) if how == "dirs" else layers(new, spec, X[j], True) for j in (jp, jh)]; SP, EP, SH, EH, ZP, Q = [v.float().cpu() for v in (SP, EP, SH, EH, ZP, Q)]; cut = np.cumsum([0] + [q[-1] for q in ws]); zP, zH = [], []; YH = YH.cpu(); sc = scorer(YH, m)
    for i in range(k): q = slice(cut[i], cut[i + 1]) if len(new) > 1 else slice(None); W, b = lsq(SP[:, q], ZP[:, i * m:(i + 1) * m]); zP.append(SP[:, q].double() @ W + b); zH.append(SH[:, q].double() @ W + b)
    zP, zH = torch.cat(zP, 1), torch.cat(zH, 1); show("ONE NETWORK, raw", zH); PP, PH = start(zP, zH); show("ONE NETWORK, evened out", PH); s = EP.std(0); s = s + 1e-3 * s.mean(); nm_ = sum(sum(q) for q in ws); piles = {"last layer": Pile(SP, SH), "EVERY layer": Pile(EP[:, :nm_] / s[:nm_], EH[:, :nm_] / s[:nm_])}
    for at, F_ in piles.items():                         # the published method, at its own settings and at the ones that did best on the trials, each start, with and without its ridge
        for dim, tau in ((128, 4.), (256, 8.), (128, 8.), (20, 2.)) if at == "last layer" else ((128, 4.), (256, 4.)):
            for nm, a_, b_ in (("evened", PP, PH), ("raw", zP.softmax(1), zH.softmax(1))): q_, h_ = F_.mix(a_, b_, tau=tau, dim=dim); show(f"published, {at}, {dim} {tau:.0f} {nm}", h_); W, b = lsq(SP if at == "last layer" else EP / s, q_); show(f"published, {at}, {dim} {tau:.0f} {nm}, ridge", (SH if at == "last layer" else EH / s).double() @ W + b)
    s = EP.std(0); s = s + 1e-3 * s.mean(); z = lambda Z: (Z - zP.mean(0)) / zP.std(0)
    for nm, T in (("ONE NETWORK, MINE", Q), ("ONE NETWORK, MINE, no sign in the final layer", Q0))[1 if w56 is None else 0:]: W, b = lsq(EP / s, T); jP, jH = (EP / s).double() @ W + b, (EH / s).double() @ W + b; a_, b_ = z(zP) + 2 * jP / jP.std(), z(zH) + 2 * jH / jP.std(); show(nm, b_ + toward(a_))
    r["size, work"], r["widths"] = u, ws; json.dump(r, open(ROOT / f"runs/final_{tag}.json", "w"))
