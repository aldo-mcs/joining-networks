"""Squeezing one transformer without labels or training steps, by least squares on unlabeled pictures.
Known pieces: turning and cutting the shared stream (SliceGPT, 2401.15024), balanced cuts by size of signal times size of its effect (balanced truncation), refitting layer by layer (as in pack.py).
A LayerNorm removes the mean and divides by the length. Both survive a turn of the stream, so the stream can be cut along any directions, not only along single units."""
import sys, time; from vitdata import *
W0, HD, T = 384, 32, 65; SC = 1 / math.sqrt(384)
rm = lambda h: (lambda c: c / (c.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt())(h - h.mean(-1, keepdim=True)); heads = lambda z: z.view(z.shape[0], z.shape[1], 12, HD).transpose(1, 2); joinh = lambda a: a.transpose(1, 2).flatten(2)
def fold(p, own, raw=False):                                        # norm gains and offsets go into the maps that read them
    a = {n: v[0].to(DEV).float() for n, v in p.items()}; rd = lambda W, b, g, o: ((lambda w: w - w.mean(1, keepdim=True))(W * g), W @ o[0] + b[0]); N = dict(E=a["emb.W"], pos=torch.cat([a["cls"] + a["pos"][:1], a["pos"][1:] + a["emb.b"]]), B=[])
    for i in range(7): g = lambda x, n: rd(a[f"{i}.{x}.W"], a[f"{i}.{x}.b"], a[f"{i}.{n}.g"], a[f"{i}.{n}.o"]); N["B"].append(dict(q=g("q", "n1"), k=g("k", "n1"), v=g("v", "n1"), o=(a[f"{i}.o.W"], a[f"{i}.o.b"][0]), up=g("up", "n2"), dn=(a[f"{i}.down.W"], a[f"{i}.down.b"][0])))
    non = torch.ones(a["head.W"].shape[0], dtype=torch.bool, device=DEV); non[own] = False; m = (a["head.W"][non].mean(0), a["head.b"][:, non].mean(1, keepdim=True)) if non.any() and not raw else (0, 0)      # own scores against the average of the scores it gives to categories it does not own: that is what averaging all 100 scores does
    N["H"] = rd(a["head.W"][own] - m[0], a["head.b"][:, own] - m[1], a["nf.g"], a["nf.o"]); return N
ap = lambda z, m: z @ m[0].T + m[1]
def begin(N, w): return torch.cat([torch.zeros(len(w), 1, W0, device=DEV), w @ N["E"].T], 1) + N["pos"]
def block(N, i, h, see=None):                            # the original block, showing its inner signals. The last block only needs its class token
    b, last = N["B"][i], i == 6; keep = see if see is not None else (lambda n, x: x); z = keep("z1", rm(h)); q, k, v = heads(ap(z[:, :1] if last else z, b["q"])), heads(ap(z, b["k"])), heads(ap(z, b["v"])); s = keep("s", q @ k.transpose(2, 3) * SC); a = keep("a", s.softmax(-1) @ v)
    h1 = (h[:, :1] if last else h) + ap(joinh(a), b["o"]); z2 = keep("z2", rm(h1)); u = ap(z2, b["up"]); f1 = keep("f1", F.gelu(u)); s2 = ap(f1, b["dn"]); f2 = keep("f2", F.gelu(s2)); return h1 + f2, dict(q=q, k=k, v=v, h1=h1, u=u, s2=s2)
def whole(N, w):
    h = begin(N, w)
    for i in range(7): h, _ = block(N, i, h)
    return ap(rm(h[:, 0]), N["H"])
def root(S, inv=True, eps=1e-6): e, U = torch.linalg.eigh(S.double()); e = e.clamp(min=0); ok = e > e[-1] * eps; r = (U * e.sqrt()) @ U.T; return (r, (U[:, ok] / e[ok].sqrt()) @ U[:, ok].T) if inv else r
class Cov:                                               # mean-free spread of a signal and the summed square of its effect
    def __init__(s): s.n = s.m = s.S = s.G = 0
    def add(s, x, g, pics): x, g = x.reshape(-1, x.shape[-1]).double(), g.reshape(-1, g.shape[-1]).double(); s.n += len(x); s.m = s.m + x.sum(0); s.S = s.S + x.T @ x; s.G = s.G + g.T @ g / pics
    def cov(s): m = s.m / s.n; return s.S / s.n - torch.outer(m, m)
def study(N, x, bs=200, seed=5):                         # one backward pass from a random mix of the network's own scores: which signals matter. No label, no training step
    g = torch.Generator(DEV).manual_seed(seed); n = len(x); Z = torch.cat([whole(N, vit.words(n100(b))) for b in x.split(500)]); sd = Z.std(0); D = {}; QK = {}; P = [Cov() for _ in range(15)]
    for xb in x.split(bs):
        kept = {}; h = begin(N, vit.words(n100(xb))).requires_grad_(True)
        with torch.enable_grad():
            for i in range(7):
                def see(nm, t, i=i): t.retain_grad(); kept[i, nm] = t; return t
                h, t = block(N, i, h, see); kept[i, "q"], kept[i, "k"] = t["q"].detach(), t["k"].detach()
            zf = rm(h[:, 0]); zf.retain_grad(); out = ap(zf, N["H"]); (out * torch.randn(out.shape, device=DEV, generator=g) / sd).sum().backward()
        P[14].add(zf.detach(), zf.grad, n)
        for i in range(7):
            P[2 * i].add(kept[i, "z1"].detach(), kept[i, "z1"].grad, n); P[2 * i + 1].add(kept[i, "z2"].detach(), kept[i, "z2"].grad, n)
            for nm in ("f1", "f2"): D.setdefault((i, nm), Cov()).add(kept[i, nm].detach(), kept[i, nm].grad, n)
            for hd in range(12): D.setdefault((i, "a", hd), Cov()).add(kept[i, "a"][:, hd].detach(), kept[i, "a"].grad[:, hd], n)
            q, k = kept[i, "q"].double(), kept[i, "k"].double(); k = k - k.mean(2, keepdim=True); r = QK.setdefault(i, [0, 0, 0]); r[0] = r[0] + (q.transpose(2, 3) @ q).sum(0) / (n * q.shape[2]); r[1] = r[1] + (k.transpose(2, 3) @ k).sum(0) / (n * T); r[2] = r[2] + (kept[i, "s"].grad.double() ** 2).sum((0, 2, 3)) / n
    C = len(sd); R = dict(C=C); S = sum(c.cov() for c in P) / 15; G = sum(c.G for c in P) / C; R["stream"] = (S, G); R["b"] = []
    for i in range(7):
        b = dict(f1=(D[i, "f1"].cov().diagonal() * D[i, "f1"].G.diagonal() / C), f2=(D[i, "f2"].cov().diagonal() * D[i, "f2"].G.diagonal() / C), qk=[], v=[])
        for hd in range(12):
            (a, ai), (c, ci) = root(QK[i][0][hd]), root(QK[i][1][hd]); U, s, V = torch.linalg.svd(a @ c); b["qk"].append((s ** 2 * SC ** 2 * QK[i][2][hd] / C, (ai @ U * s.sqrt()).float(), (ci @ V.T * s.sqrt()).float()))
            c = D[i, "a", hd]; r, ri = root(c.cov()); e, U = torch.linalg.eigh(r @ c.G @ r / C); b["v"].append((e.flip(0).clamp(min=0), (ri @ U.flip(1)).float()))
        R["b"].append(b)
    return R
def cost(d, rq, rv, m1, m2, outs):                       # (numbers stored, multiplications for one picture). m2 = 0: the inner layer is folded away
    st, mu = 48 * d + T * d + (d + 1) * outs, 64 * 48 * d + 2 * d + d * outs
    for i in range(7):
        t = 1 if i == 6 else T; a, b, c, e = rq[i], rv[i], m1[i], m2[i]; ml = d * c + (c * e + e * d if e else c * d); st += 2 * a * (d + 1) + b * (d + 1) + d * (b + 1) + ml + c + e + d + 2; mu += (t + T) * d * a + T * d * b + t * b * d + t * T * (a + b) + t * ml + 2 * d * (T + t)
    return st, mu
NORMAL = (6303460, cost(384, [384] * 7, [384] * 7, [384] * 7, [0] * 7, 100)[1] + 384 * (6 * 130 + 66 + 1)); assert cost(384, [384] * 7, [384] * 7, [384] * 7, [0] * 7, 100)[0] < NORMAL[0]     # one normal network: its own numbers, and its work with the same shortcut for the last block, plus the norm gains
def plan(R, d, share, inner=True):                       # keep a piece when its effect is worth its cost; one price for everything, set so the network just fits
    cat = lambda f: [f(b) for b in R["b"]]; q, v, f1, f2 = cat(lambda b: torch.cat([x[0] for x in b["qk"]])), cat(lambda b: torch.cat([x[0] for x in b["v"]])), cat(lambda b: b["f1"]), cat(lambda b: b["f2"])
    def at(pr):
        m2 = [384 if inner else 0] * 7
        for _ in range(6 if inner else 1):
            rq, rv, m1, m2n = [], [], [], []
            for i in range(7):
                t = 1 if i == 6 else T; c = lambda st, mu: st / NORMAL[0] + mu / NORMAL[1]; rq.append(int((q[i] > pr * c(2 * d, (t + T) * d + t * T)).sum())); rv.append(int((v[i] > pr * c(2 * d, (T + t) * d + t * T)).sum()))
                o = m2[i] if inner else d; m1.append(max(8, int((f1[i] > pr * c(d + o, t * (d + o))).sum()))); m2n.append(max(8, int((f2[i] > pr * c(d + m1[-1], t * (d + m1[-1]))).sum())) if inner else 0)
            m2 = m2n
        return rq, rv, m1, m2
    lo, hi = 1e-12, 1e6
    for _ in range(60):
        mid = math.sqrt(lo * hi); st, mu = cost(d, *at(mid), R["C"]); ok = st <= share * NORMAL[0] and mu <= share * NORMAL[1]; lo, hi = (lo, mid) if ok else (mid, hi)
    return at(hi)
def solve(A, Y, rho=1e-4, f=lambda y: y):                 # least squares with an offset. Y may wait in normal memory, f picks or turns its columns piece by piece
    A, Y = A.reshape(-1, A.shape[-1]), Y.reshape(-1, Y.shape[-1]); n = len(A); ps = list(zip(A.split(65000), Y.split(65000))); ma = sum(a.double().sum(0) for a, _ in ps) / n; my = sum(f(y.to(DEV)).double().sum(0) for _, y in ps) / n; G = C = 0
    for a, y in ps: a = a - ma.float(); G = G + (a.T @ a).double(); C = C + (a.T @ (f(y.to(DEV)) - my.float())).double()
    if float(G.diagonal().mean()) == 0: return torch.zeros(len(my), len(G), device=DEV), my.float()      # inputs that never change (a silent layer): only the constant is left. Before 25 Dec 23:06 this case crashed
    W = torch.linalg.solve(G + rho * G.diagonal().mean() * torch.eye(len(G), device=DEV, dtype=torch.double), C).T; return W.float(), (my - W @ ma).float()
def basis(R, d, mix):                                    # directions of the stream: size of signal times size of effect, with a share `mix` of plain size
    S, G = R["stream"]; r, ri = root(S); M = r @ (G / G.trace() * (1 - mix) + mix * torch.eye(W0, device=DEV, dtype=torch.double) / W0) @ r; e, U = torch.linalg.eigh(M); U = U.flip(1)[:, :d]; A, B = ri @ U, r @ U; K = B.T @ B; k, ki = root(K, eps=1e-12); return (A @ k).float(), (B @ ki).float()
def squeeze(N, R, x, d, share, mix=.3, inner=True, rho=1e-4):
    """Rebuilds the network at the planned sizes, block by block, on what the small network itself sees. Every writer also corrects the errors made so far."""
    rq, rv, m1, m2 = pl = plan(R, d, share, inner); A, _ = basis(R, d, mix); w = vit.words(n100(x)); H = begin(N, w); Q = dict(E=A.T @ N["E"], pos=N["pos"] @ A, B=[], pl=pl, d=d); c = H @ A
    nrm = lambda c, tau: c / ((c.pow(2).sum(-1, keepdim=True) + tau) / W0 + 1e-5).sqrt(); tail = lambda H, c: float(((H - H.mean(-1, keepdim=True)).pow(2).sum(-1) - c.pow(2).sum(-1)).mean().clamp(min=0))
    for i in range(7):
        b, last = R["b"][i], i == 6; ks = lambda a, r: [torch.sort(torch.stack([torch.cat([x[0] for x in a]), torch.arange(12 * HD, device=DEV).double()]), dim=1)][0] if 0 else torch.cat([x[0] for x in a]).topk(r).indices
        iq, iv, u1 = ks(b["qk"], rq[i]).sort().values, ks(b["v"], rv[i]).sort().values, b["f1"].topk(m1[i]).indices.sort().values; hq, hv = iq // HD, iv // HD; Tq = torch.block_diag(*[x[1] for x in b["qk"]])[:, iq]; Tk = torch.block_diag(*[x[2] for x in b["qk"]])[:, iq]; Tv = torch.block_diag(*[x[1] for x in b["v"]])[:, iv]
        Hn, H1, parts = [], [], []
        for h in H.split(500): o, t = block(N, i, h); Hn.append(o); H1.append(t.pop("h1")); parts.append({a: (joinh(v) if a in "qkv" else v).cpu() for a, v in t.items()}); del o, t
        Hn, H1 = torch.cat(Hn), torch.cat(H1); g = lambda n: torch.cat([p[n] for p in parts]); t1 = tail(H, c); del H; z = nrm(c, t1); zq = z[:, :1] if last else z
        mq, mk, mv = solve(zq, g("q"), rho, lambda y: y @ Tq), solve(z, g("k"), rho, lambda y: y @ Tk), solve(z, g("v"), rho, lambda y: y @ Tv); onq, onv = [(hq == j).nonzero()[:, 0] for j in range(12)], [(hv == j).nonzero()[:, 0] for j in range(12)]; S = dict(q=mq, k=mk, v=mv, onq=onq, onv=onv, t1=t1)
        a = torch.cat([mixed(S, zz, last) for zz in z.split(500)]); base = c[:, :1] if last else c; del zq, z; S["o"] = solve(a, H1 @ A - base, rho); c = base + ap(a, S["o"]); del a, base; S["t2"] = tail(H1, c); del H1; z2 = nrm(c, S["t2"]); S["up"] = solve(z2, g("u"), rho, lambda y: y[..., u1]); f = F.gelu(ap(z2, S["up"]))
        if m2[i]: u2 = b["f2"].topk(m2[i]).indices.sort().values; S["in"] = solve(f, g("s2"), rho, lambda y: y[..., u2]); f = F.gelu(ap(f, S["in"]))
        del z2; S["wr"] = solve(f, Hn @ A - c, rho); c = c + ap(f, S["wr"]); H = Hn; Q["B"].append(S)
    Q["t"] = tail(H, c); Q["H"] = solve(nrm(c[:, 0], Q["t"]), ap(rm(H[:, 0]), N["H"]), 1e-3); return Q
def mixed(S, z, last):                                   # attention of the small network; a head may keep a different number of numbers for "who looks" and "what is passed on"
    q, k, v = ap(z[:, :1] if last else z, S["q"]), ap(z, S["k"]), ap(z, S["v"]); return torch.cat([(q[..., a] @ k[..., a].transpose(1, 2) * SC).softmax(-1) @ v[..., b] for a, b in zip(S["onq"], S["onv"]) if len(b)], -1)[..., torch.cat([b for b in S["onv"] if len(b)]).argsort()]
def small(Q, x, feat=False, blocks=False):               # scores (and last signals, and every block's class token and average token) of the squeezed network
    nrm = lambda c, tau: c / ((c.pow(2).sum(-1, keepdim=True) + tau) / W0 + 1e-5).sqrt(); out = []
    for b in x.split(500):
        w = vit.words(n100(b)); c = torch.cat([torch.zeros(len(w), 1, Q["d"], device=DEV), w @ Q["E"].T], 1) + Q["pos"]; e = []
        for i, S in enumerate(Q["B"]):
            a = mixed(S, nrm(c, S["t1"]), i == 6); c = (c[:, :1] if i == 6 else c) + ap(a, S["o"]); f = F.gelu(ap(nrm(c, S["t2"]), S["up"])); f = F.gelu(ap(f, S["in"])) if "in" in S else f; c = c + ap(f, S["wr"])
            if blocks and i < 6: r = nrm(c, Q["B"][i + 1]["t1"]); e += [r[:, 0], r[:, 1:].mean(1)]
        z = nrm(c[:, 0], Q["t"]); out.append(torch.cat([ap(z, Q["H"])] + ([z] if feat or blocks else []) + (e if blocks else []), 1))
    return torch.cat(out)
def numbers(Q): return Q["E"].numel() + Q["pos"].numel() + sum(m.numel() for m in Q["H"]) + 1 + sum(2 + sum(m.numel() for a in ("q", "k", "v", "o", "up", "in", "wr") if a in S for m in S[a]) for S in Q["B"])
