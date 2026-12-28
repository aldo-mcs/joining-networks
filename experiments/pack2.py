"""Packing by directions. A layer that uses only r directions is split in two: a thin layer that computes those r directions, then a cheap layer that
spreads them over the units. Room is chosen for units AND directions, per layer and per network, by measured damage to the network's own scores.
Everything is least squares on unlabeled inputs. A packed network is a list of layers dict(W1, W2 or None, b, conv, pool)."""
from pack import *
RG = [1, .7, .5, .36, .26, .19, .135, .095, .065, .045, .03, .02, .012]

def lay(q, x):
    if q["conv"]:
        if q["W2"] is None: return F.conv2d(x, q["W1"], q["b"], padding=1)
        return F.conv2d(F.conv2d(x, q["W1"], padding=1), q["W2"][:, :, None, None], q["b"])
    x = x.flatten(1); return F.linear(x, q["W1"], q["b"]) if q["W2"] is None else F.linear(F.linear(x, q["W1"]), q["W2"], q["b"])
def fwd(net, x, upto=None):
    for l, q in enumerate(net):
        if l == upto: return x
        z = lay(q, x); x = z if l == len(net) - 1 else (F.max_pool2d(F.relu(z), 2) if q["pool"] else F.relu(z))
    return x
def scores2(net, X): return torch.cat([fwd(net, b) for b in batches(X, 500)])
def count2(net, hw=32):                                                   # storage and multiplications, every weight of both halves
    st = mu = 0
    for q in net:
        n = q["W1"].numel() + (0 if q["W2"] is None else q["W2"].numel()); st += n + q["b"].numel(); mu += n * (hw * hw if q["conv"] else 1); hw //= 2 if q["pool"] else 1
    return st, mu

@torch.no_grad()
def rank_curves(spec, net, X, Xv):
    """damage when layer l may only use a RG[g] share of its directions (the strongest ones on the unlabeled inputs)."""
    L = len(spec); Zv = logits(spec, net, Xv); base = ((Zv - Zv.mean(0)) ** 2).mean(); out = []
    for l in range(L - 1):
        s = c = n = 0
        for b in batches(X): z = chan(aff(spec[l], forward(spec, net, b, upto=l), net["W"][l], net["b"][l])).double(); s = s + z.sum(0); c = c + z.T @ z; n += len(z)
        mu = s / n; e, V = torch.linalg.eigh((c / n - mu[:, None] * mu[None]).cpu()); V = V.flip(1).float().to(DEV); mu = mu.float(); zs = [aff(spec[l], forward(spec, net, b, upto=l), net["W"][l], net["b"][l]) for b in batches(Xv)]; row = []
        for f in RG:
            if f == 1: row.append(0.0); continue
            U = V[:, :max(1, round(len(mu) * f))]; er = m = 0
            for i, z in enumerate(zs):
                y = chan(z) - mu; y = y @ U @ U.T + mu; h = y.reshape(z.shape[0], *z.shape[2:], -1).movedim(-1, 1) if z.dim() == 4 else y
                for j in range(l + 1, L): h = aff(spec[j], act(spec[j - 1], h), net["W"][j], net["b"][j])
                er = er + ((h - Zv[i * 250:i * 250 + len(h)]) ** 2).sum(); m += h.numel()
            row.append(float(er / m / base))
        for q in range(1, len(row)): row[q] = max(row[q], row[q - 1])
        out.append(row)
    return out

def allocate2(spec, d_in, widths, outs, du, dr, extra=(0, 0), steps=60, rounds=70, B=None):
    """Units and directions for every layer of every network. Same price idea as allocate()."""
    B = B or cost(spec, d_in, widths, sum(outs)); K, L1 = len(outs), len(widths); hw, h = [], 32
    for q in spec: hw.append(h * h if q["kind"] == "conv" else 1); h //= 2 if q["pool"] else 1
    p9 = [9 if q["kind"] == "conv" else 1 for q in spec]; lu, lr = np.exp(np.linspace(0, math.log(.04), steps)), np.exp(np.linspace(0, math.log(.012), steps))
    U = [np.maximum(2, (widths[l] * lu).astype(int)) for l in range(L1)]; Rk = [np.maximum(1, (widths[l] * lr).astype(int)) for l in range(L1)]; it = lambda lad, g, d: np.interp(np.log(lad), np.log(np.array(g[::-1])), np.array(d[::-1]))
    Du = [[it(lu, GRID, du[n][l]) for l in range(L1)] for n in range(K)]; Dr = [[it(lr, RG, dr[n][l]) for l in range(L1)] for n in range(K)]
    one = lambda l, a, w, r: np.minimum(p9[l] * a * w, r * (p9[l] * a + w)) if l < L1 else p9[l] * a * w         # weights in layer l: whole, or split in two if that is cheaper
    def size(n, q): st = mu = 0; a = d_in; ws = [U[l][q[l]] for l in range(L1)] + [outs[n]]; rs = [Rk[l][q[L1 + l]] for l in range(L1)] + [0]; return [f(one(l, a_, ws[l], rs[l]), l, ws[l]) for l, a_ in enumerate([d_in] + ws[:-1]) for f in ()] or np.sum([(lambda v: (v + ws[l], v * hw[l]))(one(l, a_, ws[l], rs[l])) for l, a_ in enumerate([d_in] + ws[:-1])], 0)
    use = lambda P: (np.sum([size(n, P[n]) for n in range(K)], 0) + np.array(extra)) / np.array(B); hurt = lambda P: sum(Du[n][l][P[n][l]] + Dr[n][l][P[n][L1 + l]] for n in range(K) for l in range(L1))
    def solve(ps, pm, P):
        P = [list(q) for q in P]; pr = lambda l, v, w: ps * (v + w) / B[0] + pm * v * hw[l] / B[1]
        for n in range(K):
            q = P[n]
            for _ in range(10):
                old = list(q)
                for l in range(L1):
                    a = d_in if l == 0 else U[l - 1][q[l - 1]]; nxt = outs[n] if l == L1 - 1 else U[l + 1][q[l + 1]]; rn = 0 if l == L1 - 1 else Rk[l + 1][q[L1 + l + 1]]
                    q[l] = int(np.argmin(Du[n][l] + pr(l, one(l, a, U[l], Rk[l][q[L1 + l]]), U[l]) + pr(l + 1, one(l + 1, U[l], nxt, rn), nxt))); q[L1 + l] = int(np.argmin(Dr[n][l] + pr(l, one(l, a, U[l][q[l]], Rk[l]), U[l][q[l]])))
                if q == old: break
        return P
    best = None; ps = pm = 1.0; st = [[steps // 3] * (2 * L1) for _ in range(K)]
    for t in range(rounds):
        P = solve(ps, pm, st); u = use(P); s = 2.0 * 0.95 ** t; ps, pm = ps * math.exp(s * float(np.clip(u[0] - 1, -1, 1))), pm * math.exp(s * float(np.clip(u[1] - 1, -1, 1)))
        if max(u) <= 1 and (best is None or hurt(P) < best[0]): best = (hurt(P), P)
        if best and t % 10 == 9: st = best[1]
    P = [list(q) for q in best[1]]
    while True:
        c = []
        for n in range(K):
            for i in range(2 * L1):
                if P[n][i]: P[n][i] -= 1; g = (Du[n][i] if i < L1 else Dr[n][i - L1]); c.append((g[P[n][i]] - g[P[n][i] + 1], n, i)) if max(use(P)) <= 1 else None; P[n][i] += 1
        if not c or min(c)[0] >= 0: break
        _, n, i = min(c); P[n][i] -= 1
    out = []
    for q in P:
        ws = [int(U[l][q[l]]) for l in range(L1)]; out.append((ws, [int(Rk[l][q[L1 + l]]) if Rk[l][q[L1 + l]] * (p9[l] * a + ws[l]) < p9[l] * a * ws[l] else None for l, a in enumerate([d_in] + ws[:-1])]))
    return out, use(P), hurt(P)

@torch.no_grad()
def rebuild2(spec, net, X, ws, rs):
    """Layer by layer: least squares from what the packed network really sees to what the frozen network computed, then keep the strongest directions."""
    L = len(spec); sc = unit_scores(spec, net, X); new = []; bs = min(250, max(1, len(X) // 8))
    for l in range(L):
        S = Sums(); last = l == L - 1; keep = None if last else sc[l].topk(ws[l]).indices.sort().values
        for i, b in enumerate(batches(X, bs)): z = chan(aff(spec[l], forward(spec, net, b, upto=l), net["W"][l], net["b"][l])); S.add(design(spec[l], fwd(new, b) if False else (b if l == 0 else fwd(new + [None], b, upto=l))), z if last else z[:, keep], int(i % 8 == 7))
        W, _ = fit(S); W = W.double(); conv = spec[l]["kind"] == "conv"; d = W.shape[1]; q = dict(conv=conv, pool=spec[l]["pool"], W2=None); r = None if last else rs[l]
        shape = lambda M: (lambda t: t.reshape(len(t), -1, 3, 3) if conv else t)(M.T.float()).contiguous()
        if r is None or r >= d: q["W1"], q["b"] = shape(W[:-1]), W[-1].float()
        else:
            G = S.total()[0]; n = G[-1, -1]; m = G[-1] @ W / n; M = W.T @ G @ W / n - m[:, None] * m[None]; e, V = torch.linalg.eigh(((M + M.T) / 2).cpu()); V = V[:, -r:].to(W.device)
            q["W1"], q["W2"], q["b"] = shape(W[:-1] @ V), V.float().contiguous(), (m + (W[-1] - m) @ V @ V.T).float()      # around the average output, so the average is kept exactly
        new.append(q)
    return new

def pack2(spec, d_in, nets, widths, outs, X, Xv, extra=(0, 0), curves_=None, B=None):
    cv = curves_ or [(curves(spec, n, X, Xv), rank_curves(spec, n, X, Xv)) for n in nets]; plan, u, h = allocate2(spec, d_in, widths, outs, [c[0] for c in cv], [c[1] for c in cv], extra, B=B); new = [rebuild2(spec, n, X, *p) for n, p in zip(nets, plan)]
    c = np.sum([count2(n) for n in new], 0) + np.array(extra); B = B or cost(spec, d_in, widths, sum(outs)); assert (c <= np.array(B)).all(), (c, B); print("   expected damage by directions", round(float(h), 3), flush=True); return new, plan, [round(float(a / b), 3) for a, b in zip(c, B)]

if __name__ == "__main__":
    g = torch.Generator(DEV).manual_seed(0); sp = spec_mlp(2); A = init_net(sp, 20, [64, 64], 5, g); X = torch.randn(6000, 20, device=DEV, generator=g); N = rebuild2(sp, A, X, [64, 64], [None, None]); assert (fwd(N, X) - forward(sp, A, X)).abs().max() < 1e-3
    A["W"][1] = torch.randn(64, 4, device=DEV, generator=g) @ torch.randn(4, 64, device=DEV, generator=g) / 8                     # layer 2 uses 4 directions, all 64 units on
    N = rebuild2(sp, A, X, [64, 64], [None, 4]); e = float((fwd(N, X) - forward(sp, A, X)).abs().max()); print("a 4-direction layer kept in 4 directions, largest error", e); assert e < 1e-2 and count2(N)[0] < count(sp, A)[0]
    N, plan, u = pack2(sp, 20, [A, A], [64, 64], [5, 5], X, X[:1000]); print("two copies in one:", plan, "size, work", u, "largest error", max(float((fwd(n, X) - forward(sp, A, X)).abs().max()) for n in N))
    v = init_net(spec_vgg(), 3, widths_vgg(), 10, g); XP = torch.randn(300, 3, 32, 32, device=DEV); q = [dict(conv=s["kind"] == "conv", pool=s["pool"], W1=W, W2=None, b=b) for s, W, b in zip(spec_vgg(), v["W"], v["b"])]; assert count2(q) == count(spec_vgg(), v) and (fwd(q, XP) - forward(spec_vgg(), v, XP)).abs().max() < 1e-4; print("checks passed")
