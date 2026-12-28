"""Packing: several frozen networks, side by side, inside one network's storage AND work. Each layer of each network gets the room it needs.
1. For every layer, measure how much the network's own answers change when that layer is cut to different widths and the next layer is re-solved. No labels.
2. Cut wherever the least damage buys the most storage and work, until everything fits.
3. Rebuild each network layer by layer by least squares at those widths."""
from lib import *
GRID = [1, .85, .7, .57, .46, .36, .28, .21, .15, .1, .065, .04]

@torch.no_grad()
def curves(spec, net, X, Xv, rho=1e-4):
    """damage[l][g]: relative change of the final scores on other inputs when layer l keeps a GRID[g] share of its units."""
    L = len(spec); sc = unit_scores(spec, net, X); Zv = logits(spec, net, Xv); base = ((Zv - Zv.mean(0)) ** 2).mean(); out = []
    for l in range(L - 1):
        G = C = 0
        for b in batches(X): h = forward(spec, net, b, upto=l + 1); D = design(spec[l + 1], h); T = chan(aff(spec[l + 1], h, net["W"][l + 1], net["b"][l + 1])); G = G + D.T @ D; C = C + D.T @ T
        hv = [forward(spec, net, b, upto=l + 1) for b in batches(Xv)]; d = net["W"][l].shape[0]; per = 9 if spec[l + 1]["kind"] == "conv" else 1; row = []
        for f in GRID:
            if f == 1: row.append(0.0); continue
            S = sc[l].topk(max(2, round(d * f))).indices.sort().values; col = torch.cat([(S[:, None] * per + torch.arange(per, device=DEV)).flatten(), torch.tensor([len(G) - 1], device=DEV)]); g = G[col][:, col]; lam = rho * g.diagonal()[:-1].mean()
            W = None
            while W is None:
                r = torch.full((len(g),), float(lam), device=DEV); r[-1] *= 1e-2; Lc, bad = torch.linalg.cholesky_ex(g + torch.diag(r)); W = torch.cholesky_solve(C[col], Lc) if int(bad) == 0 else None; lam *= 10
            w = W[:-1].T; w = w.reshape(len(w), -1, 3, 3) if per == 9 else w; e = n = 0
            for i, h in enumerate(hv):
                z = aff(spec[l + 1], h[:, S], w, W[-1])
                for j in range(l + 2, L): z = aff(spec[j], act(spec[j - 1], z), net["W"][j], net["b"][j])
                e = e + ((z - Zv[i * 250:i * 250 + len(z)]) ** 2).sum(); n += z.numel()
            row.append(float(e / n / base))
        for q in range(1, len(row)): row[q] = max(row[q], row[q - 1])      # damage never falls as a layer gets narrower
        out.append(row)
    return out

def cost(spec, d_in, ws, o, hw=32):
    st = mu = 0; d = d_in
    for s, w in zip(spec, list(ws) + [o]):
        p = d * w * (9 if s["kind"] == "conv" else 1); st += p + w; mu += p * (hw * hw if s["kind"] == "conv" else 1); d = w
        if s["pool"]: hw //= 2
    return st, mu

def allocate(spec, d_in, widths, outs, damage, extra=(0, 0), steps=70, rounds=80, B=None):
    """Widths for every network, weighing all widths of a layer at once. extra: storage and work reserved for anything else in the file.
    Storage and work each get a price. Every layer takes the width with the lowest damage + price; prices move until everything fits."""
    B = B or cost(spec, d_in, widths, sum(outs)); xs = np.log(np.array(GRID[::-1])); K, L1 = len(outs), len(widths); ladder = np.exp(np.linspace(0, math.log(0.04), steps)); hw = []; h = 32
    for q in spec: hw.append(h * h if q["kind"] == "conv" else 1); h //= 2 if q["pool"] else 1
    per = [9 if q["kind"] == "conv" else 1 for q in spec]; wid = [np.maximum(2, (widths[l] * ladder).astype(int)) for l in range(L1)]
    dm = [[np.interp(np.log(ladder), xs, damage[n][l][::-1]) for l in range(L1)] for n in range(K)]; W = lambda n, p: [int(wid[l][p[l]]) for l in range(L1)]
    def use(P): c = [cost(spec, d_in, W(n, P[n]), outs[n]) for n in range(K)]; return [(sum(a[t] for a in c) + extra[t]) / B[t] for t in (0, 1)]
    hurt = lambda P: sum(dm[n][l][P[n][l]] for n in range(K) for l in range(L1))
    def solve(ps, pm, P):
        Q = [list(p) for p in P]
        for n in range(K):
            for _ in range(12):
                old = list(Q[n])
                for l in range(L1):
                    a = d_in if l == 0 else wid[l - 1][Q[n][l - 1]]; b = outs[n] if l == L1 - 1 else wid[l + 1][Q[n][l + 1]]; w = wid[l]
                    price = ps * (per[l] * a * w + w + per[l + 1] * w * b) / B[0] + pm * (per[l] * a * w * hw[l] + per[l + 1] * w * b * hw[l + 1]) / B[1]; Q[n][l] = int(np.argmin(dm[n][l] + price))
                if Q[n] == old: break
        return Q
    f = 1.0; even = None                                                  # start from the even cut, so the answer can never look worse than it
    while even is None or max(use(even)) > 1: q = int(np.argmin(abs(ladder - f))); even = [[q] * L1 for _ in range(K)]; f *= 0.97
    best = (hurt(even), even); ps = pm = float(max(hurt(even), 1e-6)); start = even
    for t in range(rounds):
        P = solve(ps, pm, start); u = use(P); step = 2.0 * 0.95 ** t; ps, pm = ps * math.exp(step * (u[0] - 1)), pm * math.exp(step * (u[1] - 1))
        if max(u) <= 1 and hurt(P) < best[0]: best = (hurt(P), P)
        if t % 10 == 9: start = best[1]
    P = [list(p) for p in best[1]]
    while True:                                                           # hand back any room left over where it helps most
        c = []
        for n in range(K):
            for l in range(L1):
                if P[n][l]: P[n][l] -= 1; u = use(P); c.append((dm[n][l][P[n][l]] - dm[n][l][P[n][l] + 1], n, l)) if max(u) <= 1 else None; P[n][l] += 1
        if not c: break
        _, n, l = min(c); P[n][l] -= 1
    return [W(n, P[n]) for n in range(K)], use(P), (hurt(even), hurt(P))

def pack(spec, d_in, nets, widths, outs, X, Xv, extra=(0, 0), B=None):
    dm = [curves(spec, n, X, Xv) for n in nets]; ws, used, guess = allocate(spec, d_in, widths, outs, dm, extra, B=B); new = [rebuild(spec, [n], X, w, "keep") for n, w in zip(nets, ws)]
    st = [sum(count(spec, n)[t] for n in new) + extra[t] for t in (0, 1)]; B = B or cost(spec, d_in, widths, sum(outs)); assert st[0] <= B[0] and st[1] <= B[1]; print("   expected damage: even cut", round(guess[0], 3), "| by need", round(guess[1], 3), flush=True); return new, ws, [round(s / b, 3) for s, b in zip(st, B)]

if __name__ == "__main__":                                                # hand checks on small made-up networks
    g = torch.Generator(DEV).manual_seed(0); sp = spec_mlp(2); A = init_net(sp, 20, [32, 32], 5, g)
    for l in (0, 1): A["W"][l][8:] = 0; A["b"][l][8:] = -1                 # only 8 of 32 units do anything in each layer
    X = torch.randn(4000, 20, device=DEV, generator=g); d = curves(sp, A, X, torch.randn(1000, 20, device=DEV, generator=g)); print("damage by width, only 8 of 32 units matter:", [[round(v, 4) for v in r] for r in d]); assert max(d[0][5], d[1][5]) < 1e-3 < min(d[0][8], d[1][8])
    N, ws, u = pack(sp, 20, [A, A, A], [32, 32], [5, 5, 5], X, X[:1000]); e = max(float((forward(sp, n, X) - forward(sp, A, X)).abs().max()) for n in N); print("three copies packed into one:", ws, "size, work", u, "largest error", e); assert e < 1e-2
    v = init_net(spec_vgg(), 3, widths_vgg(), 50, g); assert cost(spec_vgg(), 3, widths_vgg(), 50) == count(spec_vgg(), v); print("checks passed")
