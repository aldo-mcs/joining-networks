"""KF-Gradient without labels ("Uniform"), copied step by step from the authors' MIT code (kf_gradient.py, grad_fusion_base.py, k_means_gpu.py, settings in fuse_all_vits.py): level by level, group the units of all
networks by k-means, line the groups up with the stream, then TRAIN that level (up to 100 rounds, AdamW 1e-3, penalty 1e-4, batch 32, stop after 15 rounds without gain) to give the group averages.
Distances come from the units' inner products, which gives the same k-means with far less memory. kfgrad.py seed k first|mixed   (first = as published: 5,000 pictures of the first network's categories; mixed = the shared pile)"""
import sys, time; from vitdata import *; from scipy.optimize import linear_sum_assignment; D = 384
def embed(p, w): return torch.cat([p["cls"][0].expand(len(w), 1, D), w @ p["emb.W"][0].T + p["emb.b"][0]], 1) + p["pos"][0]
def blk(p, i, h):
    L = lambda n, z: F.linear(z, p[f"{i}.{n}.W"][0], p[f"{i}.{n}.b"][0, 0]); N = lambda n, z: F.layer_norm(z, (D,), p[f"{i}.{n}.g"][0, 0], p[f"{i}.{n}.o"][0, 0]); b, t, _ = h.shape; f = lambda z: z.view(b, t, 12, 32).transpose(1, 2); z = N("n1", h)
    h = h + L("o", F.scaled_dot_product_attention(f(L("q", z)), f(L("k", z)), f(L("v", z)), scale=1 / math.sqrt(D)).transpose(1, 2).reshape(b, t, D)); h = h + F.gelu(L("down", F.gelu(L("up", N("n2", h))))); return h[:, 0] if i == 6 else h
def head(p, h): return F.linear(F.layer_norm(h, (D,), p["nf.g"][0, 0], p["nf.o"][0, 0]), p["head.W"][0], p["head.b"][0, 0])
level = lambda p, l, h: embed(p, h) if l == 0 else head(p, h) if l == 8 else blk(p, l - 1, h)
def far_start(G, K, gen):                                # first unit at random, then always the unit farthest from all chosen ones
    n = len(G); g = G.diagonal(); j = int(torch.randint(0, n, (1,), device=DEV, generator=gen)); best = (g - 2 * G[j] + g[j]).clamp(min=0); a = torch.zeros(n, dtype=torch.long, device=DEV)
    for t in range(1, K): j = int(best.argmax()); d = (g - 2 * G[j] + g[j]).clamp(min=0); m = d < best; best[m] = d[m]; a[m] = t
    return a
def dist(G, A): AG = A @ G; return (G.diagonal()[None] - 2 * AG + (AG * A).sum(1)[:, None]).clamp(min=0)
def avg(a, K): A = torch.zeros(K, len(a), device=DEV, dtype=torch.double); A[a, torch.arange(len(a), device=DEV)] = 1; return A / A.sum(1, keepdim=True).clamp(min=1)
def step(G, K, A):
    dm, a = dist(G, A).min(0); n = torch.bincount(a, minlength=K).tolist(); empty = [i for i in range(K) if n[i] == 0]
    while empty:                                         # an empty group takes the unit that fits its own group worst
        i = empty.pop(); j = int(dm.argmax()); dm[j] = -math.inf
        if n[int(a[j])] == 1: empty.append(i); continue
        n[int(a[j])] -= 1; a[j] = i
    return a, float(torch.where(dm == -math.inf, 0., dm).sum())
def lloyd(G, K, a):
    best, wait = math.inf, 0
    for _ in range(1000):
        b, c = step(G, K, avg(a, K))
        if torch.equal(a, b): break
        a = b
        if c >= best * .999:
            wait += 1
            if wait >= 10: break
        else: best, wait = c, 0
    return a, float(dist(G, avg(a, K)).min(0)[0].sum())
def group(O, K, gen):                                    # O: units side by side, one block of K per network
    G = torch.zeros(O.shape[1], O.shape[1], device=DEV, dtype=torch.double)
    for o in O.split(20000): o = o.to(DEV).float(); G += (o.T @ o).double()
    tries = [lloyd(G, K, far_start(G, K, gen))]
    for s in range(0, len(G), K): A = torch.zeros(K, len(G), device=DEV, dtype=torch.double); A[torch.arange(K), s + torch.arange(K)] = 1; tries.append(lloyd(G, K, step(G, K, A)[0]))
    return min(tries, key=lambda t: t[1])
def fuse(nets, x, seed, say=True, rounds=100, own=None):           # the networks' own signals wait in normal memory: they do not fit on the card together
    gen = torch.Generator(DEV).manual_seed(seed); k, n = len(nets), len(x); w = vit.words(n100(x)); p = {a: v.clone() for a, v in nets[0].items()}; fresh = vit.init(1, p["head.W"].shape[1], DEV, gen); hs = [w.cpu()] * k; hf = w; t0 = time.time(); run_ = lambda q, l, h: torch.cat([level(q, l, b.to(DEV)) for b in h.split(500)])
    for turn in range(10 if own else 9):                 # turn 9: the last level once more, taught by each network's own scores as they are instead of the published average
        l = min(turn, 8); again = turn == 9
        if again: first, hf = dict(p), before
        with torch.no_grad():
            outs = []
            for i in range(k):
                if again: outs.append(hs[i])
                else: outs.append(run_(nets[i], l, hs[i]).cpu()); hs[i] = None
            if again: Y = torch.cat([outs[i][:, o] for i, o in enumerate(own)], 1).to(DEV)
            elif l == 8: Y = torch.stack(outs).mean(0).to(DEV); before = hf
            else:
                O = torch.cat([o.reshape(-1, D) for o in outs], 1); a, c = group(O, D, gen); A = avg(a, D).float(); Y = torch.cat([o.to(DEV) @ A.T for o in O.split(20000)])
                if l: S = (hf[:, 0] if l == 7 else hf).reshape(-1, D); C = sum(((y ** 2).sum(0)[:, None] + (s ** 2).sum(0)[None] - 2 * y.T @ s).double() for y, s in zip(Y.split(20000), S.split(20000))).clamp(min=0).sqrt(); r, col = linear_sum_assignment(C.cpu().numpy()); Y = Y[:, torch.as_tensor(np.argsort(col), device=DEV)]
                Y = Y.view(outs[0].shape); del O
        hs = outs; ks = ["emb.W", "emb.b", "cls", "pos"] if l == 0 else ["nf.g", "nf.o", "head.W", "head.b"] if l == 8 else [a for a in p if a.startswith(f"{l - 1}.")]
        for a in ks:
            if a.startswith(("emb", "nf", "head")) or ".n1." in a or ".n2." in a: p[a] = fresh[a].clone()        # their "reset": only the parts PyTorch can reset at the top of a level; the rest starts from network 1
            p[a] = p[a].detach().clone().requires_grad_(True)
        opt = torch.optim.AdamW([p[a] for a in ks], lr=1e-3, weight_decay=1e-4, fused=True); o = torch.randperm(n, device=DEV, generator=gen); tr, va = o[:int(.8 * n)], o[int(.8 * n):]; best, wait = math.inf, 15
        for ep in range(rounds):
            for j in tr[torch.randperm(len(tr), device=DEV, generator=gen)].split(32): loss = F.mse_loss(level(p, l, hf[j]), Y[j]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            with torch.no_grad(): v = float(sum(F.mse_loss(level(p, l, hf[j]), Y[j]) for j in va.split(200)))
            if v >= best:
                wait -= 1
                if wait == 0: break
            else: best, wait = v, 15
        for a in ks: p[a] = p[a].detach()
        with torch.no_grad(): hf = run_(p, l, hf)
        if say: print(f"  level {l}: {ep + 1} rounds, miss {v / len(va.split(200)) / float(Y.var()):.3f} of the targets' spread, {time.time() - t0:.0f}s", flush=True)
    return (first, p) if own else p
if __name__ == "__main__":
    seed, k, how = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; X, y, part = pictures(seed); nets = [torch.load(ROOT / f"runs/vit_{seed}_{k}_{w}.pt", map_location=DEV) for w in range(k)]; own = owned(k)[0].to(DEV); g = torch.Generator(DEV).manual_seed(31)
    x = X[part == 1] if how == "mixed" else X[torch.cat([(q := ((part == 0) & (y == c)).nonzero()[:, 0])[torch.randperm(len(q), device=DEV, generator=g)[:5000 // len(own)]] for c in own])]; xs, ys = X[part == 2], y[part == 2]; right = lambda z: "not scored, fresh set" if not len(xs) else round(float((z.argmax(1) == ys).float().mean()) * 100, 1)
    FEW = int(os.environ.get("FEW", 0)); SRC = os.environ.get("SRC", ""); x = cifar(10)[0] if SRC == "cifar10" else x; x = x[torch.randperm(len(x), generator=torch.Generator("cpu").manual_seed(9)).to(DEV)[:FEW]] if FEW else x; how += SRC; how += f"_few{FEW}" if FEW else ""
    S_ = int(os.environ.get("JOIN_SMALL", 0)); x = x[torch.randperm(len(x), device=DEV, generator=g)[:S_]] if S_ else x; xs, ys = (xs[:S_], ys[:S_]) if S_ else (xs, ys)      # quick test of the code only
    p, p2 = fuse(nets, x, 500 + seed, rounds=2 if S_ else 1000 if FEW else 100, own=owned(k)); torch.save({a: v.cpu() for a, v in p2.items()}, ROOT / f"runs/vitkf_{seed}_{k}_{how}_own.pt"); torch.save({a: v.cpu() for a, v in p.items()}, ROOT / f"runs/vitkf_{seed}_{k}_{how}.pt"); print(f"set {seed}, {k} networks, KF-Gradient without labels, joined on {how} pictures: nobody says {right(run(p, xs)[0])} | the same with the last level taught by own scores as they are: {right(run(p2, xs)[0])} | all networks together {right(sum(run(q, xs)[0] for q in nets))}", flush=True)
