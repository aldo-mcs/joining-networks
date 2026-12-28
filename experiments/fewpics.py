"""The joined network made from only n unlabeled pictures (frozen settings). Practice set 1. fewpics.py n [n ...]"""
from vitsq import *; from core import Pile; torch.set_grad_enabled(False); t0 = time.time(); seed, k, share, d, mix = 1, 4, float(os.environ.get('SHARE', .19)), int(os.environ.get('DIRS', 256)), .3; SRC = os.environ.get('SRC', 'pile'); X, y, part = pictures(seed); own = owned(k); P, H, yh = X[part == 1], X[part == 2], y[part == 2]; del X, y; g = torch.Generator("cpu").manual_seed(int(os.environ.get("DRAW", 9))); P = P[torch.randperm(len(P), generator=g).to(DEV)]
if SRC == 'cifar10': P = cifar(10)[0]; P = P[torch.randperm(len(P), generator=torch.Generator('cpu').manual_seed(int(os.environ.get('DRAW', 9)))).to(DEV)[:5000]]
if SRC == 'noise': P = torch.randint(0, 256, (max(1000, max(map(int, sys.argv[1:]))), 3, 32, 32), generator=torch.Generator('cpu').manual_seed(int(os.environ.get('DRAW', 9))), dtype=torch.uint8).to(DEV)
size = work = 0
nets = [fold(torch.load(ROOT / f"runs/vit_{seed}_{k}_{w}.pt", map_location=DEV), own[w].to(DEV), True) for w in range(k)]; acc = lambda S: round(float((S.argmax(1) == yh).float().mean()) * 100, 1)
for n in map(int, sys.argv[1:]):
    r = []; told = []; t1 = time.time()
    for w, N in enumerate(nets):
        R = study(N, P[:min(n, 2000)]); Q = squeeze(N, R, P[:n], d, share, mix, True); st, mu = cost(d, *Q['pl'], len(own[w])); size, work = (0, 0) if w == 0 else (size, work); size += st / NORMAL[0]; work += mu / NORMAL[1]; r.append((small(Q, P[:n], feat=True), small(Q, H, feat=True))); m = torch.isin(yh, own[w].to(DEV)); told.append(round(float((own[w].to(DEV)[r[-1][1][m, :len(own[w])].argmax(1)] == yh[m]).float().mean()) * 100, 1))
    c = len(own[0]); A, B = [torch.cat([a[i][:, :c] for a in r], 1) for i in (0, 1)]; L, LH = [torch.cat([a[i][:, c:] for a in r], 1) for i in (0, 1)]; print(f"{n} pictures ({SRC}), size {size:.3f} work {work:.3f}: joined, own scores as they are {acc(B)} | with grouping {acc(Pile(L, LH).mix(A.softmax(1), B.softmax(1), tau=10., dim=128)[1]) if n >= 100 else 'not possible'} | own categories, per network {told} | {time.time() - t0:.0f}s", flush=True)
