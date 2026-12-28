"""The extra-looks file of one set: the same join, shrunk further (share .12, 176 directions), with its grouping table and the cut-off for close calls. Frozen recipe of 25 Dec 20:2x. Never sees a label, takes no training step, scores nothing.
lookjoin.py seed k [reuse]      reuse: take the shrunk networks vitpack.py already made (practice sets only)"""
from vitsq import *; from core import Pile; from bare import count, looks, close; torch.set_grad_enabled(False); t0 = time.time(); seed, k = int(sys.argv[1]), int(sys.argv[2]); share, d, mix, DIM, TAU, AIM = .12, 176, .3, 128, 10., .98
X, _, part = pictures(seed); del _; P = X[part == 1]; del X; g = torch.Generator(DEV).manual_seed(9); fit = P[torch.randperm(len(P), device=DEV, generator=g)]; own = owned(k); reuse = "reuse" in sys.argv; assert not (reuse and seed >= 10); old = torch.load(ROOT / f"runs/vitsmall_{seed}_{k}_s{share}_{d}_{mix}_raw.pt", map_location=DEV) if reuse else None; nets, S = [], [([], []) for _ in looks]
for w in range(k):
    if reuse: Q = old[w]
    else: N = fold(torch.load(ROOT / f"runs/vit_{seed}_{k}_{w}.pt", map_location=DEV), own[w].to(DEV), True); R = study(N, fit[:2000]); Q = squeeze(N, R, fit, d, share, mix, True); del N, R
    for t, l in enumerate(looks): a = small(Q, l(P), feat=True); c = len(own[w]); S[t][0].append(a[:, :c].cpu()); S[t][1].append(a[:, c:].cpu())
    nets.append({n: v for n, v in Q.items() if n != "pl"}); print(f"network {w} shrunk and shown six looks, {time.time() - t0:.0f}s", flush=True); torch.cuda.empty_cache() if DEV == "cuda" else None
S = [tuple(torch.cat(v, 1).float() for v in s) for s in S]; n = len(P)
def table(i): q = Pile(S[0][1][i], S[0][1][i][:2]); q.mix(S[0][0][i].softmax(1), S[0][0][i][:2].softmax(1), tau=TAU, dim=DIM); return q.table
def read(t, z, l): W, c, C = t; return (z.double().log_softmax(1) + F.normalize(l.double() @ W - c, dim=1) @ C).log_softmax(1)
J = dict(nets=nets, table=tuple(t.float().to(DEV) for t in table(torch.arange(n)))); size, one = count(J, P); part5 = torch.randperm(n, generator=torch.Generator().manual_seed(5)) % 5; cross = torch.zeros(6, n, 100, dtype=torch.double)
for f in range(5): tf, b = table(part5 != f), part5 == f; cross[:, b] = torch.stack([read(tf, z[b], l[b]) for z, l in S])
lo, hi = 0., 1.
for _ in range(40): th = (lo + hi) / 2; lo, hi = (th, hi) if float(close(cross, th).float().mean()) * one <= AIM else (lo, th)
J["cut"], J["one"] = lo, one; assert size <= 1 and one <= 1; move = lambda o: o.cpu() if torch.is_tensor(o) else {a: move(v) for a, v in o.items()} if isinstance(o, dict) else type(o)(move(v) for v in o) if isinstance(o, (list, tuple)) else o; torch.save(move(J), ROOT / f"runs/joinedlooks_{seed}_{k}.pt"); print(f"saved joinedlooks_{seed}_{k}.pt: {size:.4f} of one normal network's numbers, {one:.4f} of its multiplications for ONE look, extra looks while the gap is under {lo:.4f}, average on the pile {float(close(cross, lo).float().mean()) * one:.3f}, {time.time() - t0:.0f}s", flush=True)
