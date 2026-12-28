"""Stop line 1 of the second text try (rule of 26 Dec): how good are plain word counts with 5,000 TRUE labels, on the same piece of text the networks see? Above 90: stop. textraw.py seed"""
import sys, time; from pathlib import Path; import numpy as np, scipy.sparse as sp, torch, torch.nn.functional as F; from core import Pile; ROOT = Path(__file__).resolve().parent.parent; seed = int(sys.argv[1]); assert seed < 10; t0 = time.time(); torch.set_num_threads(4)
d = torch.load(ROOT / "data/cache_dbpedia.pt"); W = torch.load(ROOT / "data/cache_dbpedia_words.pt"); y = d["y"]; order = np.random.default_rng(9000 + seed).permutation(len(y)); a, b = order[:5000], order[5000:10000]; ya, yb = y[a], y[b]; X = d["X"].numpy(); C = 219
docs = {"words": lambda i: W[i].split(), "words and word pairs": lambda i: (lambda w: w + [p + " " + q for p, q in zip(w, w[1:])])(W[i].split()), "word pieces and pairs": lambda i: (lambda w: w + [p * 5000 + q for p, q in zip(w, w[1:])])([int(v) for v in X[i] if v])}
print(f"text set {seed}: {len(set(ya.tolist()))} of 219 categories appear among the 5,000 labelled texts, most common category {float((yb == ya.mode().values).float().mean()) * 100:.1f}%", flush=True); best = 0
for nm, f in ([(k_, v_) for k_, v_ in docs.items() if k_ == sys.argv[2]] if len(sys.argv) > 2 else docs.items()):
    vocab, rows = {}, []
    for i in np.concatenate([a, b]):
        c = {}
        for w in f(i): j = vocab.setdefault(w, len(vocab)); c[j] = c.get(j, 0) + 1
        rows.append(c)
    M = sp.csr_matrix((np.concatenate([1 + np.log(np.fromiter(c.values(), float)) for c in rows]), np.concatenate([np.fromiter(c.keys(), int) for c in rows]), np.cumsum([0] + [len(c) for c in rows])), shape=(10000, len(vocab))); idf = np.log((1 + 10000) / (1 + np.asarray((M > 0).sum(0)).ravel())) + 1; M = M @ sp.diags(idf); M = sp.diags(1 / np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel())) @ M; Ma, Mb = M[:5000], M[5000:]
    K, KH = torch.tensor((Ma @ Ma.T).toarray()), torch.tensor((Mb @ Ma.T).toarray()); e, U = torch.linalg.eigh(K); ok = e > e[-1] * 1e-9; e, U = e[ok], U[:, ok]; A, B = U * e.sqrt(), KH @ U / e.sqrt(); q = Pile(A.float(), B.float()); r = q.ridge(F.one_hot(ya, C).double())[1]; s1 = float((r.argmax(1) == yb).float().mean()) * 100
    A, B = A.float(), B.float(); g = torch.arange(5000) % 5 == 0; res = {}
    def fit(Xt, yt, l2, steps=60):
        w = torch.zeros(Xt.shape[1], C, requires_grad=True); o = torch.zeros(C, requires_grad=True); opt = torch.optim.LBFGS([w, o], max_iter=steps, history_size=8, line_search_fn="strong_wolfe")
        def go(): opt.zero_grad(); L = F.cross_entropy(Xt @ w + o, yt) + l2 * w.pow(2).sum(); L.backward(); return L
        opt.step(go); return w.detach(), o.detach()
    for l2 in (1e-7, 1e-6, 1e-5): w, o = fit(A[~g], ya[~g], l2); res[l2] = float(((A[g] @ w + o).argmax(1) == ya[g]).float().mean())
    l2 = max(res, key=res.get); w, o = fit(A, ya, l2); s2 = float(((B @ w + o).argmax(1) == yb).float().mean()) * 100; best = max(best, s1, s2); print(f"text set {seed} | {nm:22s} {len(vocab)} counts | least squares {s1:.1f} | softmax regression {s2:.1f} (strength {l2:g}) | {time.time() - t0:.0f}s", flush=True)
print(f"RESULT text set {seed}: best plain word-count reader {best:.1f}, stop line 90 -> {'STOP' if best > 90 else 'go on'}")
