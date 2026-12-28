"""Shared pieces for the where-it-breaks test. No labels and no gradient steps in any joining code."""
import math, os, pickle, re, tarfile, zlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DEV = os.environ.get("JOIN_DEV", "cuda")  # small table work can run on the processor
if "cuda" in str(DEV): torch.cuda.set_per_process_memory_fraction(float(__import__("os").environ.get("JOIN_CAP", "0.85")))      # ask for no more than this share of the card: running out is an error, not a spill that can hang the driver
VGG11 = [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"]


# ---------- networks: a spec (list of layers) plus lists of weights ----------
def spec_vgg():
    out = []
    for c in VGG11:
        if c == "M":
            out[-1]["pool"] = True
        else:
            out.append(dict(kind="conv", pool=False))
    return out + [dict(kind="lin", pool=False)]


def spec_mlp(h=3):
    return [dict(kind="lin", pool=False) for _ in range(h + 1)]


def widths_vgg():
    return [c for c in VGG11 if c != "M"]


def init_net(spec, d_in, widths, n_out, gen):
    W, b, d = [], [], d_in
    for s, w in zip(spec, list(widths) + [n_out]):
        shape = (w, d, 3, 3) if s["kind"] == "conv" else (w, d)
        fan = d * (9 if s["kind"] == "conv" else 1)
        W.append(torch.randn(shape, generator=gen, device=DEV) * math.sqrt(2 / fan))
        b.append(torch.zeros(w, device=DEV))
        d = w
    W[-1] *= 0.5
    return dict(W=W, b=b)


def aff(s, x, W, b):
    return F.conv2d(x, W, b, padding=1) if s["kind"] == "conv" else F.linear(x.flatten(1), W, b)


def act(s, z):
    z = F.relu(z)
    return F.max_pool2d(z, 2) if s["pool"] else z


def forward(spec, net, x, upto=None):
    """Logits, or the input to layer `upto`."""
    L = len(spec)
    for l in range(L):
        if l == upto:
            return x
        z = aff(spec[l], x, net["W"][l], net["b"][l])
        x = z if l == L - 1 else act(spec[l], z)
    return x


def count(spec, net, hw=32):
    """(weights and offsets, multiplications for one input). Every arm uses this."""
    st = mu = 0
    for s, W, b in zip(spec, net["W"], net["b"]):
        st += W.numel() + b.numel()
        mu += W.numel() * (hw * hw if s["kind"] == "conv" else 1)
        if s["pool"]:
            hw //= 2
    return st, mu


# ---------- data ----------
def _unpickle(p):
    with open(p, "rb") as f:
        return pickle.load(f, encoding="bytes")


def cifar(which):
    """Training pictures only. The test files are never opened here."""
    if which == 10:
        d = ROOT / "data/cifar-10-batches-py"
        bs = [_unpickle(d / f"data_batch_{i}") for i in range(1, 6)]
        x = np.concatenate([b[b"data"] for b in bs]); y = np.concatenate([b[b"labels"] for b in bs])
    else:
        t = _unpickle(ROOT / "data/cifar-100-python/train")
        x = t[b"data"]; y = np.array(t[b"fine_labels"])
    return torch.from_numpy(x.reshape(-1, 3, 32, 32).copy()).to(DEV), torch.from_numpy(y).long().to(DEV)


MEAN = torch.tensor([0.4914, 0.4822, 0.4465], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.247, 0.243, 0.261], device=DEV).view(1, 3, 1, 1)


def norm(x):
    return (x.float() / 255 - MEAN) / STD


BINS, DIM, PROJ_SEED = 2 ** 18, 512, 20261224


def hashed(texts):
    import scipy.sparse as sp
    r, c, v = [], [], []
    for i, t in enumerate(texts):
        cnt = {}
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            h = zlib.crc32(w.encode()) % BINS
            cnt[h] = cnt.get(h, 0) + 1
        if cnt:
            vals = np.log1p(np.fromiter(cnt.values(), float)); vals /= np.linalg.norm(vals)
            r += [i] * len(cnt); c += list(cnt); v += list(vals)
    m = sp.csr_matrix((np.array(v, np.float32), (r, c)), shape=(len(texts), BINS))
    P = np.random.default_rng(PROJ_SEED).standard_normal((BINS, DIM), dtype=np.float32)
    return torch.from_numpy(np.asarray(m @ P, np.float32)).to(DEV)  # each input has unit variance per number


def news():
    f = ROOT / "data/cache_news.pt"
    if not f.exists():
        texts, y, names = [], [], []
        with tarfile.open(ROOT / "data/20news/20news-bydate.tar.gz") as t:
            for m in t:
                p = m.name.split("/")
                if m.isfile() and p[0] == "20news-bydate-train":
                    s = t.extractfile(m).read().decode("latin-1")
                    texts.append(s.split("\n\n", 1)[-1])  # drop the header block
                    if p[1] not in names: names.append(p[1])
                    y.append(names.index(p[1]))
        torch.save((hashed(texts).cpu(), torch.tensor(y)), f)
    x, y = torch.load(f)
    return x.to(DEV), y.to(DEV)


def agnews(n=20000):
    f = ROOT / "data/cache_ag.pt"
    if not f.exists():
        import pyarrow.parquet as pq
        t = pq.read_table(ROOT / "data/agnews/train.parquet")["text"].to_pylist()
        idx = np.random.default_rng(1).permutation(len(t))[:n]
        torch.save(hashed([t[i] for i in idx]).cpu(), f)
    return torch.load(f).to(DEV)


# ---------- training the originals (once, then frozen) ----------
def augment(x, gen):
    n = len(x)
    f = torch.rand(n, device=DEV, generator=gen) < 0.5
    x = torch.where(f.view(-1, 1, 1, 1), x.flip(3), x)
    p = F.pad(x, (4, 4, 4, 4))
    ox = torch.randint(0, 9, (n,), device=DEV, generator=gen); oy = torch.randint(0, 9, (n,), device=DEV, generator=gen)
    r = torch.arange(32, device=DEV)
    x = p[torch.arange(n, device=DEV).view(-1, 1, 1, 1), torch.arange(3, device=DEV).view(1, 3, 1, 1),
          (oy.view(-1, 1) + r).view(n, 1, 32, 1), (ox.view(-1, 1) + r).view(n, 1, 1, 32)]
    g = 1 + 0.4 * (torch.rand(n, 1, 1, 1, device=DEV, generator=gen) - 0.5)
    o = 0.4 * (torch.rand(n, 3, 1, 1, device=DEV, generator=gen) - 0.5)
    return x * g + o


def cutmix(x, y, n_out, gen, smooth):
    t = F.one_hot(y, n_out).float() * (1 - smooth) + smooth / n_out
    lam = float(torch.rand((), device=DEV, generator=gen))
    h = w = int(32 * math.sqrt(1 - lam)); cy, cx = torch.randint(0, 32, (2,), device=DEV, generator=gen).tolist()
    y0, y1, x0, x1 = max(cy - h // 2, 0), min(cy + h // 2, 32), max(cx - w // 2, 0), min(cx + w // 2, 32)
    p = torch.randperm(len(x), device=DEV, generator=gen)
    x = x.clone(); x[:, :, y0:y1, x0:x1] = x[p][:, :, y0:y1, x0:x1]
    a = 1 - (y1 - y0) * (x1 - x0) / 1024
    return x, a * t + (1 - a) * t[p]


def train(spec, d_in, widths, n_out, x, y, seed, epochs, lr=1e-3, wd=5e-4, bs=128, pictures=True, drop=0.0, smooth=0.1, mix=True):
    gen = torch.Generator(DEV).manual_seed(seed)
    net = init_net(spec, d_in, widths, n_out, gen)
    ps = net["W"] + net["b"]
    for p in ps: p.requires_grad_(True)
    opt = torch.optim.AdamW([dict(params=net["W"], weight_decay=wd), dict(params=net["b"], weight_decay=0)], lr=lr, fused=True)
    n = len(x); steps = epochs * (n // bs); warm = 5 * (n // bs) if pictures else n // bs
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(i / steps, 1))) + 0.01))
    L = len(spec); scaler = torch.amp.GradScaler("cuda", enabled=pictures)
    if pictures:
        for l in range(L - 1): net["W"][l].data = net["W"][l].data.to(memory_format=torch.channels_last)
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV, generator=gen)
        for i in range(n // bs):
            j = perm[i * bs:(i + 1) * bs]; xb, yb = x[j], y[j]
            with torch.autocast("cuda", dtype=torch.float16, enabled=pictures):
                if pictures:
                    xb = augment(norm(xb), gen).to(memory_format=torch.channels_last)
                    t = F.one_hot(yb, n_out).float() * (1 - smooth) + smooth / n_out
                    if mix and ep >= 5 and ep < epochs * 0.9: xb, t = cutmix(xb, yb, n_out, gen, smooth)
                else:
                    t = F.one_hot(yb, n_out).float() * (1 - smooth) + smooth / n_out
                h = xb
                for l in range(L):
                    z = aff(spec[l], h, net["W"][l], net["b"][l])
                    if l < L - 1:
                        h = act(spec[l], z)
                        if drop: h = F.dropout(h, drop)
                loss = -(t * F.log_softmax(z.float(), 1)).sum(1).mean()
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(ps, 5.0)
            scaler.step(opt); scaler.update(); sch.step()
    return dict(W=[p.detach().contiguous(memory_format=torch.contiguous_format) for p in net["W"]], b=[p.detach() for p in net["b"]])


# ---------- least squares, summed batch by batch ----------
def batches(X, bs=250):
    for i in range(0, len(X), bs):
        yield X[i:i + bs]


def design(s, x):
    X = F.unfold(x, 3, padding=1).transpose(1, 2).reshape(-1, x.shape[1] * 9) if s["kind"] == "conv" else x.flatten(1)
    return torch.cat([X, X.new_ones(len(X), 1)], 1)


def chan(z):
    return z.permute(0, 2, 3, 1).reshape(-1, z.shape[1]) if z.dim() == 4 else z


class Sums:
    """X'X, X'T and T'T, kept apart for a 90% fitting part and a 10% checking part of the unlabeled inputs."""
    def __init__(self): self.p = [None, None]

    def add(self, X, T, part):
        G, C, t = (X.T @ X).double(), (X.T @ T).double(), (T.double() ** 2).sum(0)
        self.p[part] = [G, C, t] if self.p[part] is None else [a + b for a, b in zip(self.p[part], (G, C, t))]

    def total(self):
        return self.p[0] if self.p[1] is None else [a + b for a, b in zip(*self.p)]


def ridge(G, C, lam):
    D = torch.full((len(G),), float(lam), dtype=G.dtype, device=G.device); D[-1] = 0
    eps = 1e-10 * G.diagonal().mean()
    for _ in range(8):
        Lc, bad = torch.linalg.cholesky_ex(G + torch.diag(D + eps))
        if int(bad) == 0: return torch.cholesky_solve(C, Lc)
        eps *= 100
    raise RuntimeError("least squares failed")


RHOS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def pick_rho(S):
    """Ridge strength with the lowest reconstruction error on the checking part, by single-precision solves on the card."""
    (G0, C0, _), (G1, C1, _) = [[v.float() for v in q] for q in S.p]
    sc = G0.diagonal()[:-1].mean(); best = None
    for r in [r for r in RHOS if r >= 1e-4]:
        D = torch.full((len(G0),), float(r * sc), device=G0.device); D[-1] = 1e-6 * sc
        Lc, bad = torch.linalg.cholesky_ex(G0 + torch.diag(D))
        if int(bad): continue
        W = torch.cholesky_solve(C0, Lc); e = float(((W * (G1 @ W)).sum(0) - 2 * (W * C1).sum(0)).sum())
        if e == e and (best is None or e < best[0]): best = (e, r)
    return best[1]


def fit(S, lam=None):
    """Least squares, solved in double precision. Ridge strength is chosen without labels unless given."""
    G, C, _ = S.total(); d0 = G.device; big = len(G) > 600; r = lam
    if lam is None:
        if big: r = pick_rho(S)
        else:
            (G0, C0, _), (G1, C1, _) = S.p; sc = G0.diagonal()[:-1].mean(); best = None
            for r in RHOS:
                W = ridge(G0, C0, r * sc); e = float(((W * (G1 @ W)).sum(0) - 2 * (W * C1).sum(0)).sum())
                if best is None or e < best[0]: best = (e, r)
            r = best[1]
        lam = r * G.diagonal()[:-1].mean()
    if big: G, C = G.cpu(), C.cpu()  # the processor is faster at one large exact solve
    return ridge(G, C, lam).to(d0), r


# ---------- grouping units ----------
def embed(G, W):
    """Columns whose distances equal the distances between the units' outputs."""
    if len(G) > 600: G, W = G.cpu(), W.cpu()
    eps = 1e-10 * G.diagonal().mean(); I = torch.eye(len(G), dtype=G.dtype, device=G.device)
    for _ in range(8):
        Lc, bad = torch.linalg.cholesky_ex(G + eps * I)
        if int(bad) == 0: return (Lc.T @ W).float().to(DEV)
        eps *= 100
    raise RuntimeError("grouping failed")


def kmeans(E, K, gen, tries=10, iters=100):
    """k-means++ starts for all tries at once, then ordinary k-means from each. Lowest cost wins."""
    P = E.T; n = len(P); best = None
    if K >= n: return torch.arange(n, device=P.device)
    sq = (P ** 2).sum(1); j = torch.randint(n, (tries,), device=DEV, generator=gen); J = [j]
    dist = lambda j: (sq[None] + sq[j][:, None] - 2 * P[j] @ P.T).clamp(min=0)
    d = dist(j)
    for _ in range(K - 1):
        cs = d.double().cumsum(1)  # own picker: torch.multinomial can crash when rounding lands on a zero
        j = torch.searchsorted(cs, torch.rand(tries, 1, device=DEV, generator=gen, dtype=torch.double) * cs[:, -1:]).clamp(max=n - 1)[:, 0]
        J.append(j); d = torch.minimum(d, dist(j))
    for j in torch.stack(J, 1):
        C, a = P[j], None
        for _ in range(iters):
            D = torch.cdist(P, C) ** 2; m, a2 = D.min(1)
            empty = (torch.bincount(a2, minlength=K) == 0).nonzero()[:, 0]
            if len(empty): a2[m.argsort(descending=True)[:len(empty)]] = empty
            if a is not None and torch.equal(a, a2): break
            a = a2; H = F.one_hot(a, K).float(); C = (H.T @ P) / H.sum(0)[:, None].clamp(min=1)
        cost = float(((P - C[a]) ** 2).sum())
        if best is None or cost < best[0]: best = (cost, a)
    return best[1]


def hungarian(E, n):
    from scipy.optimize import linear_sum_assignment
    _, j = linear_sum_assignment(torch.cdist(E.T[:n], E.T[n:]).pow(2).cpu().numpy())
    a = torch.arange(2 * n, device=E.device); a[n + torch.as_tensor(j, device=E.device)] = torch.arange(n, device=E.device)
    return a


def groups_mean(W, a, K):
    H = F.one_hot(a, K).to(W.dtype)
    return (W @ H) / H.sum(0).clamp(min=1)


# ---------- joining and trimming ----------
def unit_scores(spec, net, X):
    """Average squared activation times the squared size of the outgoing weights."""
    out = []
    for l in range(len(spec) - 1):
        s = n = 0
        for xb in batches(X):
            a = chan(forward(spec, net, xb, upto=l + 1)); s = s + (a.double() ** 2).sum(0); n += len(a)
        W = net["W"][l + 1]
        out.append(s / n * (W.double() ** 2).transpose(0, 1).flatten(1).sum(1))
    return out


def rebuild(spec, nets, X, widths, how, gen=None, lam=None, head="cat", Xs=None):
    """One network rebuilt layer by layer from the inputs, copying the frozen `nets`.
    how: 'kf' group all units by k-means, 'hf' pair units, 'keep' keep the top units of each net."""
    L = len(spec); new = dict(W=[], b=[]); info = []
    if how == "keep": sc = [unit_scores(spec, n, X) for n in nets]
    for l in range(L):
        S = Sums(); last = l == L - 1
        if how == "keep" and not last:
            k = widths[l] // len(nets); keep = [s[l].topk(k).indices.sort().values for s in sc]
        for i, xb in enumerate(batches(X, min(250, max(1, len(X) // 8)))):
            T = []
            for m, net in enumerate(nets):
                z = chan(aff(spec[l], forward(spec, net, xb, upto=l), net["W"][l], net["b"][l]))
                T.append(z[:, keep[m]] if how == "keep" and not last else z)
            x = forward(spec, new, xb, upto=l) if l else xb
            S.add(design(spec[l], x), torch.cat(T, 1), int(lam is None and i % 8 == 7))
        W, r = fit(S, lam); info.append(r)
        if last and head == "mean": W = sum(W.chunk(len(nets), 1)) / len(nets)
        elif not last and how in ("kf", "hf"):
            E = embed(S.total()[0], W)
            a = hungarian(E, widths[l]) if how == "hf" else kmeans(E, widths[l], gen)
            W = groups_mean(W, a, widths[l])
        W = W.float(); d = W.shape[1]
        new["b"].append(W[-1].clone())
        w = W[:-1].T
        new["W"].append(w.reshape(d, -1, 3, 3).contiguous() if spec[l]["kind"] == "conv" else w.contiguous())
    new["ridge"] = info
    return new


def trim_width(spec, d_in, widths, outs, both):
    """Largest share where the trimmed networks together fit inside one normal network, in storage and work."""
    def cost(ws, o):
        W, b, d = [], [], d_in
        for s, w in zip(spec, list(ws) + [o]):
            W.append(torch.empty((w, d, 3, 3) if s["kind"] == "conv" else (w, d), device="meta")); b.append(torch.empty(w, device="meta")); d = w
        return count(spec, dict(W=W, b=b))
    B = cost(widths, sum(outs)); r = 1.0
    while True:
        w = [int(c * r) for c in widths]; c = [cost(w, o) for o in outs]
        s, m = sum(a[0] for a in c) / B[0], sum(a[1] for a in c) / B[1]
        if s <= 1 and m <= 1: return r, w, s, m
        r -= 0.001


# ---------- scoring ----------
@torch.no_grad()
def logits(spec, net, X):
    return torch.cat([forward(spec, net, xb) for xb in batches(X, 500)])


def scores(ZA, ZB, y, nA):
    """y: position in the joined list of categories, first net A's nA, then B's."""
    isA = y < nA; r = {}
    r["told"] = float(torch.where(isA, ZA.argmax(1) == y, ZB.argmax(1) + nA == y).float().mean()) * 100
    for k, f in dict(raw=lambda z: z, centred=lambda z: z - z.mean(1, keepdim=True), softmax=lambda z: z.softmax(1)).items():
        r[k] = float((torch.cat([f(ZA), f(ZB)], 1).argmax(1) == y).float().mean()) * 100
    return r
