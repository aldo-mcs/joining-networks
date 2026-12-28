"""Label-free ways to decide which network should answer. Everything is worked out on the mixed, untagged pile, then applied to held-out inputs.
usage: methods.py text|pics k seed [seed ...]"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
from lib import *
from own import signals
lse = lambda z: z.logsumexp(-1, keepdim=True)

def balance(L, n=300):                               # category offsets that make the average guess over the pile even across categories (assumes an even pile)
    e = torch.zeros(L.shape[1], device=L.device)
    for _ in range(n): e = e + math.log(1 / L.shape[1]) - (L + e).log_softmax(1).logsumexp(0) + math.log(len(L))
    return e

def whiten(X, Q, dim):                               # PACIL steps: centre, top directions, within-group whitening with OAS shrinkage, unit length
    mu = X.mean(0); _, _, V = torch.linalg.svd((X - mu).double(), full_matrices=False); V = V[:min(dim, len(V))].T; T = (X - mu).double() @ V
    M = (Q.T.double() @ T) / Q.sum(0).double()[:, None]; n, p = T.shape; S = (T.T @ T - (M.T * Q.sum(0).double()) @ M) / n
    t1, t2 = S.trace(), (S * S).sum(); r = min(1.0, float(((1 - 2 / p) * t2 + t1 ** 2) / ((n + 1 - 2 / p) * (t2 - t1 ** 2 / p)))); S = (1 - r) * S + r * t1 / p * torch.eye(p, device=DEV, dtype=S.dtype)
    Lc = torch.linalg.cholesky(S); return lambda Y: F.normalize(torch.linalg.solve_triangular(Lc, ((Y - mu).double() @ V).T, upper=False).T, dim=1)

def vmf(X, P, tau=4.0, dim=128, passes=2):           # PACIL's mixture: fixed starting guess P, group directions re-estimated
    Q = P.clone()
    for _ in range(passes):
        w = whiten(X, Q, dim); T = w(X); d = T.shape[1]
        for _ in range(21):
            R = Q.T.double() @ T; M = F.normalize(R, dim=1); rb = R.norm(dim=1).sum() / len(X); kap = rb * (d - rb ** 2) / (1 - rb ** 2)
            Q = (P.clamp(min=1e-12).log().double() + kap * T @ M.T / tau).softmax(1).float()
    return Q, lambda P2, X2: (P2.clamp(min=1e-12).log().double() + kap * w(X2) @ M.T / tau).softmax(1).float()

def coords(A, B):                                    # same distances and directions with at most as many numbers as there are pile inputs
    mu = A.mean(0); A, B = (A - mu).double(), (B - mu).double()
    if A.shape[1] <= len(A): return A, B
    e, U = torch.linalg.eigh(A @ A.T); q = e > e[-1] * 1e-10; U = U[:, q] / e[q].sqrt(); return A @ (A.T @ U), B @ (A.T @ U)

class Loo:                                           # ridge from signals to guesses, through the inputs-by-inputs table, with exact leave-one-out answers
    def __init__(s, X):
        s.mu = X.mean(0); s.X = (X - s.mu).double(); s.K = s.X @ s.X.T; s.sc = s.K.diagonal().mean(); s.e, s.U = torch.linalg.eigh(s.K.cpu()); s.e, s.U = s.e.to(DEV).clamp(min=0), s.U.to(DEV)
    def fit(s, Q, lams=(1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1, 3)):
        Q = Q.double(); s.m = Q.mean(0); best = None
        for l in lams:
            g = s.e / (s.e + l * s.sc); h = (s.U ** 2 @ g + 1 / len(Q)).clamp(max=0.999)[:, None]; R = s.U @ (g[:, None] * (s.U.T @ (Q - s.m))) + s.m; loo = (R - h * Q) / (1 - h); err = float(((loo - Q) ** 2).mean())
            if best is None or err < best[0]: best = (err, l, loo)
        s.err, s.l, loo = best; s.a = s.U @ ((s.U.T @ (Q - s.m)) / (s.e + s.l * s.sc)[:, None]); return loo.float()
    def __call__(s, X): return (((X - s.mu).double() @ s.X.T) @ s.a + s.m).float()

def run(kind, seed, k, extra=None):
    d = signals(kind, seed, k); nC, m = d["nC"], d["nC"] // k; y = d["yH"]; r = {}; acc = lambda S: round(float((S.argmax(1) == y).float().mean()) * 100, 1)
    ZP, ZH = d["ZP"], d["ZH"]; B = lambda Z: Z.view(len(Z), k, m); soft = lambda Z: B(Z).softmax(2)
    r["raw"] = acc(ZH); r["each network's softmax"] = acc(soft(ZH).flatten(1))
    ent = lambda Z: -(soft(Z) * B(Z).log_softmax(2)).sum(2) / math.log(m); r["MUKI (least uncertain network)"] = acc((soft(ZH) + 9 * F.one_hot(ent(ZH).argmin(1), k)[:, :, None]).flatten(1))
    mu, sd = ZP.mean(0), ZP.std(0); r["each score standardized on the pile"] = acc((ZH - mu) / sd)
    e = balance(ZP); r["balanced offsets"] = acc(ZH + e); lp = lambda Z: B(Z).log_softmax(2).flatten(1); e1 = balance(lp(ZP)); r["balanced offsets on softmax"] = acc(lp(ZH) + e1)
    Zs, Zt = (ZP - mu) / sd, (ZH - mu) / sd; e2 = balance(Zs); PP, PH = (Zs + e2).softmax(1), (Zt + e2).softmax(1); r["standardized + balanced"] = acc(PH)
    for nm, a, b in (("signals", *coords(d["FP"], d["FH"])), ("raw input", *coords(d["XP"], d["XH"])), ("scores only", *coords(Zs, Zt))):
        Q, app = vmf(a, PP); r[f"PACIL mixture on {nm}"] = acc(app(PH, b)); R = Loo(a); R.fit(Q); r[f"PACIL then ridge on {nm}"] = acc(R(b))
        R = Loo(a); Q = PP                            # mine: every input's guess is re-judged only by the OTHER inputs, then rebalanced; repeat
        for _ in range(15):
            S = R.fit(Q); s = S.std(); S = PP.clamp(min=1e-9).log() + 2 * S / s; ee = balance(S); Q = 0.5 * Q + 0.5 * (S + ee).softmax(1)
        r[f"mine: judged by the others, {nm}"] = acc(PH.clamp(min=1e-9).log() + 2 * R(b) / s + ee); r[f"mine, ridge alone, {nm}"] = acc(R(b))
        R.fit(F.one_hot(d["yP"], nC).float()); r[f"CEILING true labels on the pile, {nm}"] = acc(R(b))
    if extra: extra(d, r, acc, PP, PH, Zs, Zt)
    return r
if __name__ == "__main__":
    kind, k, seeds = sys.argv[1], int(sys.argv[2]), list(map(int, sys.argv[3:])); T = [run(kind, s, k) for s in seeds]
    print(kind, "k", k, "seeds", seeds); [print(f"{n:52s} {sum(t[n] for t in T) / len(T):5.1f}   {[t[n] for t in T]}") for n in T[0]]
