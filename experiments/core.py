"""One decomposition of the pile, reused by every method. Same maths as methods.py, much faster. Everything here is label-free unless its name says CEILING."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
from lib import *
from methods import balance

class Pile:
    def __init__(s, A, B):                           # A: pile inputs x signals, B: held-out inputs x signals
        s.mu = A.mean(0); A, B = (A - s.mu).double(), (B - s.mu).double(); n, D = A.shape
        if D < n: e, V = torch.linalg.eigh(A.T @ A); q = e > e[-1] * 1e-10; s.V, e = V[:, q].flip(1), e[q].flip(0); s.T = A @ s.V; s.U = s.T / e.sqrt()
        else: e, U = torch.linalg.eigh(A @ A.T); q = e > e[-1] * 1e-10; s.U, e = U[:, q].flip(1), e[q].flip(0); s.V = A.T @ (s.U / e.sqrt()); s.T = s.U * e.sqrt()
        s.e, s.H, s.n, s.sc = e, B @ s.V, n, e.sum() / n
    def ridge(s, Q, w=None, lams=(1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1, 3)):   # every pile input is judged by a solve that left it out; strength picked by that error
        Q = Q.double(); m = Q.mean(0); UQ = s.U.T @ (Q - m); best = None
        for l in lams:
            g = s.e / (s.e + l * s.sc); h = (s.U ** 2 @ g + 1 / s.n).clamp(max=0.999)[:, None]; R = s.U @ (g[:, None] * UQ) + m; loo = (R - h * Q) / (1 - h); err = float(((loo - Q) ** 2).mean())
            if best is None or err < best[0]: best = (err, l, loo)
        err, l, loo = best; a = UQ * (s.e.sqrt() / (s.e + l * s.sc))[:, None]; s.weights = (a, m, l); return loo, s.H @ a + m
    def mix(s, P, PH, tau=4.0, dim=128, passes=2):   # PACIL's mixture on whitened signals
        Q = P.double().clone(); T0, H0 = s.T[:, :dim], s.H[:, :dim]; n, p = T0.shape; lP, lH = P.double().clamp(min=1e-12).log(), PH.double().clamp(min=1e-12).log()
        for _ in range(passes):
            c = Q.sum(0); M = (Q.T @ T0) / c[:, None]; S = (T0.T @ T0 - (M.T * c) @ M) / n; t1, t2 = S.trace(), (S * S).sum()
            r = min(1.0, float(((1 - 2 / p) * t2 + t1 ** 2) / ((n + 1 - 2 / p) * (t2 - t1 ** 2 / p)))); S = (1 - r) * S + r * t1 / p * torch.eye(p, device=T0.device, dtype=S.dtype); Lc = torch.linalg.cholesky(S)
            w = lambda Y: F.normalize(torch.linalg.solve_triangular(Lc, Y.T, upper=False).T, dim=1); T = w(T0)
            for _ in range(21): R = Q.T @ T; M = F.normalize(R, dim=1); rb = R.norm(dim=1).sum() / n; kap = rb * (p - rb ** 2) / (1 - rb ** 2); Q = (lP + kap * T @ M.T / tau).softmax(1)
        W = s.V[:, :dim] @ torch.linalg.solve_triangular(Lc, torch.eye(p, device=T0.device, dtype=S.dtype), upper=False).T; s.table = (W, s.mu.double() @ W, M.T * kap / tau)      # the same reading as bare tables, for the joined file
        return Q, (lH + kap * w(H0) @ M.T / tau).softmax(1)

def start(ZP, ZH, even=True):                        # each score standardized on the pile, then offsets that even out the categories
    m, s = ZP.mean(0), ZP.std(0); a, b = (ZP - m) / s, (ZH - m) / s; e = balance(a) if even else 0; return (a + e).softmax(1), (b + e).softmax(1)

def mine(P, PP, PH, rounds=3):                       # mixture, then every guess re-judged by the other inputs, rebalanced, and again
    Q, _ = P.mix(PP, PH)
    for _ in range(rounds):
        loo, H = P.ridge(Q); s = loo.std(); L = PP.double().clamp(min=1e-9).log() + 2 * loo / s; ee = balance(L); Q, QH = P.mix((L + ee).softmax(1), (PH.double().clamp(min=1e-9).log() + 2 * H / s + ee).softmax(1))
    return Q, QH

def both(F1, X1, F2, X2): g = (F1.shape[1] / X1.shape[1]) ** 0.5; a, b = F1.std(), X1.std() / g; return torch.cat([F1 / a, X1 / b], 1), torch.cat([F2 / a, X2 / b], 1)

def table(d, use=None, sets=("signals", "raw input", "both")):
    y, nC = d["yH"], d["nC"]; n = use or len(d["yP"]); acc = lambda S: round(float((S.argmax(1) == y).float().mean()) * 100, 1); r = {}
    FP, ZP, XP, yP = d["FP"][:n], d["ZP"][:n], d["XP"][:n], d["yP"][:n]; PP, PH = start(ZP, d["ZH"]); r["raw"] = acc(d["ZH"]); r["standardized + balanced"] = acc(PH)
    for nm in sets:
        a, b = (FP, d["FH"]) if nm == "signals" else (XP, d["XH"]) if nm == "raw input" else both(FP, XP, d["FH"], d["XH"]); P = Pile(a, b)
        Q, QH = P.mix(PP, PH); r[f"PACIL mixture, {nm}"] = acc(QH); r[f"PACIL ridge, {nm}"] = acc(P.ridge(Q)[1]); Q, QH = mine(P, PP, PH); r[f"mine, {nm}"] = acc(QH); r[f"mine ridge, {nm}"] = acc(P.ridge(Q)[1])
        r[f"CEILING labels on the pile, {nm}"] = acc(P.ridge(F.one_hot(yP, nC))[1])
    return r
