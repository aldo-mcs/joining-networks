"""The joined network run by code that sees nothing but its bare tables and the picture. Every multiplication of two tables is counted for one picture, every stored number is counted."""
from vitdata import *; MU = [0]
def mul(a, b): MU[0] += a.shape[-2] * a.shape[-1] * b.shape[-1] * (math.prod(torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])) if a.dim() > 2 or b.dim() > 2 else 1); return a @ b
lin = lambda z, m: mul(z, m[0].T) + m[1]
def even(h, tail): MU[0] += h.numel() * 2; return h / (((h * h).sum(-1, keepdim=True) + tail) / 384 + 1e-5).sqrt()
def one(Q, x):                                           # one shrunk network: its own scores and the last signals they are read from
    d = Q["d"]; t = (x.float() / 255 - M100) / S100; b = len(x); w = torch.stack([t[:, :, r * 4:r * 4 + 4, c * 4:c * 4 + 4].permute(0, 2, 3, 1).reshape(b, -1) for r in range(8) for c in range(8)], 1); h = torch.cat([torch.zeros(b, 1, d, device=x.device), mul(w, Q["E"].T)], 1) + Q["pos"]
    for i, B in enumerate(Q["B"]):
        z = even(h, B["t1"]); a = z[:, :1] if i == 6 else z; q, ke, v = lin(a, B["q"]), lin(z, B["k"]), lin(z, B["v"]); o = torch.zeros(b, a.shape[1], v.shape[2], device=x.device)
        for n in range(12):
            if len(B["onv"][n]): A = (mul(q[..., B["onq"][n]], ke[..., B["onq"][n]].transpose(1, 2)) / 384 ** .5).softmax(-1); o[..., B["onv"][n]] = mul(A, v[..., B["onv"][n]])
        h = (h[:, :1] if i == 6 else h) + lin(o, B["o"]); f = F.gelu(lin(even(h, B["t2"]), B["up"])); f = F.gelu(lin(f, B["in"])) if "in" in B else f; h = h + lin(f, B["wr"])
    z = even(h[:, 0], Q["t"]); return lin(z, Q["H"]), z
def joined(J, x):                                        # (plain: own scores as they are, grouped: the same plus the grouping table)
    r = [one(Q, x) for Q in J["nets"]]; Z = torch.cat([a[0] for a in r], 1); W, off, C = J["table"]; g = mul(torch.cat([a[1] for a in r], 1), W) - off; g = g / g.norm(dim=1, keepdim=True).clamp(min=1e-12); return Z, Z.log_softmax(1) + mul(g, C)
flat = lambda o: [o] if torch.is_tensor(o) else [t for v in (o.values() if isinstance(o, dict) else o) for t in flat(v)] if isinstance(o, (dict, list, tuple)) else []
def count(J, x):                                         # (numbers, multiplications of one picture), as a share of one normal network. The four fields named here are all that is used
    full = 6303460; import vitsq; n = sum(t.numel() for t in flat([J["nets"], J["table"]])); singles = sum(2 * len(Q["B"]) + 1 for Q in J["nets"]); MU[0] = 0; joined(J, x[:1]); return (n + singles) / full, MU[0] / vitsq.NORMAL[1]

# ---- added 25 Dec 23:4x: extra looks on close calls (stopping rule: AdapTTA 2105.06183; average budget: MSDNet 1703.09844) and the rivals' last signals
def _move(x, a, b): return F.pad(x.float(), (2, 2, 2, 2), mode="replicate")[:, :, 2 + a:34 + a, 2 + b:34 + b].to(torch.uint8)
looks = [lambda x: x, lambda x: x.flip(3), lambda x: _move(x, 2, 2), lambda x: _move(x.flip(3), -2, -2), lambda x: _move(x, -2, -2), lambda x: _move(x.flip(3), 2, 2)]
def close(S, cut):                                       # looks wanted per picture: one more while the gap between the top two averaged answers is under the cut-off
    n = torch.ones(S.shape[1], dtype=torch.long, device=S.device); go = n > 0
    for t in range(1, len(S)): v = S[:t].mean(0).softmax(1).topk(2, 1).values; go = go & (v[:, 0] - v[:, 1] < cut); n[go] = t + 1
    return n
def guard(n, one, seed=0):                               # budget guard: pictures in one fixed random order; the average work can never pass 1.00
    out, order, left, N = torch.ones_like(n), torch.randperm(len(n), generator=torch.Generator().manual_seed(seed)).tolist(), float(len(n)), len(n); w = n.tolist()
    for i, j in enumerate(order):
        rest = (N - i - 1) * one
        if left - w[j] * one < rest - 1e-9: break
        out[j] = w[j]; left -= w[j] * one
    return out
def looked(J, x):                                        # (answers with extra looks on close calls, looks used, answers with all six looks)
    S = torch.stack([torch.cat([joined(J, l(b))[1].double().log_softmax(1) for b in x.split(250)]) for l in looks]); n = guard(close(S, J["cut"]).cpu(), J["one"]).to(x.device); return S.cumsum(0)[n - 1, torch.arange(len(x), device=x.device)].float(), n, S.sum(0).float()
def last(p, x):                                          # one normal network: its scores and the signals they are read from
    Z, L_ = [], []; L = lambda n, z: F.linear(z, p[n + ".W"][0], p[n + ".b"][0, 0]); N = lambda n, z: F.layer_norm(z, (384,), p[n + ".g"][0, 0], p[n + ".o"][0, 0]); f = lambda z: z.view(len(z), -1, 12, 32).transpose(1, 2)
    for b in x.split(250):
        w = vit.words(n100(b)); h = torch.cat([p["cls"][0].expand(len(w), 1, 384), L("emb", w)], 1) + p["pos"][0]
        for i in range(7): z = N(f"{i}.n1", h); h = h + L(f"{i}.o", F.scaled_dot_product_attention(f(L(f"{i}.q", z)), f(L(f"{i}.k", z)), f(L(f"{i}.v", z)), scale=384 ** -.5).transpose(1, 2).reshape(len(w), -1, 384)); h = h + F.gelu(L(f"{i}.down", F.gelu(L(f"{i}.up", N(f"{i}.n2", h)))))
        Z.append(L("head", N("nf", h[:, 0]))); L_.append(F.layer_norm(h[:, 0], (384,)))
    return torch.cat(Z).float(), torch.cat(L_).float()
def grouped(t, z, l): W, off, C = t; return (z.double().log_softmax(1) + F.normalize(l.double() @ W.double() - off.double(), dim=1) @ C.double()).log_softmax(1).float()
