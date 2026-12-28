"""The picture study's transformer (vit.py: 7 blocks, 384 wide, 12 heads) reading 64 word pieces instead of 64 picture patches. Own file, the picture files are not touched. Data split of the second text try (rule of 26 Dec): training file only."""
import math, numpy as np, torch, torch.nn.functional as F; from pathlib import Path; ROOT = Path(__file__).resolve().parent.parent; import os; DEV = os.environ.get("JOIN_DEV") or ("cuda" if torch.cuda.is_available() else "cpu"); D, H, B, C, V, T = 384, 12, 7, 219, 2000, 64
def init(dev, gen):
    p = {}
    def lin(n, i, o): r = 1 / math.sqrt(i); p[n + ".W"] = (torch.rand(o, i, device=dev, generator=gen) * 2 - 1) * r; p[n + ".b"] = (torch.rand(o, device=dev, generator=gen) * 2 - 1) * r
    def ln(n): p[n + ".g"] = torch.ones(D, device=dev); p[n + ".o"] = torch.zeros(D, device=dev)
    p["emb"], p["cls"], p["pos"] = torch.randn(V, D, device=dev, generator=gen), torch.randn(1, D, device=dev, generator=gen), torch.randn(T + 1, D, device=dev, generator=gen)
    for i in range(B): ln(f"{i}.n1"); [lin(f"{i}.{a}", D, D) for a in "qkvo"]; ln(f"{i}.n2"); lin(f"{i}.up", D, D); lin(f"{i}.down", D, D)
    ln("nf"); lin("head", D, C); return p
def forward(p, x, every=False):                          # x: texts x 64 piece numbers. every: also the last signals, and class token + average token after every block
    L = lambda n, z: F.linear(z, p[n + ".W"], p[n + ".b"]); N = lambda n, z: F.layer_norm(z, (D,), p[n + ".g"], p[n + ".o"]); f = lambda z: z.view(len(z), -1, H, D // H).transpose(1, 2); even = lambda z: F.layer_norm(z, (D,)); E = []
    h = torch.cat([p["cls"].expand(len(x), 1, D), F.embedding(x, p["emb"])], 1) + p["pos"]
    for i in range(B):
        z = N(f"{i}.n1", h); h = h + L(f"{i}.o", F.scaled_dot_product_attention(f(L(f"{i}.q", z)), f(L(f"{i}.k", z)), f(L(f"{i}.v", z)), scale=D ** -.5).transpose(1, 2).reshape(len(x), -1, D)); h = h + F.gelu(L(f"{i}.down", F.gelu(L(f"{i}.up", N(f"{i}.n2", h)))))
        if every and i < B - 1: E += [even(h[:, 0]), even(h[:, 1:]).mean(1)]
    s = L("head", N("nf", h[:, 0])); return (s, even(h[:, 0]), torch.cat(E + [even(h[:, 0])], 1)) if every else s
def texts(seed):                                         # part 0 trains the networks, 1 is the unlabeled pile (5,000), 2 scores (5,000, practice sets only). Categories renumbered so that network i owns a run of neighbours
    d = torch.load(ROOT / "data/cache_dbpedia.pt"); n = len(d["y"]); pos = torch.as_tensor(np.random.default_rng(8000 + seed).permutation(C)); order = torch.as_tensor(np.random.default_rng(9000 + seed).permutation(n)); part = torch.zeros(n, dtype=torch.long); part[order[:5000]] = 1
    if seed < 10: part[order[5000:10000]] = 2
    return d["X"].long().to(DEV), pos[d["y"]].to(DEV), part.to(DEV)
def owned(k): return [torch.as_tensor(a) for a in np.array_split(np.arange(C), k)]
def run(p, x, every=False, bs=500):
    with torch.no_grad(): r = [forward(p, b, every) for b in x.split(bs)]; return tuple(torch.cat([a[i] for a in r]).float() for i in range(3)) if every else torch.cat(r).float()
