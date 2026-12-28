"""The paper's transformer (2507.00037, models/vit.py): 7 blocks, 384 wide, mlp 384, 12 heads, patches of 4. Written so that k networks run side by side as one stack (first dimension = network)."""
import math, torch, torch.nn.functional as F
D, H, B, M, P = 384, 12, 7, 384, 4
def init(k, nC, dev, gen=None):                          # PyTorch's own defaults for Linear and LayerNorm, normal(0,1) for class token and positions, as in the authors' code
    p = {}
    def lin(n, i, o): r = 1 / math.sqrt(i); p[n + ".W"] = (torch.rand(k, o, i, device=dev, generator=gen) * 2 - 1) * r; p[n + ".b"] = (torch.rand(k, 1, o, device=dev, generator=gen) * 2 - 1) * r
    def ln(n): p[n + ".g"] = torch.ones(k, 1, D, device=dev); p[n + ".o"] = torch.zeros(k, 1, D, device=dev)
    lin("emb", 3 * P * P, D); p["cls"] = torch.randn(k, 1, D, device=dev, generator=gen); p["pos"] = torch.randn(k, (32 // P) ** 2 + 1, D, device=dev, generator=gen)
    for i in range(B): ln(f"{i}.n1"); [lin(f"{i}.{a}", D, D) for a in "qkvo"]; ln(f"{i}.n2"); lin(f"{i}.up", D, M); lin(f"{i}.down", M, D)
    ln("nf"); lin("head", D, nC); return p
def words(x): b = x.shape[0]; n = 32 // P; return x.unfold(2, P, P).unfold(3, P, P).permute(0, 2, 3, 4, 5, 1).reshape(b, n * n, -1)
def forward(p, x):                                       # x: k, batch, tokens, 48 -> logits k, batch, classes
    k, b, t, _ = x.shape; L = lambda n, z: torch.baddbmm(p[n + ".b"], z.reshape(k, -1, z.shape[-1]), p[n + ".W"].transpose(1, 2)).view(*z.shape[:-1], -1); N = lambda n, z: F.layer_norm(z, (z.shape[-1],)) * p[n + ".g"][:, None] + p[n + ".o"][:, None]
    h = torch.cat([p["cls"][:, None].expand(k, b, 1, D), L("emb", x)], 2) + p["pos"][:, None]; t += 1; f = lambda z: z.view(k * b, t, H, D // H).transpose(1, 2)
    for i in range(B):
        z = N(f"{i}.n1", h); a = F.scaled_dot_product_attention(f(L(f"{i}.q", z)), f(L(f"{i}.k", z)), f(L(f"{i}.v", z)), scale=1 / math.sqrt(D)); h = h + L(f"{i}.o", a.transpose(1, 2).reshape(k, b, t, D))
        h = h + F.gelu(L(f"{i}.down", F.gelu(L(f"{i}.up", N(f"{i}.n2", h)))))
    return L("head", N("nf", h[:, :, :1]))[:, :, 0]
