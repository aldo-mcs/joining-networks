"""The simple rival on the first study's networks: four full networks in 4 bits plus a small trained picker. Rules: ../rules/RIVAL-RULES.md. No labels anywhere except in `score`.
rival.py check          gates, bytes, rounding, orientation with the full-size trained copy as picker
rival.py bank seed n    pictures (changed and mixed) with the teacher's answers, n thousand per source; goes on after a stop
rival.py train seed src kinds   src = pile | both, kinds = S,M or L
rival.py score 1        all 24 versions, chooses one          rival.py score 2    only the chosen one, once"""
import json, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; RUNS = HERE.parent / "runs"; sys.path.insert(0, str(HERE))
from vitdata import *; from core import Pile; import bare; from theirs import epoch_pictures
from torch import nn
torch.set_float32_matmul_precision("high"); FILE, WORK, K = 6303460 * 2, 386518656, 4; OWN = [o.to(DEV) for o in owned(K)]; GROUP = torch.cat([torch.full((len(o),), i) for i, o in enumerate(OWN)]).to(DEV); t0 = time.time()
say = lambda *a: print(*a, f"| {time.time() - t0:.0f}s", flush=True); pc = lambda v: round(float(v.float().mean()) * 100, 1)
def data(seed): X, y, part = pictures(seed); return X[part == 1], X[part == 2], y[part == 2]
def net(seed, w): return {a: v.float() for a, v in torch.load(ROOT / f"runs/vit_{seed}_{K}_{w}.pt", map_location=DEV).items()}

# ---------------------------------------------------------------- rounding, every byte counted
def rounded(W, bits, tries=80):
    top = 2 ** (bits - 1) - 1; m = W.abs().amax(1, keepdim=True).clamp(min=1e-12); best = torch.full((len(W), 1), float("inf"), device=W.device); out = W.clone()
    for t in range(tries): s = m * (1 - t / tries * .85) / top; Q = (W / s).round().clamp(-top - 1, top) * s; e = (Q - W).pow(2).sum(1, keepdim=True); ok = e < best; best = torch.where(ok, e, best); out = torch.where(ok, Q, out)
    return out
def four_bits(p, w, bits=4):                             # only the network's own 25 rows of the last layer are kept
    q, size = {}, 0
    for n, v in p.items():
        if n.endswith(".W"):
            W = v[0][OWN[w]] if n == "head.W" else v[0]; R = rounded(W, bits); size += W.numel() * bits / 8 + len(W) * 2; q[n] = v.clone(); q[n][0, OWN[w] if n == "head.W" else slice(None)] = R
        else: q[n] = v; size += (len(OWN[w]) if n == "head.b" else v.numel()) * 2
    return q, size
def joined_bits(J, bits):                                # the joined file with every weight table in `bits`, all else in 16
    size = [0]
    def go(o):
        if torch.is_tensor(o): size[0] += o.numel() * 2; return o
        if isinstance(o, dict): return {a: go(v) for a, v in o.items()}
        if isinstance(o, tuple) and len(o) == 2 and all(torch.is_tensor(v) for v in o) and o[0].dim() == 2 and o[1].dim() == 1: size[0] += o[0].numel() * bits / 8 + len(o[0]) * 2 + o[1].numel() * 2; return rounded(o[0], bits), o[1]
        if isinstance(o, (list, tuple)): return type(o)(go(v) for v in o)
        size[0] += 2 * isinstance(o, float); return o
    Q = dict(J, nets=[go({a: v for a, v in n.items()}) for n in J["nets"]], table=go(tuple(J["table"]))); return Q, size[0]

# ---------------------------------------------------------------- the teacher: four full networks side by side, grouping, six looks
def stack(seed): ps = [net(seed, w) for w in range(K)]; return {n: torch.cat([p[n] for p in ps]) for n in ps[0]}
def signals(T, x):                                       # own scores (b, 100) and last signals (b, 4 x 384) of the stack
    w = vit.words(n100(x)); k, b = K, len(x); L = lambda n, z: torch.baddbmm(T[n + ".b"], z.reshape(k, -1, z.shape[-1]), T[n + ".W"].transpose(1, 2)).view(*z.shape[:-1], -1); N = lambda n, z: F.layer_norm(z, (384,)) * T[n + ".g"][:, None] + T[n + ".o"][:, None]; f = lambda z: z.view(k * b, -1, 12, 32).transpose(1, 2)
    h = torch.cat([T["cls"][:, None].expand(k, b, 1, 384), L("emb", w[None].expand(k, -1, -1, -1))], 2) + T["pos"][:, None]
    for i in range(7):
        z = N(f"{i}.n1", h); a = z[:, :, :1] if i == 6 else z; o = F.scaled_dot_product_attention(f(L(f"{i}.q", a)), f(L(f"{i}.k", z)), f(L(f"{i}.v", z)), scale=384 ** -.5); h = h[:, :, :a.shape[2]] + L(f"{i}.o", o.transpose(1, 2).reshape(k, b, -1, 384)); h = h + F.gelu(L(f"{i}.down", F.gelu(L(f"{i}.up", N(f"{i}.n2", h)))))
    z = L("head", N("nf", h[:, :, :1]))[:, :, 0].float(); return torch.cat([z[i][:, o] for i, o in enumerate(OWN)], 1), F.layer_norm(h[:, :, 0].float(), (384,)).transpose(0, 1).reshape(b, -1)
def many(f, x, bs=250): r = [f(b) for b in x.split(bs)]; return tuple(torch.cat(v) for v in zip(*r))
def table(Z, L, dim=128): q = Pile(L.float(), L[:2].float()); q.mix(Z.float().softmax(1), Z[:2].float().softmax(1), tau=10., dim=dim); return tuple(t.float() for t in q.table)
def teach(T, tab, x):                                    # average log chances over the six looks
    with torch.autocast(DEV, torch.bfloat16): r = [signals(T, l(x)) for l in bare.looks]
    return (sum(bare.grouped(tab, *q) for q in r) / 6).log_softmax(1)

# ---------------------------------------------------------------- the picker: a small ResNet of 20 layers
SIZE = dict(S=(8, 16, 32), M=(15, 30, 60), L=(32, 64, 128))
class Block(nn.Module):
    def __init__(s, i, o, st): super().__init__(); s.a, s.b, s.na, s.nb, s.st, s.pad = nn.Conv2d(i, o, 3, st, 1, bias=False), nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.BatchNorm2d(o), st, o - i
    def forward(s, x): h = s.nb(s.b(F.relu(s.na(s.a(x))))); x = x if s.st == 1 else F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, 0, s.pad)); return F.relu(h + x)
class Picker(nn.Module):
    def __init__(s, c): super().__init__(); s.i, s.n = nn.Conv2d(3, c[0], 3, 1, 1, bias=False), nn.BatchNorm2d(c[0]); w = [c[0]] * 4 + [c[1]] * 3 + [c[2]] * 3; s.B = nn.Sequential(*[Block(w[j], w[j + 1], 2 if w[j] != w[j + 1] else 1) for j in range(9)]); s.o = nn.Linear(c[2], 100)
    def forward(s, x): l = s.B(F.relu(s.n(s.i(x)))).mean((2, 3)); return s.o(l), l
def cost(m):                                             # numbers with the norms folded into the convolutions (one offset per channel), multiplications of one picture
    mu, hooks = [0], [q.register_forward_hook(lambda q, i, o: mu.__setitem__(0, mu[0] + (q.weight.numel() * o.shape[2] * o.shape[3] if o.dim() == 4 else q.weight.numel()))) for q in m.modules() if isinstance(q, (nn.Conv2d, nn.Linear))]
    m.eval()(torch.zeros(1, 3, 32, 32, device=DEV)); [h.remove() for h in hooks]; return sum(q.weight.numel() + q.weight.shape[0] for q in m.modules() if isinstance(q, (nn.Conv2d, nn.Linear))), mu[0]
def read(m, x):
    m.eval()
    with torch.no_grad(): return many(lambda b: tuple(v.float() for v in m(n100(b))), x)

# ---------------------------------------------------------------- the rival's answer
def answer(P, Z, w):                                     # P: picker's log chances (n, 100). Z: every full network's own scores (n, 100), only the picked network's part is used
    g = torch.stack([P[:, o].logsumexp(1) for o in OWN], 1).argmax(1); S = torch.full_like(Z, -math.inf)
    for i, o in enumerate(OWN): r = g == i; S[r.nonzero(), o[None]] = Z[r][:, o].log_softmax(1) + (w * P[r][:, o] if w else 0)
    return S.argmax(1), g
def versions(P=None): return [("A alone", 0), ("B x0.5", .5), ("B x1", 1.)]
def compare(a, b, y): e = (a == y).float() - (b == y).float(); d, s = float(e.mean()) * 100, float(e.std()) / len(e) ** .5 * 196; return f"{d:+.1f} (95% range {d - s:+.1f} to {d + s:+.1f}, only the first right {int((e > 0).sum())}, only the second {int((e < 0).sum())})"
def joined_answers(seed, x):
    J = torch.load(ROOT / f"runs/joinedlooks_{seed}_{K}.pt", map_location=DEV); r = {}
    for nm, bits in (("16 bits", 0), ("8 bits", 8)):
        Q, size = (J, None) if not bits else joined_bits(J, bits); s, n, _ = bare.looked(Q, x); r[nm] = (s.argmax(1), float(n.float().mean()) * J["one"], size)
    return J, r
def full_scores_of(seed, x, bits):                       # own scores of the four networks, next to each other, and the bytes
    z, size = [], 0
    for w in range(K): p = net(seed, w); p, b = four_bits(p, w, bits) if bits else (p, 0); size += b; z.append(bare.last(p, x)[0][:, OWN[w]])
    return torch.cat(z, 1), size

if __name__ == "__main__":
    job = sys.argv[1]
    if job == "check":
        with torch.no_grad():
            for seed in (1, 2):
                P, H, y = data(seed); J, r = joined_answers(seed, H); f = ROOT / f"runs/practice_answers_{seed}_{K}.pt"; d = torch.load(f, map_location=DEV); d = d[f"{seed}:{K}"]; assert torch.equal(d["y"], y); old = next(v for a, v in d["scores"].items() if a.startswith("JOINED in one network, grouping, extra looks on close calls")).to(DEV).argmax(1)
                a, work, _ = r["16 bits"]; b, work8, size = r["8 bits"]; say(f"set {seed}: joined recipe {pc(a == y)}, same answers as saved {int((a == old).sum())} of {len(y)}, work {work:.3f} | in 8 bits {pc(b == y)}, work {work8:.3f}, file {size / FILE:.3f} (16 bits: {joined_bits(J, 16)[1] / FILE:.3f}), same answers {pc(a == b)}")
                T = stack(seed); Z, L = many(lambda b: signals(T, b), P); tab = table(Z, L); G = bare.grouped(tab, Z, L); who = GROUP[G.argmax(1)]; Zq, size = full_scores_of(seed, P, 4); same = [pc(Z[who == w][:, o].argmax(1) == Zq[who == w][:, o].argmax(1)) for w, o in enumerate(OWN)]
                say(f"set {seed}: four networks in 4 bits {size / FILE:.4f} of the file; same top answer on the pile pictures given to them {same}")
                if seed == 1:
                    ZH, LH = many(lambda b: signals(T, b), H); say(f"set 1: all four at full size, own scores {pc(ZH.argmax(1) == y)}, with grouping {pc(bare.grouped(tab, ZH, LH).argmax(1) == y)} (known 53.6 and 56.2)")
                    k = torch.load(ROOT / "runs/kdother_vitkd_1_4_strongwarm_few5000cifar10.pt", map_location=DEV); assert torch.equal(k["y"], y); Hq = full_scores_of(1, H, 4)[0]
                    for nm in ("plain", "grouping", "six"):
                        q = k[nm].float().log_softmax(1)
                        for v, w in versions(q): (a1, g), (a4, _) = answer(q, ZH, w), answer(q, Hq, w); say(f"   orientation, full-size copy as picker, {nm:8s} {v:8s}: unrounded {pc(a1 == y)}, 4 bits {pc(a4 == y)}, right network {pc(g == GROUP[y])}")
                    perfect = lambda Z: pc(Z.masked_fill(GROUP[None] != GROUP[y][:, None], -math.inf).argmax(1) == y); say(f"   perfect picker: unrounded {perfect(ZH)}, 4 bits {perfect(Hq)}")
        for s, c in SIZE.items(): n, m = cost(Picker(c).to(DEV)); say(f"picker {s}: {n} numbers = {n * 2 / FILE:.4f} of the file, work {m / WORK:.4f}")
    if job == "speed":
        P, H, y = data(1); T = stack(1); tab = table(*many(lambda b: signals(T, b), P)); teach(T, tab, P[:250]); torch.cuda.synchronize(); t = time.time()
        with torch.no_grad(): [teach(T, tab, P[i * 250:i * 250 + 250]) for i in range(8)]
        torch.cuda.synchronize(); say(f"teacher, six looks: {2000 / (time.time() - t):.0f} pictures a second")

    if job == "bank":                                    # n thousand changed pictures per source, every second lot of 5,000 also mixed (a box from another picture, one box per 250)
        seed, n = int(sys.argv[2]), int(sys.argv[3]); f = RUNS / f"bank_{seed}.pt"; P = data(seed)[0]; src = dict(pile=P, public=cifar(10)[0])
        with torch.no_grad(): T = stack(seed); tab = table(*many(lambda b: signals(T, b), P))
        B = torch.load(f, map_location="cpu") if f.exists() else dict(X=[], Q=[], src=[])
        for c in range(len(B["X"]), n // 5 * 2):
            g = torch.Generator(DEV).manual_seed(500000 * seed + c); s = ("pile", "public")[c % 2]; x = src[s]; x = epoch_pictures(x[torch.randperm(len(x), device=DEV, generator=g)[:5000]], g)
            if c // 2 % 2:
                o = x[torch.randperm(5000, device=DEV, generator=g)]
                for i in range(0, 5000, 250):
                    r = torch.rand(3, device=DEV, generator=g).tolist(); h = math.sqrt(1 - r[0]) * 16; y0, y1, x0, x1 = (int(max(0, min(32, v))) for v in (r[1] * 32 - h, r[1] * 32 + h, r[2] * 32 - h, r[2] * 32 + h)); x[i:i + 250, :, y0:y1, x0:x1] = o[i:i + 250, :, y0:y1, x0:x1]
            with torch.no_grad(): q = torch.cat([teach(T, tab, b) for b in x.split(250)])
            B["X"].append(x.cpu()); B["Q"].append(q.half().cpu()); B["src"].append(s)
            if c % 10 == 9 or c == n // 5 * 2 - 1: torch.save(B, str(f) + "x"); os.replace(str(f) + "x", f); say(f"set {seed}: {(c + 1) * 5000} pictures with answers")
    if job == "train":
        seed, src, kinds = int(sys.argv[2]), sys.argv[3], sys.argv[4].split(","); STEPS = int(os.environ.get("STEPS", 12000)); B = torch.load(RUNS / f"bank_{seed}.pt", map_location="cpu"); use = [i for i, s in enumerate(B["src"]) if s == "pile" or src == "both"]
        X, Q = torch.cat([B["X"][i] for i in use]).to(DEV), torch.cat([B["Q"][i] for i in use]).to(DEV); del B; torch.manual_seed(70 + seed); g = torch.Generator(DEV).manual_seed(70 + seed); M_ = {k: Picker(SIZE[k]).to(DEV).to(memory_format=torch.channels_last) for k in kinds}
        for m in M_.values():
            for q in m.modules():
                if isinstance(q, nn.Conv2d): nn.init.kaiming_normal_(q.weight, mode="fan_out")
        O = {k: torch.optim.SGD(m.parameters(), .1, .9, weight_decay=1e-4, nesterov=True) for k, m in M_.items()}; r32 = torch.arange(32, device=DEV); three = torch.arange(3, device=DEV).view(1, 3, 1, 1); at = len(X); perm = None
        for st in range(STEPS):
            if at + 256 > len(X): perm, at = torch.randperm(len(X), device=DEV, generator=g), 0
            j = perm[at:at + 256]; at += 256; dy, dx = (torch.randint(-2, 3, (256, 1), device=DEV, generator=g) for _ in range(2)); fl = torch.rand(256, 1, device=DEV, generator=g) < .5; cx = (torch.where(fl, 31 - r32, r32) + dx).clamp(0, 31); cy = (r32 + dy).clamp(0, 31)
            x = n100(X[j.view(-1, 1, 1, 1), three, cy.view(-1, 1, 32, 1), cx.view(-1, 1, 1, 32)]).contiguous(memory_format=torch.channels_last); q = (Q[j].float() / 2).softmax(1); lr = .1 * min(1, (st + 1) / 300) * .5 * (1 + math.cos(math.pi * st / STEPS))
            for k, m in M_.items():
                m.train(); O[k].param_groups[0]["lr"] = lr
                with torch.autocast(DEV, torch.bfloat16): z = m(x)[0]
                loss = F.kl_div(F.log_softmax(z.float() / 2, 1), q, reduction="batchmean") * 4; O[k].zero_grad(set_to_none=True); loss.backward(); O[k].step()
            if st % max(1, STEPS // 6) == STEPS // 6 - 1: say(f"set {seed}, {src}, {'+'.join(kinds)}: step {st + 1}, loss of the last one {float(loss):.3f}")
        for k, m in M_.items(): torch.save(m.state_dict(), RUNS / f"picker_{seed}_{src}_{k}.pt")
    if job == "score":
        seed = int(sys.argv[2]); lock = RUNS / f"rival_scored_{seed}.json"; assert not lock.exists(), "scored already"; ch = json.load(open(RUNS / "rival_chosen.json")) if seed == 2 else None; P, H, y = data(seed)
        with torch.no_grad():
            _, r = joined_answers(seed, H); J = r["16 bits"][0]; Zf, Zq = full_scores_of(seed, H, 0)[0], full_scores_of(seed, H, 4)[0]; rows = []; right = GROUP[y]; perfect = lambda Z: pc(Z.masked_fill(GROUP[None] != right[:, None], -math.inf).argmax(1) == y); say(f"set {seed}: joined recipe {pc(J == y)}, in 8 bits {pc(r['8 bits'][0] == y)}, perfect picker {perfect(Zq)} (unrounded {perfect(Zf)}), all four run every time with own scores {pc(Zf.argmax(1) == y)}")
            for src in ("pile", "both"):
                for k in ("S", "M", "L"):
                    f = RUNS / f"picker_{seed}_{src}_{k}.pt"
                    if (ch and (ch["src"], ch["kind"]) != (src, k)) or not f.exists(): continue
                    m = Picker(SIZE[k]).to(DEV); m.load_state_dict(torch.load(f, map_location=DEV)); (ZP, LP), (ZH, LH) = read(m, P), read(m, H); n, mu = cost(m)
                    for tb in ("own scores", "grouping"):
                        q = ZH.log_softmax(1) if tb == "own scores" else bare.grouped(table(ZP, LP), ZH, LH); extra = 0 if tb == "own scores" else 2 * (LP.shape[1] * min(128, LP.shape[1]) + min(128, LP.shape[1]) * 101)
                        for v, w in versions():
                            if ch and (ch["table"], ch["reading"]) != (tb, v): continue
                            a, g = answer(q, Zq, w); b, _ = answer(q, Zf, w); row = dict(src=src, kind=k, table=tb, reading=v, right=float((a == y).float().mean()) * 100, unrounded=float((b == y).float().mean()) * 100, picked=pc(g == right), alone=pc(q.argmax(1) == y), file=1.0313 + (n * 2 + extra) / FILE, work=1 + mu / WORK); rows.append(row)
                            say(f"   {src:5s} {k} {tb:10s} {v:7s}: rival {row['right']:.1f} (unrounded {row['unrounded']:.1f}), right network {row['picked']}, picker alone {row['alone']}, file {row['file']:.3f}, work {row['work']:.3f} | against joined {compare(a, J, y)}")
            ok = [q for q in rows if q["file"] <= 1.10 and q["work"] <= 1.10]; best = max(ok, key=lambda q: q["right"]); say("best inside the allowance:", best); json.dump(rows, open(lock, "w"), indent=1)
            if seed == 1: json.dump(best, open(RUNS / "rival_chosen.json", "w"), indent=1)
