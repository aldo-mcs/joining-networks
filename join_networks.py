"""Joins several finished vision transformers into one file that is smaller than one of them and does less work.

This is the readable version of the picture method in "Joining finished neural networks without labels or training".
No label is used and no training step is taken. The step numbers are the ones in the paper ("The exact method").
It gives the same tables as the research scripts vitsq.py, vitjoin.py and lookjoin.py (check it with compare_versions.py).

    python join_networks.py test          self-test on random networks and random pictures, no data needed
    python join_networks.py 1 4           joins practice set 1 (four networks) and scores it, see README.md
    python join_networks.py 1 4 looks     the same with extra looks at close calls

In your own code:

    from join_networks import shrink, join, answer
    small  = [shrink(net, own, pile, share=0.19, width=256) for net, own in zip(networks, own_categories)]
    joined = join(small, pile)
    plain, grouped = answer(joined, pictures)          # the highest score is the answer

networks        one dict of weights each, as saved by experiments/vittrain.py (7 blocks, 384 wide, 12 heads, patches of 4)
own_categories  one list of numbers each: the score columns that network was trained for
pile            unlabeled pictures, bytes, shape (n, 3, 32, 32). The study used 5,000
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

WIDTH, BLOCKS, HEADS, HEAD = 384, 7, 12, 32      # the shared stream is 384 numbers wide, each of the 12 heads works on 32
TOKENS = 65                                      # 64 patches of 4 x 4 pixels and one class token
SCALE = WIDTH ** -0.5                            # these networks divide by the root of 384, not of 32
MEAN, STD = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
NORMAL_NUMBERS = 6303460                         # what one original network stores


# ---------------------------------------------------------------------------------------------------- the network
def patches(pictures):
    """Bytes -> 64 patches of 48 numbers."""
    mean, std = (torch.tensor(v, device=pictures.device).view(1, 3, 1, 1) for v in (MEAN, STD))
    x = (pictures.float() / 255 - mean) / std
    return x.unfold(2, 4, 4).unfold(3, 4, 4).permute(0, 2, 3, 4, 5, 1).reshape(len(x), 64, 48)


def linear(x, layer):
    weights, offset = layer
    return x @ weights.T + offset


def normalize(h):
    """A LayerNorm without its own gains and offsets."""
    c = h - h.mean(-1, keepdim=True)
    return c / (c.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()


def split_heads(z):
    return z.view(z.shape[0], z.shape[1], HEADS, HEAD).transpose(1, 2)


def merge_heads(a):
    return a.transpose(1, 2).flatten(2)


def fold(net, own, device):
    """Step 1. Moves the gains and offsets of every LayerNorm into the layers that read it, and keeps only the
    network's own categories. The answers stay the same."""
    p = {name: v[0].to(device).float() for name, v in net.items()}

    def reads(weights, offset, norm):
        gain, shift = p[norm + ".g"], p[norm + ".o"]
        w = weights * gain
        return w - w.mean(1, keepdim=True), weights @ shift[0] + offset[0]

    layer = lambda name: (p[name + ".W"], p[name + ".b"])
    blocks = []
    for i in range(BLOCKS):
        blocks.append(dict(
            q=reads(*layer(f"{i}.q"), f"{i}.n1"), k=reads(*layer(f"{i}.k"), f"{i}.n1"), v=reads(*layer(f"{i}.v"), f"{i}.n1"),
            o=(p[f"{i}.o.W"], p[f"{i}.o.b"][0]), up=reads(*layer(f"{i}.up"), f"{i}.n2"), down=(p[f"{i}.down.W"], p[f"{i}.down.b"][0])))
    own = torch.as_tensor(own, device=device)
    return dict(embed=p["emb.W"], position=torch.cat([p["cls"] + p["pos"][:1], p["pos"][1:] + p["emb.b"]]), blocks=blocks,
                head=reads(p["head.W"][own], p["head.b"][:, own], "nf"))


def begin(net, words):
    empty = torch.zeros(len(words), 1, WIDTH, device=words.device)
    return torch.cat([empty, words @ net["embed"].T], 1) + net["position"]


def block(net, i, h, watch=lambda name, x: x):
    """One original block. `watch` sees every inner signal. The last block only has to work out the class token."""
    b, last = net["blocks"][i], i == BLOCKS - 1
    z1 = watch("z1", normalize(h))
    q, k, v = linear(z1[:, :1] if last else z1, b["q"]), linear(z1, b["k"]), linear(z1, b["v"])
    match = watch("match", split_heads(q) @ split_heads(k).transpose(2, 3) * SCALE)
    passed = watch("passed", match.softmax(-1) @ split_heads(v))
    middle = (h[:, :1] if last else h) + linear(merge_heads(passed), b["o"])
    z2 = watch("z2", normalize(middle))
    up = linear(z2, b["up"])
    f1 = watch("f1", F.gelu(up))
    down = linear(f1, b["down"])
    f2 = watch("f2", F.gelu(down))
    return middle + f2, dict(q=q, k=k, v=v, middle=middle, up=up, down=down)


def full_scores(net, pictures):
    out = []
    for part in pictures.split(500):
        h = begin(net, patches(part))
        for i in range(BLOCKS):
            h, _ = block(net, i, h)
        out.append(linear(normalize(h[:, 0]), net["head"]))
    return torch.cat(out)


# ---------------------------------------------------------------------------------------- step 2: what matters
class Spread:
    """Adds up how a signal varies (S) and how strongly the scores react to it (G, from the gradients)."""

    def __init__(self):
        self.n = self.total = self.xx = self.G = 0

    def add(self, x, grad, pictures):
        x, grad = x.reshape(-1, x.shape[-1]).double(), grad.reshape(-1, grad.shape[-1]).double()
        self.n += len(x)
        self.total = self.total + x.sum(0)
        self.xx = self.xx + x.T @ x
        self.G = self.G + grad.T @ grad / pictures

    def S(self):
        mean = self.total / self.n
        return self.xx / self.n - torch.outer(mean, mean)


def root(S, smallest=1e-6):
    """The square root of a covariance matrix, and its inverse on the directions that are really used."""
    e, U = torch.linalg.eigh(S.double())
    e = e.clamp(min=0)
    ok = e > e[-1] * smallest
    return (U * e.sqrt()) @ U.T, (U[:, ok] / e[ok].sqrt()) @ U[:, ok].T


def measure(net, pictures, seed=5):
    """Step 2. One backward pass per batch, from a random mix of the network's own scores. No weight is changed.
    A signal matters if it varies a lot AND the scores react to it."""
    device = pictures.device
    gen = torch.Generator(device).manual_seed(seed)
    n, C = len(pictures), len(net["head"][1])
    std = full_scores(net, pictures).std(0)
    stream = [Spread() for _ in range(2 * BLOCKS + 1)]
    units, heads, match = {}, {}, {}
    for part in pictures.split(200):
        seen = {}
        h = begin(net, patches(part)).requires_grad_(True)
        with torch.enable_grad():
            for i in range(BLOCKS):
                def watch(name, x, i=i):
                    x.retain_grad()
                    seen[i, name] = x
                    return x
                h, inner = block(net, i, h, watch)
                seen[i, "q"], seen[i, "k"] = split_heads(inner["q"]).detach(), split_heads(inner["k"]).detach()
            z = normalize(h[:, 0])
            z.retain_grad()
            scores = linear(z, net["head"])
            (scores * torch.randn(scores.shape, device=device, generator=gen) / std).sum().backward()
        stream[-1].add(z.detach(), z.grad, n)
        for i in range(BLOCKS):
            for j, name in enumerate(("z1", "z2")):
                stream[2 * i + j].add(seen[i, name].detach(), seen[i, name].grad, n)
            for name in ("f1", "f2"):
                units.setdefault((i, name), Spread()).add(seen[i, name].detach(), seen[i, name].grad, n)
            for a in range(HEADS):
                heads.setdefault((i, a), Spread()).add(seen[i, "passed"][:, a].detach(), seen[i, "passed"].grad[:, a], n)
            q, k = seen[i, "q"].double(), seen[i, "k"].double()
            k = k - k.mean(2, keepdim=True)              # adding the same number to every match changes nothing
            m = match.setdefault(i, [0, 0, 0])
            m[0] = m[0] + (q.transpose(2, 3) @ q).sum(0) / (n * q.shape[2])
            m[1] = m[1] + (k.transpose(2, 3) @ k).sum(0) / (n * TOKENS)
            m[2] = m[2] + (seen[i, "match"].grad.double() ** 2).sum((0, 2, 3)) / n

    worth = dict(categories=C, stream=(sum(s.S() for s in stream) / len(stream), sum(s.G for s in stream) / C), blocks=[])
    for i in range(BLOCKS):
        b = dict(qk=[], v=[])
        for name in ("f1", "f2"):                        # single units: variance times squared effect
            b[name] = units[i, name].S().diagonal() * units[i, name].G.diagonal() / C
        for a in range(HEADS):
            (rq, iq), (rk, ik) = root(match[i][0][a]), root(match[i][1][a])
            U, s, V = torch.linalg.svd(rq @ rk)          # pairs of directions in which queries and keys meet
            b["qk"].append((s ** 2 * SCALE ** 2 * match[i][2][a] / C, (iq @ U * s.sqrt()).float(), (ik @ V.T * s.sqrt()).float()))
            r, ir = root(heads[i, a].S())
            e, U = torch.linalg.eigh(r @ heads[i, a].G @ r / C)
            b["v"].append((e.flip(0).clamp(min=0), (ir @ U.flip(1)).float()))
        worth["blocks"].append(b)
    return worth


# --------------------------------------------------------------------- step 3: directions and sizes to keep
def stream_directions(worth, width, plain=0.3):
    """The `width` directions of the stream to keep. Returns A (into the small stream) and B (back out of it). A'B = I, B'B = I."""
    S, G = worth["stream"]
    r, ir = root(S)
    eye = torch.eye(WIDTH, device=S.device, dtype=torch.double)
    M = r @ ((1 - plain) * G / G.trace() + plain * eye / WIDTH) @ r
    U = torch.linalg.eigh(M)[1].flip(1)[:, :width]
    A, B = ir @ U, r @ U
    k, ik = root(B.T @ B, smallest=1e-12)
    return (A @ k).float(), (B @ ik).float()


def cost(width, qk, v, f1, f2, categories):
    """(numbers stored, multiplications for one picture) of a small network with these sizes per block."""
    numbers = 48 * width + TOKENS * width + (width + 1) * categories
    work = 64 * 48 * width + 2 * width + width * categories
    for i in range(BLOCKS):
        t = 1 if i == BLOCKS - 1 else TOKENS             # tokens this block has to work out
        a, b, c, e = qk[i], v[i], f1[i], f2[i]
        middle = width * c + (c * e + e * width if e else c * width)
        numbers += 2 * a * (width + 1) + b * (width + 1) + width * (b + 1) + middle + c + e + width + 2
        work += (t + TOKENS) * width * a + TOKENS * width * b + t * b * width + t * TOKENS * (a + b) + t * middle + 2 * width * (TOKENS + t)
    return numbers, work


_full = [WIDTH] * BLOCKS
NORMAL_WORK = cost(WIDTH, _full, _full, _full, [0] * BLOCKS, 100)[1] + WIDTH * (6 * 130 + 66 + 1)     # one original network, with the same shortcut in its last block


def sizes(worth, width, share):
    """Keeps a piece when what it is worth is more than a price times what it costs. There is one price for the whole
    network, and it is raised until the network fits into `share` of a normal one, in numbers and in multiplications."""
    B = worth["blocks"]
    qk, v = ([torch.cat([x[0] for x in b[name]]) for b in B] for name in ("qk", "v"))
    f1, f2 = [b["f1"] for b in B], [b["f2"] for b in B]
    price_of = lambda numbers, work: numbers / NORMAL_NUMBERS + work / NORMAL_WORK

    def at(price):
        n2 = [WIDTH] * BLOCKS
        for _ in range(6):                               # the two layers of a block set each other's price
            nq, nv, n1, new2 = [], [], [], []
            for i in range(BLOCKS):
                t = 1 if i == BLOCKS - 1 else TOKENS
                nq.append(int((qk[i] > price * price_of(2 * width, (t + TOKENS) * width + t * TOKENS)).sum()))
                nv.append(int((v[i] > price * price_of(2 * width, (TOKENS + t) * width + t * TOKENS)).sum()))
                n1.append(max(8, int((f1[i] > price * price_of(width + n2[i], t * (width + n2[i]))).sum())))
                new2.append(max(8, int((f2[i] > price * price_of(width + n1[-1], t * (width + n1[-1]))).sum())))
            n2 = new2
        return nq, nv, n1, n2

    low, high = 1e-12, 1e6
    for _ in range(60):
        middle = math.sqrt(low * high)
        numbers, work = cost(width, *at(middle), worth["categories"])
        fits = numbers <= share * NORMAL_NUMBERS and work <= share * NORMAL_WORK
        low, high = (low, middle) if fits else (middle, high)
    return at(high)


# ------------------------------------------------------------------------------- step 4: solve every layer again
def solve(X, Y, turn=lambda y: y, ridge=1e-4):
    """Least squares with an offset: the layer that best turns X into turn(Y). Y may wait in normal memory."""
    X, Y = X.reshape(-1, X.shape[-1]), Y.reshape(-1, Y.shape[-1])
    parts, n = list(zip(X.split(65000), Y.split(65000))), len(X)
    mx = sum(x.double().sum(0) for x, _ in parts) / n
    my = sum(turn(y.to(X.device)).double().sum(0) for _, y in parts) / n
    G = C = 0
    for x, y in parts:
        x = x - mx.float()
        G = G + (x.T @ x).double()
        C = C + (x.T @ (turn(y.to(X.device)) - my.float())).double()
    if float(G.diagonal().mean()) == 0:                  # inputs that never change: only the offset is left
        return torch.zeros(len(my), len(G), device=X.device), my.float()
    eye = torch.eye(len(G), device=X.device, dtype=torch.double)
    W = torch.linalg.solve(G + ridge * G.diagonal().mean() * eye, C).T
    return W.float(), (my - W @ mx).float()


def small_normalize(c, lost):
    """The LayerNorm of the small stream. `lost` stands for the average length that was cut away."""
    return c / ((c.pow(2).sum(-1, keepdim=True) + lost) / WIDTH + 1e-5).sqrt()


def lost_length(H, c):
    parts = zip(H.split(500), c.split(500))              # a part at a time, to save memory
    gone = [(h - h.mean(-1, keepdim=True)).pow(2).sum(-1) - small.pow(2).sum(-1) for h, small in parts]
    return float(torch.cat(gone).mean().clamp(min=0))


def small_attention(s, z, last):
    """A head may keep a different number of directions for "who looks where" (q, k) and "what is passed on" (v)."""
    q, k, v = linear(z[:, :1] if last else z, s["q"]), linear(z, s["k"]), linear(z, s["v"])
    out = torch.zeros(len(z), q.shape[1], v.shape[2], device=z.device)
    for a, b in zip(s["onq"], s["onv"]):
        if len(b):
            out[..., b] = (q[..., a] @ k[..., a].transpose(1, 2) * SCALE).softmax(-1) @ v[..., b]
    return out


@torch.no_grad()
def shrink(net, own, pile, share, width, plain=0.3, study=2000, seed=9):
    """Steps 1 to 4 for one finished network."""
    device = pile.device
    pile = pile[torch.randperm(len(pile), device=device, generator=torch.Generator(device).manual_seed(seed))]
    net = fold(net, own, device)
    worth = measure(net, pile[:study])
    if device.type == "cuda":
        torch.cuda.empty_cache()                         # step 2 leaves many small gaps behind, a 6 GB card needs them back
    nq, nv, n1, n2 = sizes(worth, width, share)
    A, _ = stream_directions(worth, width, plain)

    H = begin(net, patches(pile))                        # the original stream, for every picture and token
    small = dict(E=A.T @ net["embed"], pos=net["position"] @ A, B=[], d=width)
    c = H @ A                                            # the small stream
    for i in range(BLOCKS):
        w, last = worth["blocks"][i], i == BLOCKS - 1
        best = lambda pieces, n: torch.cat([x[0] for x in pieces]).topk(n).indices.sort().values
        iq, iv, u1, u2 = best(w["qk"], nq[i]), best(w["v"], nv[i]), w["f1"].topk(n1[i]).indices.sort().values, w["f2"].topk(n2[i]).indices.sort().values
        turn_q = torch.block_diag(*[x[1] for x in w["qk"]])[:, iq]
        turn_k = torch.block_diag(*[x[2] for x in w["qk"]])[:, iq]
        turn_v = torch.block_diag(*[x[1] for x in w["v"]])[:, iv]

        after, middle, inner = [], [], []                # what the original block does with the original stream
        for h in H.split(500):
            o, t = block(net, i, h)
            after.append(o)
            middle.append(t.pop("middle"))
            inner.append({name: x.cpu() for name, x in t.items()})
        del h, o, t                                      # they would keep the old stream in memory
        after, middle = torch.cat(after), torch.cat(middle)
        original = lambda name: torch.cat([t[name] for t in inner])

        s = dict(t1=lost_length(H, c))
        del H
        z = small_normalize(c, s["t1"])
        s["q"] = solve(z[:, :1] if last else z, original("q"), lambda y: y @ turn_q)
        s["k"] = solve(z, original("k"), lambda y: y @ turn_k)
        s["v"] = solve(z, original("v"), lambda y: y @ turn_v)
        s["onq"] = [(iq // HEAD == a).nonzero()[:, 0] for a in range(HEADS)]
        s["onv"] = [(iv // HEAD == a).nonzero()[:, 0] for a in range(HEADS)]
        passed = torch.cat([small_attention(s, part, last) for part in z.split(500)])
        del z
        base = c[:, :1] if last else c
        s["o"] = solve(passed, middle @ A - base)        # the target is where the stream SHOULD be, so earlier errors are corrected too
        c = base + linear(passed, s["o"])
        del passed, base
        s["t2"] = lost_length(middle, c)
        del middle
        z = small_normalize(c, s["t2"])
        s["up"] = solve(z, original("up"), lambda y: y[..., u1])
        f = F.gelu(linear(z, s["up"]))
        s["in"] = solve(f, original("down"), lambda y: y[..., u2])
        f = F.gelu(linear(f, s["in"]))
        del z
        s["wr"] = solve(f, after @ A - c)
        c = c + linear(f, s["wr"])
        del f
        H = after
        small["B"].append(s)
    small["t"] = lost_length(H, c)
    small["H"] = solve(small_normalize(c[:, 0], small["t"]), linear(normalize(H[:, 0]), net["head"]), ridge=1e-3)
    return small


@torch.no_grad()
def run_small(small, pictures):
    """Own scores of one small network, and the last signals they are read from."""
    scores, signals = [], []
    for part in pictures.split(250):
        w = patches(part)
        c = torch.cat([torch.zeros(len(w), 1, small["d"], device=w.device), w @ small["E"].T], 1) + small["pos"]
        for i, s in enumerate(small["B"]):
            last = i == BLOCKS - 1
            c = (c[:, :1] if last else c) + linear(small_attention(s, small_normalize(c, s["t1"]), last), s["o"])
            f = F.gelu(linear(small_normalize(c, s["t2"]), s["up"]))
            c = c + linear(F.gelu(linear(f, s["in"])), s["wr"])
        z = small_normalize(c[:, 0], small["t"])
        scores.append(linear(z, small["H"]))
        signals.append(z)
    return torch.cat(scores), torch.cat(signals)


# ------------------------------------------------------------------------ steps 5 and 6: side by side, grouping
def run_all(networks, pictures):
    """Step 5. Every small network scores its own categories. The scores stand next to each other, as they are."""
    out = [run_small(s, pictures) for s in networks]
    return torch.cat([a for a, _ in out], 1), torch.cat([b for _, b in out], 1)


def grouping_table(signals, scores, directions=128, softness=10.0, passes=2, rounds=21):
    """Step 6. The grouping step of PACIL (arXiv 2611.20937), here fed with the last signals of all the small networks.
    Written from the paper. One group per category, starting from the networks' own answers. Returns three small tables."""
    first = scores.softmax(1).double()                   # the networks' own guesses for the pile
    mean = signals.mean(0)
    X = (signals - mean).double()
    e, V = torch.linalg.eigh(X.T @ X)
    V = V[:, e > e[-1] * 1e-10].flip(1)[:, :directions]  # the directions in which the pile varies most
    X = X @ V
    n, p = X.shape
    guess, log_first = first.clone(), first.clamp(min=1e-12).log()
    eye = torch.eye(p, device=X.device, dtype=X.dtype)
    for _ in range(passes):
        size = guess.sum(0)
        centre = (guess.T @ X) / size[:, None]
        S = (X.T @ X - (centre.T * size) @ centre) / n   # how inputs vary inside the groups
        t1, t2 = S.trace(), (S * S).sum()                # pulled toward a round shape by the OAS rule
        pull = min(1.0, float(((1 - 2 / p) * t2 + t1 ** 2) / ((n + 1 - 2 / p) * (t2 - t1 ** 2 / p))))
        L = torch.linalg.cholesky((1 - pull) * S + pull * t1 / p * eye)
        Y = F.normalize(torch.linalg.solve_triangular(L, X.T, upper=False).T, dim=1)      # whitened, length 1
        for _ in range(rounds):
            total = guess.T @ Y
            direction = F.normalize(total, dim=1)        # one direction per group
            r = total.norm(dim=1).sum() / n
            tight = r * (p - r ** 2) / (1 - r ** 2)      # how closely inputs gather around it, one number for all
            guess = (log_first + tight * Y @ direction.T / softness).softmax(1)
    W = V @ torch.linalg.solve_triangular(L, eye, upper=False).T
    return W.float(), (mean.double() @ W).float(), (direction.T * tight / softness).float()


def with_table(table, scores, signals):
    """Own scores plus what the groups say, as logs of probabilities."""
    W, offset, groups = (t.to(signals) for t in table)
    return scores.log_softmax(1) + F.normalize(signals @ W - offset, dim=1) @ groups


@torch.no_grad()
def join(networks, pile):
    scores, signals = run_all(networks, pile)
    return dict(nets=networks, table=grouping_table(signals, scores))


@torch.no_grad()
def answer(joined, pictures):
    """(plain: own scores as they are, grouped: with the grouping table). The highest score is the answer."""
    scores, signals = run_all(joined["nets"], pictures)
    return scores, with_table(joined["table"], scores, signals)


def size_and_work(joined, categories=100):
    """Numbers stored and multiplications for one picture, as shares of one original network. Everything is counted."""
    numbers = work = 0
    for s in joined["nets"]:
        a = [[s["B"][i][name][0].shape[0] for i in range(BLOCKS)] for name in ("q", "v", "up", "in")]
        n, w = cost(s["d"], *a, len(s["H"][1]))
        numbers += n + 1 + sum(a[0]) + sum(a[1])         # also the lost length before the last layer, and which head each direction belongs to
        work += w
    W, offset, groups = joined["table"]
    return (numbers + W.numel() + offset.numel() + groups.numel()) / NORMAL_NUMBERS, (work + W.numel() + groups.numel()) / NORMAL_WORK


# ------------------------------------------------------------------------------- step 7: extra looks at close calls
def _moved(x, down, right):
    return F.pad(x.float(), (2, 2, 2, 2), mode="replicate")[:, :, 2 + down:34 + down, 2 + right:34 + right].to(torch.uint8)


LOOKS = [lambda x: x, lambda x: x.flip(3), lambda x: _moved(x, 2, 2), lambda x: _moved(x.flip(3), -2, -2),
         lambda x: _moved(x, -2, -2), lambda x: _moved(x.flip(3), 2, 2)]


def looks_wanted(answers, cut):
    """answers: looks x pictures x categories, as logs. A picture gets another look while its top two answers are closer than `cut`."""
    n = torch.ones(answers.shape[1], dtype=torch.long, device=answers.device)
    going = n > 0
    for t in range(1, len(answers)):
        top = answers[:t].mean(0).softmax(1).topk(2, 1).values
        going = going & (top[:, 0] - top[:, 1] < cut)
        n[going] = t + 1
    return n


@torch.no_grad()
def join_with_looks(networks, pile, aim=0.98):
    """Also sets the cut-off, on the pile and without labels, so that the average work is `aim` of one normal network.
    Every fifth of the pile is judged by a table made from the other four, because a table looks too sure on its own pictures."""
    seen = [tuple(v.cpu().float() for v in run_all(networks, look(pile))) for look in LOOKS]
    scores, signals = seen[0]
    joined = dict(nets=networks, table=tuple(t.to(pile.device) for t in grouping_table(signals, scores)))
    one = size_and_work(joined)[1]
    n = len(pile)
    fifth = torch.randperm(n, generator=torch.Generator().manual_seed(5)) % 5
    answers = torch.zeros(len(LOOKS), n, scores.shape[1], dtype=torch.double)
    for f in range(5):
        table = grouping_table(signals[fifth != f], scores[fifth != f])
        here = fifth == f
        answers[:, here] = torch.stack([with_table(table, a[here].double(), b[here].double()).log_softmax(1) for a, b in seen])
    low, high = 0.0, 1.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if float(looks_wanted(answers, middle).float().mean()) * one <= aim else (low, middle)
    return dict(joined, cut=low, one=one)


@torch.no_grad()
def answer_with_looks(joined, pictures, seed=0):
    """Returns (answers, looks used). A guard goes through the pictures in one random order and stops giving extra looks
    before the average work could pass one normal network."""
    S = torch.stack([answer(joined, look(pictures))[1].double().log_softmax(1) for look in LOOKS])
    wanted = looks_wanted(S, joined["cut"]).tolist()
    n, one, left = len(pictures), joined["one"], float(len(pictures))
    used = torch.ones(n, dtype=torch.long)
    for done, j in enumerate(torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()):
        if left - wanted[j] * one < (n - done - 1) * one - 1e-9:
            break
        used[j] = wanted[j]
        left -= wanted[j] * one
    used = used.to(S.device)
    return S.cumsum(0)[used - 1, torch.arange(n, device=S.device)].float(), used


# ------------------------------------------------------------------------------------------------- command line
def self_test():
    """Random networks with a few strong directions, random pictures. Shows that the calculation does what it should."""
    sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments"))
    import vit
    torch.set_num_threads(min(4, torch.get_num_threads()))
    gen = torch.Generator().manual_seed(0)
    coarse = torch.rand(600, 3, 8, 8, generator=gen)
    pictures = (F.interpolate(coarse, size=(32, 32), mode="bilinear") * 255).to(torch.uint8)
    pile, fresh = pictures[:400], pictures[400:]
    networks, own = [vit.init(1, 100, "cpu", gen) for _ in range(2)], [list(range(0, 25)), list(range(25, 50))]

    folded = fold(networks[0], own[0], "cpu")
    with torch.no_grad():
        original = vit.forward(networks[0], patches(fresh)[None])[0][:, own[0]]
        gap = float((full_scores(folded, fresh) - original).abs().max())
    print(f"step 1, moving the LayerNorms changes the scores by at most {gap:.1e}")
    assert gap < 1e-3
    small = [shrink(net, o, pile, 0.19, 256, study=200) for net, o in zip(networks, own)]
    with torch.no_grad():
        want = full_scores(folded, fresh)
    error = float((run_small(small[0], fresh)[0] - want).pow(2).mean() / (want - want.mean(0)).pow(2).mean())
    joined = join(small, pile)
    numbers, work = size_and_work(joined)
    print(f"two networks, 19% each: the scores of the first one on new pictures are off by {error:.1%} of their variance")
    print(f"the joined file holds {numbers:.3f} of one network's numbers and does {work:.3f} of its multiplications")
    assert error < 0.1 and max(numbers, work) <= 0.40
    plain, grouped = answer(joined, fresh)
    assert plain.shape == grouped.shape == (200, 50) and torch.isfinite(grouped).all()
    print("self-test passed")


def practice(seed, k, looks):
    """Joins networks trained with experiments/vittrain.py and scores them on held-out TRAINING pictures of CIFAR-100."""
    root_ = Path(__file__).resolve().parent
    sys.path.insert(0, str(root_ / "experiments"))
    from vitdata import DEV, owned, pictures
    assert seed < 10, "the fresh sets 31 to 33 are only scored by experiments/vitfinal.py"
    x, y, part = pictures(seed)
    pile, held_out, truth, own = x[part == 1], x[part == 2], y[part == 2], owned(k)
    share, width = (0.12, 176) if looks else {4: (0.19, 256), 6: (0.16, 208)}[k]
    small = []
    for w in range(k):
        net = torch.load(root_ / f"runs/vit_{seed}_{k}_{w}.pt", map_location=DEV)
        small.append(shrink(net, own[w], pile, share, width))
        print(f"network {w + 1} of {k} shrunk", flush=True)
    right = lambda s: f"{float((s.argmax(1) == truth).float().mean()) * 100:.1f}"
    joined = join_with_looks(small, pile) if looks else join(small, pile)
    plain, grouped = answer(joined, held_out)
    numbers, work = size_and_work(joined)
    print(f"practice set {seed}, {k} networks, {len(truth)} held-out training pictures")
    print(f"size {numbers:.4f} and work {work:.4f} of one normal network, grouping table included")
    print(f"right answers: plain {right(plain)}, with grouping {right(grouped)}")
    if looks:
        s, used = answer_with_looks(joined, held_out)
        print(f"with extra looks {right(s)}, average work {float(used.float().mean()) * joined['one']:.3f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        self_test()
    elif len(sys.argv) > 2:
        practice(int(sys.argv[1]), int(sys.argv[2]), "looks" in sys.argv)
    else:
        print(__doc__)
