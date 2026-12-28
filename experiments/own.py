"""Networks, pile and held-out inputs for the 'who should answer' track. 80% trains the networks, 10% is the unlabeled pile, 10% is held out for scoring.
usage: own.py text|pics seed k [one]   (trains and saves; also saves every network's signals on the pile and held-out inputs)"""
import json, sys, time; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
from lib import *

def sound_parts(seed):                               # 30 of the 35 words, split by speaker: 80% trains, 10% pile, 10% held out
    d = torch.load(ROOT / "data/cache_sound.pt"); rng = np.random.default_rng(5000 + seed); pos = torch.as_tensor(rng.permutation(35)); y = pos[d["y"]]; sp = torch.as_tensor(rng.permutation(int(d["who"].max()) + 1))[d["who"]]; S = int(sp.max()) + 1; part = (sp < S // 10).long() + 2 * ((sp >= S // 10) & (sp < 2 * (S // 10))).long(); u = y < 30
    return d["X"][u][:, None].expand(-1, 3, -1, -1).contiguous().to(DEV), y[u].to(DEV), part[u].to(DEV), 30, spec_vgg(), 3, widths_vgg()

def parts(kind, seed):
    if kind == "sound": return sound_parts(seed)
    pics = kind == "pics"; X, y0 = cifar(100) if pics else news(); nC = 100 if pics else 20; rng = np.random.default_rng(5000 + seed)
    pos = torch.as_tensor(rng.permutation(nC), device=DEV); y = pos[y0]; part = torch.zeros(len(y), dtype=torch.long, device=DEV)
    for c in range(nC): i = (y == c).nonzero()[:, 0]; i = i[torch.as_tensor(rng.permutation(len(i)), device=DEV)]; n = len(i) // 10; part[i[:n]] = 1; part[i[n:2 * n]] = 2
    return X, y, part, nC, *((spec_vgg(), 3, widths_vgg()) if pics else (spec_mlp(), 512, [1024] * 3))

def fit_one(kind, x, y, n_out, seed, widths, epochs):
    if kind == "pics":
        from theirs import train_theirs
        return train_theirs(widths, n_out, x, y, seed, epochs=epochs)
    if kind == "sound":
        from theirs import train_theirs, epoch_sounds
        return train_theirs(widths, n_out, x, y, seed, epochs=70, change=epoch_sounds)
    return train(spec_mlp(), 512, widths, n_out, x, y, seed, pictures=False, epochs=30, drop=0.3, wd=1e-2, bs=128 if n_out > 4 else 64)

def networks(kind, seed, k, epochs=100):
    X, y, part, nC, spec, d_in, widths = parts(kind, seed); m = nC // k; f = ROOT / f"runs/own_{kind}_{seed}_{k}.pt"; tr = part == 0
    if f.exists(): return torch.load(f, map_location=DEV)
    nets = []
    for i in range(k):                                   # a network at chance on its OWN training inputs has collapsed: next seed, at most 3 tries, every collapse printed (OPENING-RULES.md)
        x_, y_ = X[tr & (y // m == i)], y[tr & (y // m == i)] % m
        for a in range(3):
            with torch.enable_grad(): n = fit_one(kind, x_, y_, m, 70 * seed + i + 1000 * a, widths, epochs)
            with torch.no_grad(): own_ = float((torch.cat([logits(spec, n, norm(q) if kind != "text" else q) for q in x_.split(500)]).argmax(1) == y_).float().mean())
            print(f"  {kind} {seed} network {i} try {a + 1}: right on its own training inputs {own_ * 100:.1f}" + (" COLLAPSED" if own_ < 1.5 / m else ""), flush=True)
            if own_ >= 1.5 / m: break
        nets.append(n)
    torch.save(nets, f); return nets

def signals(kind, seed, k):                          # last hidden signals and scores of each network, for pile (P) and held-out (H)
    f = ROOT / f"runs/ownsig_{kind}_{seed}_{k}.pt"
    if f.exists(): return torch.load(f, map_location=DEV)
    nets = networks(kind, seed, k); X, y, part, nC, spec, *_ = parts(kind, seed); L = len(spec) - 1; prep = norm if kind == "pics" else (lambda x: x); d = dict(nC=nC, k=k)
    torch.set_grad_enabled(False)
    for nm, p in (("P", 1), ("H", 2)):
        x = prep(X[part == p]); h = [torch.cat([forward(spec, n, b, upto=L).flatten(1) for b in batches(x, 500)]) for n in nets]
        d["F" + nm], d["Z" + nm], d["y" + nm], d["X" + nm] = torch.cat(h, 1), torch.cat([F.linear(a, n["W"][L], n["b"][L]) for a, n in zip(h, nets)], 1), y[part == p], x.flatten(1)
    torch.save(d, f); return d

if __name__ == "__main__":
    kind, seed, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); t = time.time()
    if len(sys.argv) > 4:                            # the reference: one network trained on everything
        X, y, part, nC, spec, d_in, widths = parts(kind, seed); f = ROOT / f"runs/ownone_{kind}_{seed}.pt"
        if not f.exists(): torch.save(fit_one(kind, X[part == 0], y[part == 0], nC, 70 * seed + 69, widths, 100), f)
        x = X[part == 2]; print(kind, seed, "one network trained on everything", round(float((logits(spec, torch.load(f), norm(x) if kind == "pics" else x).argmax(1) == y[part == 2]).float().mean()) * 100, 1), f"{time.time() - t:.0f}s")
    d = signals(kind, seed, k); m = d["nC"] // k; Z, y = d["ZH"], d["yH"]; told = (Z.view(len(Z), k, m)[torch.arange(len(y)), y // m].argmax(1) == y % m).float().mean()
    print(kind, seed, k, f"pile {len(d['yP'])}, held out {len(y)}, told {told * 100:.1f}, raw {(Z.argmax(1) == y).float().mean() * 100:.1f}, {time.time() - t:.0f}s", flush=True)
