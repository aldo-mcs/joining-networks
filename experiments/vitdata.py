"""Pictures for the published transformer test. Training file only. Categories are renumbered so that network i owns a run of neighbours."""
from lib import *; import vit
M100, S100 = (torch.tensor(v, device=DEV).view(1, 3, 1, 1) for v in ([0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761])); n100 = lambda x: (x.float() / 255 - M100) / S100
def pictures(seed):  # part 0 trains the networks (400 a category), 1 is the unlabeled pile (50), 2 scores (50)
    X, y0 = cifar(100); rng = np.random.default_rng(7000 + seed); pos = torch.as_tensor(rng.permutation(100), device=DEV); y = pos[y0]; part = torch.zeros(len(y), dtype=torch.long, device=DEV)
    if seed >= 10: part[torch.as_tensor(rng.permutation(len(y))[:5000], device=DEV)] = 1; return X, y, part      # fresh sets: a plain random pile, not evened, everything else trains. NO scoring pictures (part 2 is empty)
    for c in range(100): i = (y == c).nonzero()[:, 0]; i = i[torch.as_tensor(rng.permutation(500), device=DEV)]; part[i[:50]] = 1; part[i[50:100]] = 2
    return X, y, part
def owned(k): return [torch.as_tensor(a) for a in np.array_split(np.arange(100), k)]      # sizes as in the authors' code (6 networks: 17 17 17 17 16 16)
def run(p, x, bs=500):                                   # scores of a stack of networks for raw pictures x: k, pictures, 100
    with torch.no_grad(): return torch.cat([vit.forward(p, vit.words(n100(b))[None].expand(p["pos"].shape[0], -1, -1, -1)).float() for b in x.split(bs)], 1)
