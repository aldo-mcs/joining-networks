"""Checks that join_networks.py (readable) and the research scripts in experiments/ are the same method.
compare_versions.py          two random networks, random pictures, no data needed (about a minute on the processor)
compare_versions.py seed k   the trained networks runs/vit_{seed}_{k}_*.pt, on part of the pile"""
import os, sys
os.environ.setdefault("JOIN_DEV", "cpu")
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments"))
import join_networks as new
import vit, vitsq, bare
from core import Pile
from vitdata import DEV, ROOT, owned, pictures
torch.set_grad_enabled(False)
SHARE, D = 0.19, 256
if len(sys.argv) > 2:
    seed, k = int(sys.argv[1]), int(sys.argv[2]); assert seed < 10
    x, _, part = pictures(seed); pile, fresh = x[part == 1][:1000], x[part == 2][:200]; own = owned(k)[:2]
    nets = [torch.load(ROOT / f"runs/vit_{seed}_{k}_{w}.pt", map_location=DEV) for w in range(2)]
else:
    g = torch.Generator().manual_seed(0); x = (torch.nn.functional.interpolate(torch.rand(500, 3, 8, 8, generator=g), size=(32, 32), mode="bilinear") * 255).to(torch.uint8).to(DEV)
    pile, fresh, own, nets = x[:400], x[400:], owned(4)[:2], [{n: v.to(DEV) for n, v in vit.init(1, 100, "cpu", g).items()} for _ in range(2)]
STUDY = 200
old, mine = [], []
order = pile[torch.randperm(len(pile), device=DEV, generator=torch.Generator(DEV).manual_seed(9))]
for net, o in zip(nets, own):
    N = vitsq.fold(net, o.to(DEV), True); old.append(vitsq.squeeze(N, vitsq.study(N, order[:STUDY]), order, D, SHARE, .3, True)); mine.append(new.shrink(net, o, pile, SHARE, D, study=STUDY))
    a, b = vitsq.small(old[-1], fresh, feat=True), torch.cat(new.run_small(mine[-1], fresh), 1); pl = [[s[n][0].shape[0] for s in mine[-1]["B"]] for n in ("q", "v", "up", "in")]
    print("same sizes in every block:", pl == [list(v) for v in old[-1]["pl"]], "| largest gap in the scores and last signals", f"{float((a - b).abs().max()):.1e}", "of", f"{float(a.abs().max()):.1f}", flush=True); assert pl == [list(v) for v in old[-1]["pl"]] and float((a - b).abs().max()) < 1e-2
Z, L = new.run_all(mine, pile); P = Pile(L, L[:2]); P.mix(Z.softmax(1), Z[:2].softmax(1), tau=10., dim=128); J = dict(nets=mine, table=new.grouping_table(L, Z)); K = dict(nets=[{n: v for n, v in q.items() if n != "pl"} for q in old], table=tuple(t.float() for t in P.table))
a, b = bare.joined(K, fresh), new.answer(J, fresh); print("grouped answers, largest gap", f"{float((a[1] - b[1]).abs().max()):.1e}", "| same picks", f"{float((a[1].argmax(1) == b[1].argmax(1)).float().mean()) * 100:.1f}%"); assert float((a[1] - b[1]).abs().max()) < 1e-2
s, w = bare.count(K, fresh), new.size_and_work(J); print("numbers and work, counted by the research script and by formula", [round(v, 6) for v in s], [round(v, 6) for v in w]); assert max(abs(p - q) for p, q in zip(s, w)) < 1e-9
print("both versions agree")
