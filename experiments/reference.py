"""Reference only, not a rival: one normal network trained on all 30 words of a seed with every label, same recipe, scored on the same 5,000 clips. reference.py seed"""
import sys, time; from own import *; s = int(sys.argv[1]); t = time.time(); X, y, part, nC, spec, d_in, widths = parts("sound", s); f = ROOT / f"runs/ownone_sound_{s}.pt"; tr = part == 0
if not f.exists(): torch.save(fit_one("sound", X[tr], y[tr], nC, 70 * s + 69, widths, 70), f)
n = torch.load(f, map_location=DEV); d = torch.load(ROOT / f"runs/ffeat_sound_{s}.pt", map_location="cpu", mmap=True); torch.set_grad_enabled(False); hit = lambda x, t_: round(float((torch.cat([logits(spec, n, norm(q.to(DEV))) for q in x.split(500)]).argmax(1).cpu() == t_.cpu()).float().mean()) * 100, 1)
print(f"sound {s} | one network trained on everything with labels: {hit(d['xH'], d['YH'])} on the 5,000 scoring clips, {hit(X[tr][:5000], y[tr][:5000])} on its own training clips, {(time.time() - t) / 60:.0f} min", flush=True)
