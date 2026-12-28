"""The published JOINING method on a fresh sound set: ten networks grouped into one of the normal widths, read on the last layer in every way the other rivals are. kfsound.py seed"""
import sys; s_ = sys.argv[1]; sys.argv = ["final.py", "sound", s_, "none"]; from final import *; torch.set_grad_enabled(False); seed = int(s_)
import lib
def add(self, X, T, part):                               # the same sums as lib.Sums.add, T'T in slices of rows: the whole of it did not fit on the card
    G, C, t = (X.T @ X).double(), (X.T @ T).double(), sum((c.double() ** 2).sum(0) for c in T.split(20_000)); self.p[part] = [G, C, t] if self.p[part] is None else [a + b for a, b in zip(self.p[part], (G, C, t))]
def same():                                              # proof on random numbers that nothing changes
    g = torch.Generator(DEV).manual_seed(0); X, T = torch.randn(50_000, 30, device=DEV, generator=g), torch.randn(50_000, 40, device=DEV, generator=g); a, b = lib.Sums(), lib.Sums(); a.add(X, T, 0); add(b, X, T, 0); return max(float(((u - v).abs() / u.abs().clamp(min=1e-9)).max()) for u, v in zip(a.p[0], b.p[0]))
gap = same(); assert gap < 1e-12, gap; lib.Sums.add = add
_, _, _, nC, spec, d_in, widths = parts("sound", seed); m = nC // k; nets = networks("sound", seed, k); d = torch.load(f_, map_location="cpu", mmap=True); X = [d["xP"].to(DEV), d["xH"].to(DEV)]; ZP = d["zP"].float(); sc = scorer(d["YH"], m); fitx = norm(X[0][:2000]); out = {}; full = cost(spec, d_in, widths, nC)
for lam in (None, 10.0):
    new = [rebuild(spec, nets, fitx, widths, "kf", gen=torch.Generator(DEV).manual_seed(seed), lam=lam)]; w = [v.shape[0] for v in new[0]["W"][:-1]]; assert cost(spec, d_in, w, nC) == full, (w, widths)
    (SP, EP), (SH, EH) = [[v.float().cpu() for v in layers(new, spec, x, True)] for x in X]; W, b = lsq(SP, ZP); zP, zH = SP.double() @ W + b, SH.double() @ W + b; r = {"raw": sc(zH)}; PP, PH = start(zP, zH); r["evened out"] = sc(PH); P = Pile(SP, SH)
    for dim, tau in ((128, 4.), (256, 8.), (128, 8.), (20, 2.)):
        for nm, a, h in (("evened", PP, PH), ("raw", zP.softmax(1), zH.softmax(1))): q_, h_ = P.mix(a, h, tau=tau, dim=dim); r[f"{dim} {tau:.0f} {nm}"] = sc(h_); W, b = lsq(SP, q_); r[f"{dim} {tau:.0f} {nm}, ridge"] = sc(SH.double() @ W + b)
    nm_ = sum(w); s = EP.std(0); s = s + 1e-3 * s.mean(); q_, _ = Pile(EP[:, :nm_] / s[:nm_], EH[:, :nm_] / s[:nm_]).mix(zP.softmax(1), zH.softmax(1), tau=4., dim=128); W, b = lsq(EP / s, q_); see = sc((EH / s).double() @ W + b); best = max(r, key=lambda a: r[a][0]); out[str(lam)] = dict(rows=r, every_layer_only_to_see=see)
    print(f"sound {seed} | grouped (KF), smoothing {lam} | raw {r['raw'][0]}, told {r['raw'][2]} | best of 18 rows {r[best][0]} ({best}) | every layer of it, only to see {see[0]}  {time.time() - t0:.0f}s", flush=True)
json.dump(out, open(ROOT / f"runs/kfsound_{seed}.json", "w"))
