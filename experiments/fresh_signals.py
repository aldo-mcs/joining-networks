"""One-time check, step 1: signals of the fresh networks. Pile from the training archive exactly as final.py picks it, scoring clips from the validation archive. Writes the file the frozen final.py reads.
fresh_signals.py seed | fresh_signals.py test (seed 1, old data only, nothing of the validation archive is scored)"""
import sys; arg = sys.argv[1]; seed = 1 if arg == "test" else int(arg); sys.argv = ["final.py", "sound", str(seed), "none"]; from final import *; torch.set_grad_enabled(False)
def fill(nets, rnd, spec, x):
    a, e = zip(*[layers([n], spec, x) for n in nets]); return dict(z=torch.cat([F.linear(h, n["W"][-1], n["b"][-1]) for h, n in zip(a, nets)], 1).cpu(), l=torch.cat([h.half().cpu() for h in a], 1), e=torch.cat([h.half().cpu() for h in e], 1), q=torch.cat([layers([n], spec, x)[1].half().cpu() for n in rnd], 1))
def number(seed, words):                                 # word name -> its number in this seed, the same rule as own.sound_parts, matched by NAME
    c = torch.load(ROOT / "data/cache_sound.pt")["words"]; pos = np.random.default_rng(5000 + seed).permutation(35); return {w: int(pos[c.index(w)]) for w in words}
X, y, part, nC, spec, d_in, widths = parts("sound", seed); m = nC // k; assert (ROOT / f"runs/own_sound_{seed}_10.pt").exists(), "no networks"; nets = networks("sound", seed, k); g = torch.Generator(DEV).manual_seed(77); rnd = [init_net(spec, d_in, widths, m, g) for _ in range(k)]
if arg == "test":
    old = torch.load(ROOT / "runs/ffeat_sound_1.pt", map_location="cpu", mmap=True); r = fill(nets, rnd, spec, old["xP"][:300].to(DEV)); print("same signals as the old file, largest gap:", {a: round(float((r[a].float() - old[a + "P"][:300].float()).abs().max()), 4) for a in "zle"}, "| sizes", {a: float(old[a + "P"][:300].float().abs().max()) for a in "zle"})
    c = torch.load(ROOT / "data/cache_sound.pt"); n = number(1, c["words"]); t = torch.tensor([n[c["words"][i]] for i in c["y"].tolist()]); print("same word numbers as before:", bool((t[t < 30] == y.cpu()).all())); sys.exit()
f = ROOT / f"runs/ffeat_sound_{seed}.pt"; assert not f.exists() and not list((ROOT / "runs").glob(f"final_sound_{seed}_*")), "this seed was already used"
c, v, a, b = [torch.load(ROOT / "data" / n) for n in ("cache_sound.pt", "cache_sound_val.pt", "codes_train.pt", "codes_val.pt")]; assert set(c["words"]) == set(v["words"]) and not set(a["code"]) & set(b["code"]), "words or voices do not fit"
n = number(seed, v["words"]); yv = torch.tensor([n[v["words"][i]] for i in v["y"].tolist()]); ok = (yv < 30).nonzero()[:, 0]; ok = ok[torch.randperm(len(ok), generator=torch.Generator().manual_seed(900 + seed))][:5000]; YH = yv[ok]; xH = v["X"][ok][:, None].expand(-1, 3, -1, -1).contiguous()
jp, _ = split(part, seed); out = dict(YP=y[jp].cpu(), YH=YH, xP=X[jp].cpu(), xH=xH, nC=nC)
for nm, x in (("P", X[jp]), ("H", xH.to(DEV))): out.update({q + nm: t for q, t in fill(nets, rnd, spec, x).items()})
told = float((out["zH"].view(len(YH), k, m)[torch.arange(len(YH)), YH // m].argmax(1) == YH % m).float().mean()) * 100; print("sound", seed, "| pile", len(jp), "| scoring clips", len(YH), "of", int((yv < 30).sum()), "| told which network:", round(told, 1), flush=True); assert told >= 90, "told is under 90, the words may not fit"; torch.save(out, f)
