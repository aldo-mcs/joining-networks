"""One transformer with the authors' recipe, saved every 25 rounds so a stop costs little. vittrain.py seed k which [rounds]"""
import sys, time; from vitdata import *; from theirs import epoch_pictures
seed, k, w = map(int, sys.argv[1:4]); R = {1: 400, 2: 250, 4: 225, 6: 200}[k]; f = ROOT / f"runs/vit_{seed}_{k}_{w}.pt"; tmp = f.with_suffix(".part"); torch.set_float32_matmul_precision("high")
if f.exists(): print("already there", f.name); sys.exit()
X, y, part = pictures(seed); m = (part == 0) & torch.isin(y, owned(k)[w].to(DEV)); x, t = X[m], y[m]; n, bs, lr, low = len(x), 128, 1e-3, 1e-5; s0 = 10000 * seed + 100 * k + w; gen = torch.Generator(DEV).manual_seed(s0); p = vit.init(1, 100, DEV, gen); first = 0
if tmp.exists(): d = torch.load(tmp); p, first = d["p"], d["round"]
for v in p.values(): v.requires_grad_(True)
opt = torch.optim.Adam(p.values(), lr=lr, weight_decay=5e-5, fused=True)
if first: opt.load_state_dict(d["opt"])
own = owned(k)[w].to(DEV); sc = (part == 2) & torch.isin(y, own); t0 = time.time(); print(f"network {w} of {k}, set {seed}: {n} pictures, {len(own)} categories, from round {first}", flush=True)
for ep in range(first, R):
    gen.manual_seed(s0 * 1000 + ep); xe = epoch_pictures(x, gen); perm = torch.randperm(n, device=DEV, generator=gen); tot = 0
    for g in opt.param_groups: g["lr"] = lr * ep / 5 if ep <= 5 else low + (lr - low) * .5 * (1 + math.cos(math.pi * (ep - 6) / R))
    for i in range(n // bs):
        j = perm[i * bs:(i + 1) * bs]; b = n100(xe[j]); q = F.one_hot(t[j], 100).float() * .9 + .1 / 100
        if 5 <= ep < R * .95: b, q = cutmix(b, t[j], 100, gen, .1)
        with torch.autocast("cuda", torch.bfloat16): z = vit.forward(p, vit.words(b)[None])[0]
        loss = -(q * F.log_softmax(z.float(), 1)).sum(1).mean(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot = tot + loss.detach()
    if ep % 25 == 24 or ep == R - 1:
        o = {a: v.detach() for a, v in p.items()}; torch.save(dict(p=o, opt=opt.state_dict(), round=ep + 1), str(tmp) + "x"); os.replace(str(tmp) + "x", tmp)
        if not sc.any(): print(f"round {ep + 1} loss {float(tot) / (n // bs):.3f} | fresh set, not scored | {time.time() - t0:.0f}s", flush=True); continue
        z = run(o, X[sc])[0]
        print(f"round {ep + 1} loss {float(tot) / (n // bs):.3f} | own categories, own answers only {float((own[z[:, own].argmax(1)] == y[sc]).float().mean()) * 100:.1f}, any answer {float((z.argmax(1) == y[sc]).float().mean()) * 100:.1f} | {time.time() - t0:.0f}s", flush=True)
torch.save({a: v.detach().cpu() for a, v in p.items()}, f); os.remove(tmp); print("saved", f.name, flush=True)
