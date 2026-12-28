"""One text network on its own categories only: Adam, warm-up, cosine, label smoothing .1, as for the pictures but without picture changes. texttrain.py seed k which [rounds]"""
import sys, time; from textvit import *; seed, k, w = map(int, sys.argv[1:4]); R = int(sys.argv[4]) if len(sys.argv) > 4 else 10; SM = int(os.environ.get("SMALL", 0)); f = ROOT / f"runs/text2_{seed}_{k}_{w}{'_small' if SM else ''}.pt"; tmp = f.with_suffix(".part"); torch.set_float32_matmul_precision("high")
if f.exists(): print("already there", f.name); sys.exit()
X, y, part = texts(seed); own = owned(k)[w].to(DEV); m = (part == 0) & torch.isin(y, own); x, t = X[m], y[m]; x, t = (x[:SM], t[:SM]) if SM else (x, t); n, bs, lr, low = len(x), 128, 1e-3, 1e-5; s0 = 10000 * seed + 100 * k + w + 7; gen = torch.Generator(DEV).manual_seed(s0); p = init(DEV, gen); first = 0
if tmp.exists(): d = torch.load(tmp); p, first = d["p"], d["round"]
for v in p.values(): v.requires_grad_(True)
opt = torch.optim.Adam(p.values(), lr=lr, weight_decay=5e-5, fused=DEV == "cuda"); S = n // bs; total = R * S; sc = (part == 2) & torch.isin(y, own); t0 = time.time()
if first: opt.load_state_dict(d["opt"])
print(f"text network {w} of {k}, set {seed}: {n} texts, {len(own)} categories, from round {first}", flush=True)
for ep in range(first, R):
    gen.manual_seed(s0 * 1000 + ep); perm = torch.randperm(n, device=DEV, generator=gen); tot = 0
    for i in range(S):
        q = ep * S + i; r = q / S; [g.update(lr=lr * r if r < 1 else low + (lr - low) * .5 * (1 + math.cos(math.pi * (r - 1) / (R - 1)))) for g in opt.param_groups]; j = perm[i * bs:(i + 1) * bs]
        with torch.autocast(DEV, torch.bfloat16): z = forward(p, x[j])
        loss = F.cross_entropy(z.float(), t[j], label_smoothing=.1); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot = tot + loss.detach()
    o = {a: v.detach() for a, v in p.items()}; torch.save(dict(p=o, opt=opt.state_dict(), round=ep + 1), str(tmp) + "x"); os.replace(str(tmp) + "x", tmp); z = run(o, X[sc]) if sc.any() else None
    print(f"round {ep + 1} loss {float(tot) / S:.3f} | " + (f"own categories, own answers only {float((own[z[:, own].argmax(1)] == y[sc]).float().mean()) * 100:.1f}" if sc.any() else "fresh set, not scored") + f" | {time.time() - t0:.0f}s", flush=True)
torch.save({a: v.detach().cpu() for a, v in p.items()}, f); os.remove(tmp); print("saved", f.name, flush=True)
