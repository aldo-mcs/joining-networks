"""The copying rival (KD) on the shared mixed pile, scores only, never a label. One new normal network learns the average of the k networks' scores.
theirs: the authors' settings (150 rounds, AdamW 1e-3, penalty 1e-4, batch 128, softness 2, crop + flip + their picture changes, 80% of the pile, last round kept).
strong: my own attempt to make it as good as I can (all of the pile, more rounds, CutMix, warm-up and cosine). vitkd.py seed k theirs|strong|strongown
strongown: the same, but the teacher is each network's own scores as they are, which scores higher here than the published average.
strongwarm: strongown, but the new network starts as a copy of network 1 (as KF-Gradient does)."""
import sys, time; from vitdata import *; from theirs import epoch_pictures
seed, k, kind = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; torch.set_float32_matmul_precision("high"); FEW = int(os.environ.get("FEW", 0)); STEPS = int(os.environ.get("STEPS", 5000))      # FEW: only so many pictures of the pile (the same ones as in fewpics.py), with STEPS training steps
X, y, part = pictures(seed); P = X[part == 1]; SRC = os.environ.get("SRC", ""); P = cifar(10)[0] if SRC == "cifar10" else P      # SRC=cifar10: unrelated pictures, the same ones as in fewpics.py
P = P[torch.randperm(len(P), generator=torch.Generator("cpu").manual_seed(9)).to(DEV)[:FEW]] if FEW else P; ps = [torch.load(ROOT / f"runs/vit_{seed}_{k}_{w}.pt", map_location=DEV) for w in range(k)]; Tn = {n: torch.cat([p[n] for p in ps]) for n in ps[0]}
f = ROOT / f"runs/vitkd_{seed}_{k}_{kind}{f'_few{FEW}' if FEW else ''}{SRC}.pt"; tmp = f.with_suffix(".part"); strong = kind.startswith("strong"); S_ = int(os.environ.get("JOIN_SMALL", 0)); P = P[:S_] if S_ else P; R = 2 if S_ else 600 if strong else 150; gen = torch.Generator(DEV).manual_seed(900000 + 100 * seed + k); p = vit.init(1, 100, DEV, gen); p = {a: v.clone() for a, v in ps[0].items()} if kind == "strongwarm" else p; x = P if strong else P[torch.randperm(len(P), device=DEV, generator=gen)[:len(P) * 4 // 5]]; n, bs, first, t0 = len(x), min(128, len(x)), 0, time.time(); R = -(-STEPS // (n // bs)) if FEW and not S_ else R; SAY = max(1, R // 5) if FEW else 50
own = owned(k); as_is = lambda z: torch.cat([z[i][:, o.to(DEV)] for i, o in enumerate(own)], 1); teach = lambda b: (as_is if kind in ("strongown", "strongwarm") else lambda z: z.mean(0))(vit.forward(Tn, vit.words(b)[None].expand(k, -1, -1, -1)).float()); xs, ys = X[part == 2][:S_ or None], y[part == 2][:S_ or None]; right = lambda q: "not scored, fresh set" if not len(xs) else round(float((run(q, xs)[0].argmax(1) == ys).float().mean()) * 100, 1)
if tmp.exists(): d = torch.load(tmp); p, first = d["p"], d["round"]
for v in p.values(): v.requires_grad_(True)
opt = torch.optim.AdamW(p.values(), lr=1e-3, weight_decay=1e-4, fused=True)
if first: opt.load_state_dict(d["opt"])
for ep in range(first, R):
    gen.manual_seed(77000 + ep); xe = epoch_pictures(x, gen); perm = torch.randperm(n, device=DEV, generator=gen)
    if strong: [g.__setitem__("lr", 1e-3 * min(1, (ep + 1) / max(1, min(10, R // 10))) * (.01 + .99 * .5 * (1 + math.cos(math.pi * ep / R)))) for g in opt.param_groups]
    for i in range(n // bs):
        b = n100(xe[perm[i * bs:(i + 1) * bs]])
        if strong and ep % 2: b, _ = cutmix(b, torch.zeros(bs, dtype=torch.long, device=DEV), 2, gen, 0)
        with torch.autocast(DEV, torch.bfloat16):
            with torch.no_grad(): q = teach(b)
            z = vit.forward(p, vit.words(b)[None])[0]
        loss = F.kl_div(F.log_softmax(z.float() / 2, 1), F.softmax(q / 2, 1), reduction="batchmean") * 4; opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if ep % SAY == SAY - 1 or ep == R - 1: o = {a: v.detach() for a, v in p.items()}; torch.save(dict(p=o, opt=opt.state_dict(), round=ep + 1), str(tmp) + "x"); os.replace(str(tmp) + "x", tmp); print(kind, "round", ep + 1, "loss", round(float(loss), 3), "| nobody says", right(o), f"| {time.time() - t0:.0f}s", flush=True)
torch.save({a: v.detach().cpu() for a, v in p.items()}, f); os.remove(tmp)
