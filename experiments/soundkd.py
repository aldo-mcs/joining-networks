"""The strongest copying rival (KD) I can train on an old sound practice set. No labels. One normal VGG11 learns from the ten full-size networks.
Teacher 'every': their label-free joint guesses (published grouping step on every layer, 128/4, the reading that passed the one-time sound check). Teacher 'raw': own scores as they are.
soundkd.py seed table            (processor) saves the teacher's table
soundkd.py seed every|raw warm|random      600 rounds, all 5,000 clips, 40 changed copies (shift in time, level) taught once and used in turn. warm = starts as network 1 with a solved last layer"""
import sys, time; seed, job_ = int(sys.argv[1]), sys.argv[2]; how = sys.argv[3] if len(sys.argv) > 3 else ""; sys.argv = ["final.py", "sound", str(seed), "none"]; from final import *; from theirs import epoch_sounds
job = job_; assert job in ("table", "every", "raw") and (job == "table" or how in ("warm", "random"))      # final.py has a 'job' of its own
assert seed in (1, 2, 21, 22, 23); SM = int(os.environ.get("SMALL", 0)); d = torch.load(f_, map_location="cpu", mmap=True); tf = ROOT / f"runs/soundteach_{seed}.pt"; y = d["YH"]
if job == "table":
    E, H = d["eP"].float(), d["eH"].float(); s = E.std(0); s = s + 1e-3 * s.mean(); q = Pile(E / s, H / s); G = q.mix(d["zP"].double().softmax(1), d["zH"].double().softmax(1), tau=4., dim=128)[1]; W, c, C = q.table; z = d["zH"].double().softmax(1).clamp(min=1e-12).log() + F.normalize((H / s).double() @ W - c, dim=1) @ C
    print("teacher at full size", round(float((G.argmax(1) == y).float().mean()) * 100, 1), "| from its bare table", round(float((z.argmax(1) == y).float().mean()) * 100, 1), "| largest gap", float((z.softmax(1) - G).abs().max())); torch.save(dict(s=s, W=W, c=c, C=C), tf); sys.exit()
spec, L = spec_vgg(), len(spec_vgg()) - 1; nets = torch.load(ROOT / f"runs/own_sound_{seed}_10.pt", map_location=DEV); x = d["xP"][:SM or None, :1].to(DEV); xH = d["xH"][:SM or None].to(DEV); y = y[:SM or None].to(DEV); n = len(x); bs = min(128, n); gen = torch.Generator(DEV).manual_seed(700 + seed); R, C_ = (2, 2) if SM else (600, 40); T = {a: v.to(DEV) for a, v in torch.load(tf).items()} if job == "every" else None
def teach(u):                                            # u: raw clips, three equal channels
    a, e = layers(nets, spec, u); D_ = W8[-1]; z = torch.cat([F.linear(a[:, i * D_:(i + 1) * D_], v["W"][-1], v["b"][-1]) for i, v in enumerate(nets)], 1)
    return z if T is None else (z.double().softmax(1).clamp(min=1e-12).log() + F.normalize((e / T["s"]).double() @ T["W"] - T["c"], dim=1) @ T["C"]).float()
with torch.no_grad():
    t = torch.cat([teach(q) for q in xH.split(250)]); print("teacher", job, "right on the scored clips", round(float((t.argmax(1) == y).float().mean()) * 100, 1), flush=True)
    copies = [x] + [epoch_sounds(x.expand(-1, 3, -1, -1).contiguous(), gen)[:, :1] for _ in range(C_ - 1)]; goal = [torch.cat([teach(q.expand(-1, 3, -1, -1).contiguous()) for q in c.split(250)]) for c in copies]; say(C_, "copies taught")
    if how == "warm": net = {a: [v.clone() for v in nets[0][a]] for a in ("W", "b")}; h = torch.cat([layers([nets[0]], spec, q.expand(-1, 3, -1, -1).contiguous())[0] for q in x.split(250)]); g0 = goal[0] - goal[0].mean(1, keepdim=True); W, b = lsq(h, g0); net["W"][-1], net["b"][-1] = W.T.float().contiguous(), b.float()
    else:
        net = init_net(spec, 3, W8, 30, gen)
        for W, b in zip(net["W"], net["b"]): lim = W[0].numel() ** -0.5; W.uniform_(-lim, lim, generator=gen); b.uniform_(-lim, lim, generator=gen)
ok = lambda v: round(float((torch.cat([logits(spec, v, norm(q)) for q in xH.split(250)]).argmax(1) == y).float().mean()) * 100, 1); print("start", ok(net), flush=True); ps = net["W"] + net["b"]; [p.requires_grad_(True) for p in ps]; opt = torch.optim.Adam(ps, lr=1e-3, weight_decay=5e-5, fused=DEV != "cpu"); torch.set_grad_enabled(True)
for ep in range(R):
    for g in opt.param_groups: g["lr"] = 1e-3 * min(1, (ep + 1) / 10) * (.01 + .99 * .5 * (1 + math.cos(math.pi * ep / R)))
    c, G = copies[ep % C_], goal[ep % C_]; perm = torch.randperm(n, device=DEV, generator=gen)
    for i in range(n // bs):
        j = perm[i * bs:(i + 1) * bs]
        with torch.autocast(DEV, torch.bfloat16): z = forward(spec, net, norm(c[j].expand(-1, 3, -1, -1).contiguous()))
        loss = F.kl_div(F.log_softmax(z.float() / 2, 1), F.softmax(G[j] / 2, 1), reduction="batchmean") * 4; opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if ep % 50 == 49 or ep == R - 1:
        with torch.no_grad(): print(f"KD {job} {how} seed {seed} round {ep + 1} loss {float(loss):.3f} | nobody says {ok(net)} | {time.time() - t0:.0f}s", flush=True)
torch.set_grad_enabled(False); net = {a: [v.detach() for v in net[a]] for a in ("W", "b")}; sig = lambda u: tuple(v.float().cpu() for v in layers([net], spec, u)); (LP, EP), (LH, EH) = sig(x.expand(-1, 3, -1, -1).contiguous()), sig(xH); Z = lambda a: F.linear(a, net["W"][-1].cpu(), net["b"][-1].cpu())
torch.save(dict(ZP=Z(LP), ZH=Z(LH), LP=LP, LH=LH, EP=EP, EH=EH, net={a: [v.cpu() for v in net[a]] for a in ("W", "b")}), ROOT / f"runs/soundkd_{job}_{how}{'_small' if SM else ''}_{seed}.pt"); say("saved")
