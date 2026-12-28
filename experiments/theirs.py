"""The authors' VGG11 training recipe for split CIFAR pictures, rebuilt from their MIT-licensed code (vgg_hyperparams.py, vgg_generic_train.py,
cifar_train_utils.py). PyTorch's default starting weights, Adam with 5e-5 weight penalty on everything, learning rate 1e-3 with a 5-epoch warm-up
then a cosine to 1e-5, batch 128, label smoothing 0.1, crop + flip + the 25 CIFAR-10 policies, CutMix on every batch from epoch 5 to the end.
Differences: half-precision arithmetic, the last network is kept (theirs keeps the best epoch on the TEST pictures), 10% of the pictures held out."""
from lib import *
GRAY = torch.tensor([0.299, 0.587, 0.114], device=DEV).view(1, 3, 1, 1)
r10 = lambda a, b: [a + (b - a) * i / 9 for i in range(10)]
MAG = dict(shearX=r10(0, .3), shearY=r10(0, .3), translateX=r10(0, 150 / 331), translateY=r10(0, 150 / 331), rotate=r10(0, 30), posterize=[round(v) for v in r10(8, 4)],
           solarize=r10(256, 0), **{k: r10(0, .9) for k in ("color", "contrast", "sharpness", "brightness")}, **{k: [0] * 10 for k in ("autocontrast", "equalize", "invert")})
POL = [(.1, "invert", 7, .2, "contrast", 6), (.7, "rotate", 2, .3, "translateX", 9), (.8, "sharpness", 1, .9, "sharpness", 3), (.5, "shearY", 8, .7, "translateY", 9), (.5, "autocontrast", 8, .9, "equalize", 2),
       (.2, "shearY", 7, .3, "posterize", 7), (.4, "color", 3, .6, "brightness", 7), (.3, "sharpness", 9, .7, "brightness", 9), (.6, "equalize", 5, .5, "equalize", 1), (.6, "contrast", 7, .6, "sharpness", 5),
       (.7, "color", 7, .5, "translateX", 8), (.3, "equalize", 7, .4, "autocontrast", 8), (.4, "translateY", 3, .2, "sharpness", 6), (.9, "brightness", 6, .2, "color", 8), (.5, "solarize", 2, 0., "invert", 3),
       (.2, "equalize", 0, .6, "autocontrast", 0), (.2, "equalize", 8, .6, "equalize", 4), (.9, "color", 9, .6, "equalize", 6), (.8, "autocontrast", 4, .2, "solarize", 8), (.1, "brightness", 3, .7, "color", 0),
       (.4, "solarize", 5, .9, "autocontrast", 3), (.9, "translateY", 9, .7, "translateY", 9), (.9, "autocontrast", 2, .8, "solarize", 3), (.8, "equalize", 8, .1, "invert", 3), (.7, "translateY", 9, .9, "autocontrast", 1)]

def warp(x, a, b, c, d, e, f, mode):                # output (u, v) reads input (a u + b v + c, d u + e v + f), measured in pixels from the corner; empty parts are grey 128
    n, o = len(x), torch.ones(len(x), device=DEV); t = [v if torch.is_tensor(v) else o * v for v in (a, b, c, d, e, f)]; p = torch.arange(32, device=DEV) + 0.5
    v, u = torch.meshgrid(p, p, indexing="ij"); s = lambda q: q.view(-1, 1, 1)
    g = torch.stack([s(t[0]) * u + s(t[1]) * v + s(t[2]), s(t[3]) * u + s(t[4]) * v + s(t[5])], -1) / 16 - 1
    return (F.grid_sample(x - 128, g, mode=mode, padding_mode="zeros", align_corners=False) + 128).round().clamp(0, 255)

def equalize(x):
    n = len(x) * 3; q = x.long().view(n, -1); h = torch.zeros(n, 256, dtype=torch.long, device=DEV).scatter_add_(1, q, torch.ones_like(q))
    last = 255 - (h.flip(1) > 0).long().argmax(1); step = (1024 - h.gather(1, last[:, None])[:, 0]) // 255; ok = (step > 0) & ((h > 0).sum(1) > 1); st = step.clamp(min=1)[:, None]
    lut = ((st // 2 + h.cumsum(1) - h) // st).clamp(max=255); return torch.where(ok[:, None], lut.gather(1, q), q).float().view_as(x)

def op(name, x, m, gen):
    s = (torch.randint(0, 2, (len(x),), device=DEV, generator=gen) * 2 - 1).float() * m; f = (1 + s).view(-1, 1, 1, 1); mix = lambda base: (base + f * (x - base)).round().clamp(0, 255)
    if name == "shearX": return warp(x, 1, s, 0, 0, 1, 0, "bicubic")
    if name == "shearY": return warp(x, 1, 0, 0, s, 1, 0, "bicubic")
    if name == "translateX": return warp(x, 1, 0, s * 32, 0, 1, 0, "nearest")
    if name == "translateY": return warp(x, 1, 0, 0, 0, 1, s * 32, "nearest")
    if name == "rotate": c, z = math.cos(math.radians(m)), math.sin(math.radians(m)); return warp(x, c, -z, 16 - 16 * c + 16 * z, z, c, 16 - 16 * z - 16 * c, "nearest")
    if name == "color": return mix((x * GRAY).sum(1, keepdim=True).round())
    if name == "contrast": return mix((x * GRAY).sum(1, keepdim=True).round().mean((2, 3), keepdim=True).round())
    if name == "brightness": return mix(torch.zeros_like(x))
    if name == "sharpness":
        k = torch.ones(3, 1, 3, 3, device=DEV); k[:, :, 1, 1] = 5; b = x.clone(); b[:, :, 1:-1, 1:-1] = F.conv2d(x, k / 13, groups=3).round(); return mix(b)
    if name == "posterize": q = 2 ** (8 - m); return (x // q) * q
    if name == "solarize": return torch.where(x < m, x, 255 - x)
    if name == "invert": return 255 - x
    if name == "autocontrast": lo, hi = x.amin((2, 3), keepdim=True), x.amax((2, 3), keepdim=True); return torch.where(hi > lo, ((x - lo) * 255 / (hi - lo).clamp(min=1)).floor().clamp(0, 255), x)
    return equalize(x)

def epoch_pictures(x, gen):                         # a whole epoch at once: crop (black border), flip, then one random policy per picture
    n = len(x); f = torch.rand(n, device=DEV, generator=gen) < 0.5; out = torch.empty_like(x); r = torch.arange(32, device=DEV)
    ox, oy = (torch.randint(0, 9, (n, 1), device=DEV, generator=gen) for _ in range(2)); who = torch.randint(0, 25, (n,), device=DEV, generator=gen)
    for p, (p1, o1, m1, p2, o2, m2) in enumerate(POL):
        i = (who == p).nonzero()[:, 0]
        if not len(i): continue                 # with very few pictures a policy may get none
        z = F.pad(x[i], (4, 4, 4, 4)); c = torch.arange(len(i), device=DEV)
        z = z[c.view(-1, 1, 1, 1), torch.arange(3, device=DEV).view(1, 3, 1, 1), (oy[i] + r).view(-1, 1, 32, 1), (ox[i] + r).view(-1, 1, 1, 32)]; z = torch.where(f[i].view(-1, 1, 1, 1), z.flip(3), z).float()
        for q, o, m in ((p1, o1, m1), (p2, o2, m2)):
            z = torch.where((torch.rand(len(i), device=DEV, generator=gen) < q).view(-1, 1, 1, 1), op(o, z, MAG[o][m], gen), z)
        out[i] = z.to(torch.uint8)
    return out

def epoch_sounds(x, gen):                           # for spoken words: shift in time by up to 1/8 second (silence fills the gap) and a small change of level
    n = len(x); r = torch.arange(32, device=DEV) + torch.randint(-4, 5, (n, 1), device=DEV, generator=gen); ok = (r >= 0) & (r < 32); z = torch.gather(x, 3, r.clamp(0, 31).view(n, 1, 1, 32).expand(n, 3, 32, 32)) * ok.view(n, 1, 1, 32)
    return (z.float() + torch.randint(-20, 21, (n, 1, 1, 1), device=DEV, generator=gen)).clamp(0, 255).to(torch.uint8)

def train_theirs(widths, n_out, x, y, seed, epochs=200, bs=128, lr=1e-3, low=1e-5, wd=5e-5, log=None, change=None):
    gen = torch.Generator(DEV).manual_seed(seed); spec = spec_vgg(); L = len(spec); net = init_net(spec, 3, widths, n_out, gen)
    for W, b in zip(net["W"], net["b"]): lim = W[0].numel() ** -0.5; W.uniform_(-lim, lim, generator=gen); b.uniform_(-lim, lim, generator=gen)
    for l in range(L - 1): net["W"][l] = net["W"][l].contiguous(memory_format=torch.channels_last)
    ps = net["W"] + net["b"]; [p.requires_grad_(True) for p in ps]
    opt = torch.optim.Adam(ps, lr=lr, weight_decay=wd, fused=True); scaler = torch.amp.GradScaler("cuda"); n = len(x)
    for ep in range(epochs):
        for g in opt.param_groups: g["lr"] = lr * ep / 5 if ep <= 5 else low + (lr - low) * 0.5 * (1 + math.cos(math.pi * (ep - 6) / epochs))
        xe = (change or epoch_pictures)(x, gen); perm = torch.randperm(n, device=DEV, generator=gen); tot = 0
        for i in range(n // bs):
            j = perm[i * bs:(i + 1) * bs]; xb = norm(xe[j]).contiguous(memory_format=torch.channels_last); t = F.one_hot(y[j], n_out).float() * 0.9 + 0.1 / n_out
            if ep >= 5: xb, t = cutmix(xb, y[j], n_out, gen, 0.1)
            with torch.autocast("cuda", dtype=torch.float16): z = forward(spec, net, xb)
            loss = -(t * F.log_softmax(z.float(), 1)).sum(1).mean(); opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tot = tot + loss.detach()
        if log and ep % 20 == 19: print(log, "epoch", ep + 1, "loss", round(float(tot) / (n // bs), 3), flush=True)
    return dict(W=[p.detach().contiguous(memory_format=torch.contiguous_format) for p in net["W"]], b=[p.detach() for p in net["b"]])

if __name__ == "__main__":                           # hand checks, then speed
    import time; g = torch.Generator(DEV).manual_seed(0); X, y = cifar(10); x = X[:256].float()
    for o in ("shearX", "shearY", "translateX", "translateY", "rotate", "color", "contrast", "sharpness", "brightness"): assert (op(o, x, 0.0, g) - x).abs().max() <= 1, o   # strength 0 changes nothing
    assert torch.equal(op("invert", op("invert", x, 0, g), 0, g), x) and torch.equal(op("posterize", x, 8, g), x) and torch.equal(op("solarize", x, 256, g), x) and torch.equal(op("solarize", x, 0, g), 255 - x)
    t = warp(x, 1, 0, 3, 0, 1, 0, "nearest"); assert torch.equal(t[:, :, :, :-3], x[:, :, :, 3:]) and (t[:, :, :, -3:] == 128).all()   # reads 3 pixels to the right, grey fills the gap
    q90 = warp(x, 0, -1, 32, 1, 0, 0, "nearest"); assert torch.equal(q90, torch.rot90(x, 1, (2, 3)))                                 # the rotation formula at 90 degrees, counter-clockwise like theirs
    e = equalize(x)                                                                                                                 # against the plain loop version of the library routine
    for i, c in ((0, 0), (7, 1), (100, 2)):
        h = np.bincount(X[i, c].cpu().numpy().ravel(), minlength=256); nz = h[h > 0]; step = int(nz.sum() - nz[-1]) // 255; v = X[i, c].cpu().numpy()
        if len(nz) > 1 and step: s, lut = step // 2, []; [(lut.append(min(s // step, 255)), s := s + int(h[k])) for k in range(256)]; v = np.array(lut)[v]
        assert np.array_equal(e[i, c].cpu().numpy(), v)
    a = op("autocontrast", x, 0, g); assert (a.amin((2, 3)) == 0).all() and (a.amax((2, 3)) >= 254).all()
    torch.cuda.synchronize(); t0 = time.time(); epoch_pictures(X[:22500], g); torch.cuda.synchronize(); t1 = time.time(); m = y < 5; train_theirs(widths_vgg(), 10, X[m][:22500], y[m][:22500], 0, epochs=6); torch.cuda.synchronize()
    print("all picture-change checks passed | seconds: one epoch of picture changes", round(t1 - t0, 2), "| one epoch of training", round((time.time() - t1) / 6, 2))
