"""Spoken words -> 32 x 32 log-mel pictures (bytes), read straight from the archive, nothing unpacked to disk. Run with python -I. usage: soundprep.py archive.tar.gz out.pt [first N only]"""
import io, sys, tarfile, time, wave; import numpy as np, torch
src, out, N = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 9; t0 = time.time(); SR, WIN, HOP, MEL = 16000, 1024, 500, 32
def bank():                                              # triangular mel filters, 60 to 7600 Hz
    mel = lambda f: 2595 * np.log10(1 + f / 700); inv = lambda m: 700 * (10 ** (m / 2595) - 1); p = inv(np.linspace(mel(60), mel(7600), MEL + 2)); f = np.linspace(0, SR / 2, WIN // 2 + 1); B = np.zeros((MEL, len(f)))
    for i in range(MEL): B[i] = np.clip(np.minimum((f - p[i]) / (p[i + 1] - p[i]), (p[i + 2] - f) / (p[i + 2] - p[i + 1])), 0, None)
    return torch.tensor(B / B.sum(1, keepdims=True), dtype=torch.float32)
B, win = bank(), torch.hann_window(WIN); X, y, who, words, bad, buf = [], [], [], [], 0, []; speakers = {}
def flush():
    global buf
    if buf: a = torch.from_numpy(np.stack(buf)).float() / 32768; s = torch.stft(a, WIN, HOP, window=win, center=True, return_complex=True).abs().pow(2)[:, :, :32]; m = torch.log10(B @ s + 1e-6); X.append(((m + 6) / 8 * 255).clamp(0, 255).round().byte()); buf = []      # fixed scale: 1e-6 to 1e2
with tarfile.open(src, "r|gz") as t:
    try:
        for f in t:
            p = f.name.replace("\\", "/").lstrip("./").split("/")
            if not f.isfile() or not p[-1].endswith(".wav") or "_nohash_" not in p[-1] or p[-2].startswith("_"): continue
            try:
                with wave.open(io.BytesIO(t.extractfile(f).read())) as w: assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2; a = np.frombuffer(w.readframes(SR), np.int16)
            except (AssertionError, wave.Error, EOFError): bad += 1; continue
            a = np.pad(a, ((SR - len(a)) // 2, SR - len(a) - (SR - len(a)) // 2)); buf.append(a)
            if p[-2] not in words: words.append(p[-2])
            y.append(words.index(p[-2])); who.append(speakers.setdefault(p[-1].split("_")[0], len(speakers)))
            if len(buf) == 512: flush()
            if len(y) >= N: break
    except (EOFError, tarfile.ReadError) as e: print("archive ended early:", type(e).__name__)
flush(); X = torch.cat(X); torch.save(dict(X=X, y=torch.tensor(y), who=torch.tensor(who), words=words), out)
print(f"{len(y)} clips, {len(words)} words, {len(speakers)} speakers, {bad} unreadable, {time.time() - t0:.0f}s | bytes at the floor {float((X == 0).float().mean()) * 100:.1f}%, at the top {float((X == 255).float().mean()) * 100:.2f}%, average {float(X.float().mean()):.0f}, spread {float(X.float().std()):.0f}")
