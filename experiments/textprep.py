"""Second text try (rule of 26 Dec). Word pieces learned from AG News only, then the first 64 pieces of every DBPedia TRAINING text. The val and test files are not opened. textprep.py"""
import sys, re, time, collections, heapq; import numpy as np, torch, pyarrow.parquet as pq, pyarrow.csv as pc; from pathlib import Path; ROOT = Path(__file__).resolve().parent.parent; t0 = time.time(); V, LEN = 2000, 64
split = lambda t: re.findall(r"[a-z0-9]+|[^\sa-z0-9]", t.lower())
cnt = collections.Counter()
for t in pq.read_table(ROOT / "data/agnews/train.parquet")["text"].to_pylist(): cnt.update(split(t))
words = [(w, c) for w, c in cnt.items() if c >= 3]; print(f"{len(cnt)} words in AG News, {len(words)} seen 3 times or more, {time.time() - t0:.0f}s", flush=True)
seq = [["_" + w[0]] + list(w[1:]) for w, _ in words]; num = [c for _, c in words]; base = collections.Counter()
for s, c in zip(seq, num):
    for p in s: base[p] += c
base = {p for p, c in base.items() if c >= 20}; pieces = ["<pad>", "<unk>"] + sorted(base); pair, where = collections.Counter(), collections.defaultdict(set)
for i, s in enumerate(seq):
    for a, b in zip(s, s[1:]): pair[a, b] += num[i]; where[a, b].add(i)
heap = [(-c, p) for p, c in pair.items()]; heapq.heapify(heap); merges = []
while len(pieces) < V:
    c, p = heapq.heappop(heap)
    if pair.get(p, 0) != -c or -c <= 0: continue
    a, b = p; new = a + b; merges.append(p); pieces.append(new) if new not in pieces else None; touched = set()
    for i in list(where[p]):
        s = seq[i]
        for q in zip(s, s[1:]): pair[q] -= num[i]; touched.add(q); where[q].discard(i)
        o, j = [], 0
        while j < len(s):
            if j + 1 < len(s) and s[j] == a and s[j + 1] == b: o.append(new); j += 2
            else: o.append(s[j]); j += 1
        seq[i] = o
        for q in zip(o, o[1:]): pair[q] += num[i]; touched.add(q); where[q].add(i)
    for q in touched:
        if pair[q] > 0: heapq.heappush(heap, (-pair[q], q))
ids = {p: i for i, p in enumerate(pieces)}; rank = {p: i for i, p in enumerate(merges)}; memo = {}; print(f"{len(pieces)} word pieces, {len(merges)} merges, {time.time() - t0:.0f}s | last ones: {pieces[-8:]}", flush=True)
def cut(w):
    if w not in memo:
        s = ["_" + w[0]] + list(w[1:])
        while len(s) > 1:
            r, j = min((rank.get(q, 1 << 30), j) for j, q in enumerate(zip(s, s[1:])))
            if r == 1 << 30: break
            s[j:j + 2] = [s[j] + s[j + 1]]
        memo[w] = [ids.get(p, 1) for p in s]
    return memo[w]
T = pc.read_csv(ROOT / "data/dbpedia/DBPEDIA_train.csv", parse_options=pc.ParseOptions(newlines_in_values=True)); print(T.column_names, T.num_rows, "training texts", flush=True); names = sorted(set(T["l3"].to_pylist())); at = {n: i for i, n in enumerate(names)}; X = np.zeros((T.num_rows, LEN), np.int16); shown = []
for i, t in enumerate(T["text"].to_pylist()):
    o, k = [], []
    for w in split(t):
        p = cut(w)
        if len(o) + len(p) > LEN: break
        o += p; k.append(w)
    X[i, :len(o)] = o; shown.append(" ".join(k))
y = np.array([at[n] for n in T["l3"].to_pylist()]); c = np.bincount(y); print(f"{len(names)} categories, texts per category {c.min()} to {c.max()}, middle {int(np.median(c))} | pieces used on average {(X > 0).sum(1).mean():.1f} of {LEN}, words seen on average {np.mean([len(s.split()) for s in shown]):.1f}, unknown pieces {(X == 1).mean() / (X > 0).mean() * 100:.2f}% | {time.time() - t0:.0f}s")
torch.save(dict(X=torch.tensor(X), y=torch.tensor(y), names=names, pieces=pieces, merges=merges), ROOT / "data/cache_dbpedia.pt"); torch.save(shown, ROOT / "data/cache_dbpedia_words.pt")
