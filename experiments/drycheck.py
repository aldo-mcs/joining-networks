"""Health check of every saved file, no labels: how often does each row give the same answer as all networks together (own scores)? drycheck.py answers.pt"""
import sys, torch
K = torch.load(sys.argv[1], map_location="cpu")
for a, r in K.items():
    k = int(a.split(":")[1]); S = r["scores"]; ref = S[f"all {k} networks together ({k} times the size), own scores as they are"].argmax(1); print(a, len(ref), "pictures")
    for n, v in S.items():
        if "over budget" not in n: q = v.argmax(1); print(f"   {n:92s} finite {bool(torch.isfinite(v).all())} | same answer {float((q == ref).float().mean()) * 100:5.1f} | categories used {len(q.unique())}")
