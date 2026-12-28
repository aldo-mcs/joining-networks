"""Trains and saves the ten fresh networks of one seed, shows no score but each network's on its own training inputs. train_only.py kind seed"""
import sys, time; from own import *
if __name__ == "__main__": t = time.time(); networks(sys.argv[1], int(sys.argv[2]), 10); print("saved", sys.argv[1], sys.argv[2], f"{(time.time() - t) / 60:.0f} min", flush=True)
