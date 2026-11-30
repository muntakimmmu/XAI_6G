"""Train Sentinel with its own code and settings, but for a different number of generations.

    python scripts/sentinel_long.py --generations 13500 --seeds 42 43 --out runs_rev/sentinel_long

Sentinel's training script (training/train_ppo.py in SENTINEL_REPO) is read and executed unchanged
except for three values of its paper mode: the number of generations, the list of seeds and the
output directory. Every other setting (learning rates, Hall of Fame, validation every 50 generations,
checkpoint selection) is Sentinel's. One generation is one episode of 100 windows, so 2,000
generations are Sentinel's published 0.2M learning windows and 13,500 generations match the 1.35M
learning windows of IMBANG and PPO.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nscsd.paths import SENTINEL_REPO  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--generations", type=int, required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 52)))
ap.add_argument("--out", required=True)
args = ap.parse_args()

src_path = os.path.join(SENTINEL_REPO, "training", "train_ppo.py")
src = open(src_path).read()
patches = {
    "        seeds         = list(range(42, 52))\n        generations   = 2000\n":
        f"        seeds         = {args.seeds!r}\n        generations   = {args.generations}\n",
    'run_dir = f"outputs/run_{run_id}_{args.mode}"': f"run_dir = {os.path.abspath(args.out)!r}",
}
for old, new in patches.items():
    assert src.count(old) == 1, f"Sentinel's training script has changed: {old!r}"
    src = src.replace(old, new)

os.chdir(SENTINEL_REPO)            # Sentinel imports its packages relative to its root
sys.path.insert(0, SENTINEL_REPO)
sys.argv = [src_path, "--mode", "paper"]
exec(compile(src, src_path, "exec"), {"__name__": "__main__", "__file__": src_path})
