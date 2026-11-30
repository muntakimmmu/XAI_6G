"""Count every simulator window used by one IMBANG training run, split by purpose.

Learning windows (warm-up and group rollouts) are what the paper reports as the training budget;
validation, shield tuning, curriculum scoring and rule distillation also run the simulator.
    python scripts/count_windows.py [--method span] [--seed 42] [--iters 500]
        -> results/revision/window_count_<method>.json
"""
import argparse
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import torch  # noqa: E402

from nscsd import env as E  # noqa: E402
from nscsd.grpo import Config, train  # noqa: E402
from train import VARIANTS  # noqa: E402

torch.set_num_threads(1)
# purpose of a simulator call, decided by the innermost matching function on the call stack
PURPOSE = [("discover_shield", "shield tuning"), ("certify", "shield tuning"), ("crystallize", "rule distillation"),
           ("validation_score", "validation"), ("scenario_scores", "curriculum"), ("train", "learning")]
COUNT = Counter()
_step = E.step


def counted_step(obs, *a, **k):
    f, tag = sys._getframe(1), "other"
    names = []
    while f is not None:
        names.append(f.f_code.co_name)
        f = f.f_back
    for fn, t in PURPOSE:
        if fn in names:
            tag = t
            break
    COUNT[tag] += obs.shape[0]
    return _step(obs, *a, **k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="span")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--iters", type=int, default=500)
    args = ap.parse_args()
    E.step = counted_step
    cfg = Config(seed=args.seed, iters=args.iters, **VARIANTS[args.method])
    res = train(cfg, log=lambda *_: None)
    total = sum(COUNT.values())
    out = dict(method=args.method, seed=args.seed, iters=args.iters, windows=dict(COUNT), total=total,
               learning_reported=int(res["history"][-1]["env_steps"]))
    os.makedirs(os.path.join(ROOT, "results/revision"), exist_ok=True)
    with open(os.path.join(ROOT, f"results/revision/window_count_{args.method}_{args.iters}.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
