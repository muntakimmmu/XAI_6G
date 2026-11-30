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
ap.add_argument("--snapshot_every", type=int, default=250,
                help="save the complete training state every N generations so that an interrupted run "
                     "resumes exactly where it stopped (0 disables)")
args = ap.parse_args()

src_path = os.path.join(SENTINEL_REPO, "training", "train_ppo.py")
src = open(src_path).read()
patches = {
    "        seeds         = list(range(42, 52))\n        generations   = 2000\n":
        f"        seeds         = {args.seeds!r}\n        generations   = {args.generations}\n",
    'run_dir = f"outputs/run_{run_id}_{args.mode}"': f"run_dir = {os.path.abspath(args.out)!r}",
}
# Resumable training. At the start of every N-th generation the complete state of the run is saved:
# environment, defender and attacker (networks, optimisers, buffers), Hall of Fame, checkpoint
# trackers, logged metrics and the NumPy, Python and PyTorch random-number states. A restarted run
# loads it and continues from that generation. Training is deterministic, so a resumed run is
# identical to an uninterrupted one.
STATE_VARS = ("env attacker defender hall_of_fame_attackers historical_eval_attackers "
              "best_historical_performance rolling_metrics best_overall_score best_leakage_score "
              "best_severe_score best_benchmark_score best_overall_gen best_leakage_gen best_severe_gen "
              "best_benchmark_gen early_metrics late_metrics all_metrics forgetting_metrics "
              "checkpoint_records stability_records").split()
# Memory. Sentinel's defender appends every state it sees to lists used only by crystallize_rules(),
# which its training script never calls. Over 13,500 generations these lists grow to about 10 GB per
# run, so they are emptied at the start of every generation. Nothing in training reads them, so the
# result is unchanged (tested: byte-identical metrics, checkpoint selection and models).
CLEAR = ("            defender.memory_states.clear(); defender.memory_focus.clear(); "
         "defender.memory_threshold.clear(); defender.memory_drop_prob.clear()\n")
LOOP = "        for gen in tqdm(range(generations)):\n"
patches[LOOP] = LOOP + CLEAR
if args.snapshot_every > 0:
    assert len(args.seeds) == 1, "resumable runs train one seed per process"
    restore = "".join(f"            {v} = _S[{v!r}]\n" for v in STATE_VARS)
    save = ", ".join(f"{v!r}: {v}" for v in STATE_VARS)
    patches["        for gen in tqdm(range(generations)):\n"] = (
        "        _snap = os.path.join(run_dir, 'resume_state.pt')\n"
        "        _start = 0\n"
        "        if os.path.exists(_snap):\n"
        "            _S = torch.load(_snap, weights_only=False)\n"
        + restore +
        "            np.random.set_state(_S['np_rng']); random.setstate(_S['py_rng']); torch.set_rng_state(_S['torch_rng'])\n"
        "            _start = _S['gen']\n"
        "            print(f'resuming at generation {_start}', flush=True)\n"
        "        for gen in tqdm(range(_start, generations)):\n"
        + CLEAR +
        f"            if gen > _start and gen % {args.snapshot_every} == 0:\n"
        "                torch.save({" + save + ", 'np_rng': np.random.get_state(), 'py_rng': random.getstate(), "
        "'torch_rng': torch.get_rng_state(), 'gen': gen}, _snap + '.tmp')\n"
        "                os.replace(_snap + '.tmp', _snap)\n")

for old, new in patches.items():
    assert src.count(old) == 1, f"Sentinel's training script has changed: {old!r}"
    src = src.replace(old, new)

os.chdir(SENTINEL_REPO)            # Sentinel imports its packages relative to its root
sys.path.insert(0, SENTINEL_REPO)
sys.argv = [src_path, "--mode", "paper"]
exec(compile(src, src_path, "exec"), {"__name__": "__main__", "__file__": src_path})
