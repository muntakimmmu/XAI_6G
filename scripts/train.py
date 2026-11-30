"""Train one NS-CSD variant (or the PPO control) for one seed and save artefacts.

    python scripts/train.py --method nscsd --seed 42
    python scripts/train.py --method no_discovery --seed 42 --iters 50   # quick run
"""
import argparse
import json
import os
import pickle
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nscsd.crystallize import describe  # noqa: E402
from nscsd.grpo import Config, train  # noqa: E402

torch.set_num_threads(1)

VARIANTS = {
    "nscsd": {},
    "no_discovery": dict(discovery=False),
    "no_elite": dict(elite=False),
    "no_anchor": dict(anchor=False),
    "no_crn": dict(crn=False),
    "no_shield": dict(shield=False),
    "grpo_vanilla": dict(discovery=False, elite=False, anchor=False, shield_discovery=False),
    "nscsd_safe": dict(sev_w=2.0),
    "nscsd_sentinel_reward": dict(reward="reward"),
    "no_shield_discovery": dict(shield_discovery=False),
    # Delta variants targeting the severe-outage failure under overload
    "nscsd_budget": dict(sev_budget=0.05),
    "nscsd_safemember": dict(safe_member=True),
    "nscsd_budget_safemember": dict(sev_budget=0.05, safe_member=True),
    "nscsd_cgrpo": dict(sev_budget=0.05, cost_norm="channel"),
    "nscsd_cgrpo_safemember": dict(sev_budget=0.05, cost_norm="channel", safe_member=True),
    # SPAN: Safety-sPANning group-relative policy optimization (outage budget + safe-side member,
    # discrete minimax-regret curriculum scored with MaxMC)
    "span": dict(curriculum="maxmc_discrete", sev_budget=0.05, safe_member=True),
    # sensitivity of IMBANG (revision): outage budget and strength of the safe-side shift
    "span_k02": dict(curriculum="maxmc_discrete", sev_budget=0.02, safe_member=True),
    "span_k10": dict(curriculum="maxmc_discrete", sev_budget=0.10, safe_member=True),
    "span_umild": dict(curriculum="maxmc_discrete", sev_budget=0.05, safe_member=True, u_lo=0.5, u_hi=0.9),
    "span_nosafe": dict(curriculum="maxmc_discrete", sev_budget=0.05),
    "span_cgrpo": dict(curriculum="maxmc_discrete", sev_budget=0.05, cost_norm="channel"),
    "maxmc_only": dict(curriculum="maxmc_discrete"),
    "span_archive": dict(sev_budget=0.05, safe_member=True),
    # simpler competitor to the safe-side member: keep entropy up so groups span the boundary by chance
    "span_entropy": dict(curriculum="maxmc_discrete", sev_budget=0.05, ent_coef=0.03),
    # simpler competitor: do not centre the cost channel (fixed-reference cost advantage)
    "span_abscost": dict(curriculum="maxmc_discrete", sev_budget=0.05, cost_norm="absolute"),
    # both cost-visibility mechanisms together: channel-normalised cost + safe-side member
    "span_cgrpo_safe": dict(curriculum="maxmc_discrete", sev_budget=0.05, cost_norm="channel", safe_member=True),
    # reviewer ablation: what fills the reference slot (IMBANG = "safe")
    "ref_fixed": dict(curriculum="maxmc_discrete", sev_budget=0.05, safe_member=True, ref_member="fixed"),
    "ref_random": dict(curriculum="maxmc_discrete", sev_budget=0.05, safe_member=True, ref_member="random"),
    "ref_teacher": dict(curriculum="maxmc_discrete", sev_budget=0.05, safe_member=True, ref_member="teacher"),
    "ref_safe_random": dict(curriculum="maxmc_discrete", sev_budget=0.05, safe_member=True, ref_member="safe+random"),
}


# The method was first called STRADDLE; the old names still resolve to the same configurations.
VARIANTS.update({k.replace("span", "straddle"): v for k, v in list(VARIANTS.items()) if k.startswith("span")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="nscsd", choices=list(VARIANTS) + ["ppo", "ppo_sentinel_reward", "ppo_lag"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--physics", default="inline", choices=["inline", "upstream"])
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, args.physics, args.method, f"seed{args.seed}")
    os.makedirs(out, exist_ok=True)

    if args.method.startswith("ppo"):
        from nscsd.ppo import PPOConfig, train_ppo
        cfg = PPOConfig(seed=args.seed, physics=args.physics)
        if args.method == "ppo_sentinel_reward":
            cfg.reward = "reward"
        if args.method == "ppo_lag":
            cfg.sev_budget = 0.05
        if args.iters:
            cfg.updates = args.iters
        res = train_ppo(cfg)
    else:
        cfg = Config(seed=args.seed, physics=args.physics, **VARIANTS[args.method])
        if args.iters:
            cfg.iters = args.iters
        res = train(cfg)

    torch.save(res["policy"].state_dict(), os.path.join(out, "final.pt"))
    torch.save(res["champion"].state_dict(), os.path.join(out, "champion.pt"))
    pd.DataFrame(res["history"]).to_csv(os.path.join(out, "history.csv"), index=False)
    meta = {"config": res["config"], "champion_score": float(res["champion_score"]),
            "champion_shield": res.get("champion_shield"), "final_shield": res.get("final_shield"),
            "shield_log": res.get("shield_log")}
    if res.get("best_tree") is not None:
        with open(os.path.join(out, "tree.pkl"), "wb") as f:
            pickle.dump(res["best_tree"], f)
        with open(os.path.join(out, "tree_rules.txt"), "w") as f:
            f.write(describe(res["best_tree"]))
        meta["tree_score"] = float(res["best_tree_score"])
        meta["tree_fidelity"] = {k: float(v) for k, v in res["best_tree_fid"].items()}
    if res.get("timing") is not None:
        meta["timing_seconds"] = {k: float(v) for k, v in res["timing"].items()}
        meta["wall_minutes"] = float(res["minutes"])
    if res.get("archive") is not None:
        meta["archive"] = res["archive"].composition()
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
