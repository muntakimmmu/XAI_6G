"""Evaluations added in response to the TNSM review (Protocol B random streams, paired by seed).

  python scripts/revision_eval.py protocolB      # new defenders on the eight test scenarios
  python scripts/revision_eval.py decompose      # unavoidable vs mitigation-induced outages
  python scripts/revision_eval.py load           # sensitivity to benign load (x1.0, x1.25, x1.5)
  python scripts/revision_eval.py sentinel_long  # Sentinel at IMBANG's learning budget (scripts/sentinel_long.py)

Defenders (champion checkpoints with their certified shield constants, as in evaluate.py):
  Sentinel           released best_benchmark checkpoints
  Sentinel-safety    released best_safety checkpoints (Sentinel's own lowest-outage selection)
  ppo, ppo_lag       PPO + shield, without / with outage budget (Lagrangian, feasibility-first)
  span_cgrpo, span   C-GRPO, IMBANG
  span_k02, span_k10, span_umild    IMBANG sensitivity (budget 0.02 / 0.10; u ~ U(0.5, 0.9))
  span@200k, span@600k               IMBANG trained for ~0.2M / ~0.6M simulator windows
  Sentinel@1.35M{,-safety,-final}    Sentinel retrained with its own code for 13,500 generations (1.35M
                                     learning windows, IMBANG's budget): best_benchmark, best_safety, final
  Sentinel-retrained                 Sentinel retrained with its own code for its published 2,000 generations
                                     (0.2M windows) on this machine: the same-machine control
Writes results/revision/*.csv.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nscsd import env as E  # noqa: E402
from nscsd import scenarios as S  # noqa: E402
from nscsd.agents import NetDefender  # noqa: E402
from nscsd.paths import SENTINEL_MODELS as SM  # noqa: E402
from nscsd.policy import DefenderNet, load_sentinel_defender  # noqa: E402
from nscsd.rollout import deploy, run_open_loop, summarize  # noqa: E402

torch.set_num_threads(1)
OUT = "results/revision"
SEEDS = list(range(42, 52))
ATT = S.CORE[1:] + S.STRESS if S.CORE[0] == "benign" else S.CORE + S.STRESS
ALLSC = S.CORE + S.STRESS


def load_net(path):
    net = DefenderNet()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval()
    return net


def ours(path):
    meta = json.load(open(os.path.join(path, "meta.json")))
    return NetDefender(load_net(os.path.join(path, "champion.pt")), True, shield_kw=meta.get("champion_shield"))


def sent_long(seed, ckpt, kind="long", gens=13500):
    d = f"runs_rev/sentinel_long/{kind}_seed{seed}/models/{ckpt}_seed{seed}.pt"
    return NetDefender(load_sentinel_defender(d), True)


def defenders(seed, names):
    spec = {
        "Sentinel": lambda: NetDefender(load_sentinel_defender(os.path.join(SM, f"best_benchmark_defender_seed{seed}.pt")), True),
        "Sentinel-safety": lambda: NetDefender(load_sentinel_defender(os.path.join(SM, f"best_safety_defender_seed{seed}.pt")), True),
        "Sentinel@1.35M": lambda: sent_long(seed, "best_benchmark_defender"),
        "Sentinel@1.35M-safety": lambda: sent_long(seed, "best_safety_defender"),
        "Sentinel@1.35M-final": lambda: sent_long(seed, "defender"),
        "Sentinel-retrained": lambda: sent_long(seed, "best_benchmark_defender", "check", 2000),
        "span@200k": lambda: ours(f"runs_rev/b200k/inline/span/seed{seed}"),
        "span@600k": lambda: ours(f"runs_rev/b600k/inline/span/seed{seed}"),
    }
    out = {}
    for n in names:
        out[n] = spec[n]() if n in spec else ours(f"runs/inline/{n}/seed{seed}")
    return out


def protocol_b(names, seeds=SEEDS):
    rows = []
    for seed in seeds:
        defs = defenders(seed, names)
        for j, sc in enumerate(ALLSC):
            scen = np.tile(S.EVAL[sc], (20, 1))
            for name, d in defs.items():
                out = run_open_loop(d, scen, np.random.default_rng(seed * 100 + 50 + j), 100)
                rows.append(dict(seed=seed, scenario=sc, defender=name, **summarize(out)))
        print("seed", seed, flush=True)
    return pd.DataFrame(rows)


def decompose_run(defender, scen, rng, T=100):
    """Severe outages split by whether congestion alone already forces SQ < 0.5 (offered load > 2C)."""
    (typ, inten, mut), tape = S.contexts(rng, scen, T)
    n = tape.legit.shape[0]
    obs = E.initial_obs(tape.legit0)
    defender.reset(n)
    sev, unav = np.zeros(n), np.zeros(n)
    for t in range(T):
        action, _, _ = deploy(defender, obs)
        a_t = typ[:, t]
        att = np.where(a_t > 0, inten[:, t] * E.MAX_CAPACITY * 1.5, 0.0)
        rho = np.minimum(1.0, E.MAX_CAPACITY / np.maximum(tape.legit[:, t] + att, 1e-8))
        obs, info = E.step(obs, t, tape, (a_t, inten[:, t], mut[:, t]), action, np.ones(n, bool), "inline")
        sev += info["severe"]
        unav += info["severe"] * (rho < 0.5)
    return 500 * sev.mean() / T, 500 * unav.mean() / T


def decomposition(names):
    rows = []
    for seed in SEEDS:
        defs = defenders(seed, names)
        for j, sc in enumerate(ALLSC):
            scen = np.tile(S.EVAL[sc], (20, 1))
            for name, d in defs.items():
                sev, unav = decompose_run(d, scen, np.random.default_rng(seed * 100 + 50 + j))
                rows.append(dict(seed=seed, scenario=sc, defender=name, severe=sev, unavoidable=unav,
                                 mitigation=sev - unav))
        print("seed", seed, flush=True)
    return pd.DataFrame(rows)


def load_sensitivity(names, factors=(1.0, 1.25, 1.5)):
    base = E.LEGIT_MEAN
    rows = []
    try:
        for fct in factors:
            E.LEGIT_MEAN = base * fct
            df = protocol_b(names)
            df["load_factor"] = fct
            rows.append(df)
    finally:
        E.LEGIT_MEAN = base
    return pd.concat(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "protocolB"
    if what == "protocolB":
        names = ["Sentinel", "Sentinel-safety", "ppo", "ppo_lag", "span_cgrpo", "span", "span_k02", "span_k10",
                 "span_umild", "span@200k", "span@600k"]
        protocol_b(names).to_csv(os.path.join(OUT, "protocolB_by_seed.csv"), index=False)
    elif what == "decompose":
        decomposition(["Sentinel", "ppo", "span_cgrpo", "span"]).to_csv(os.path.join(OUT, "outage_decomposition_by_seed.csv"), index=False)
    elif what == "load":
        load_sensitivity(["Sentinel", "ppo", "span"]).to_csv(os.path.join(OUT, "load_sensitivity_by_seed.csv"), index=False)
    elif what == "sentinel_long":
        df = protocol_b(["Sentinel@1.35M", "Sentinel@1.35M-safety", "Sentinel@1.35M-final"])
        chk = protocol_b(["Sentinel-retrained"])
        pd.concat([df, chk]).to_csv(os.path.join(OUT, "sentinel_long_by_seed.csv"), index=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
