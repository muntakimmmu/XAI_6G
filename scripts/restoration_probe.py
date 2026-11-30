"""Does a reference member restore the outage signal in cancelled groups? (reviewer probe)

Proposition 2 is local: the safe-side action is never less safe in a window. Whether it also restores
the constraint signal depends on whether a gentler action actually avoids an outage. This probe
measures that directly. From overload states reached after W deterministic windows, each context is
forked into G-1 stochastic policy members plus one reference member, all sharing traffic, and rolled
out for H windows. A group is *cancelled* when all policy members have the same, non-zero outage
count; it is *restored* when the reference member has fewer outages. The same policy and traffic are
used for every reference construction, so the comparison isolates the construction itself:
  safe     the policy's own sample moved along the monotone safety direction (IMBANG)
  fixed    a state-independent conservative action (threshold 0.4, drop 0.1)
  random   a uniformly random action
  teacher  Sentinel's released policy for the same seed (expert reference sample)
    python scripts/restoration_probe.py   # -> results/restoration_probe_by_seed.csv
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
from nscsd.paths import SENTINEL_MODELS  # noqa: E402
from nscsd.policy import DefenderNet, load_sentinel_defender  # noqa: E402
from nscsd.shield import repair  # noqa: E402

torch.set_num_threads(1)
REFS = ["safe", "fixed", "random", "teacher"]


def probe(net, kw, teacher, seed, scen, ref, B=64, G=8, H=8, W=20):
    rng = np.random.default_rng(seed)
    (typ, inten, mut), tape = S.contexts(rng, np.tile(S.EVAL[scen], (B, 1)), W + H)
    obs = E.initial_obs(tape.legit0)
    for t in range(W):
        thr, f, d = net.act(obs, deterministic=True)
        obs, _ = E.step(obs, t, tape, (typ[:, t], inten[:, t], mut[:, t]), repair(obs, thr, f, d, **kw)[:3],
                        np.ones(B, bool))
    idx = np.repeat(np.arange(B), G)
    tg, og = tape.take(idx), obs[idx]
    is_ref = np.tile(np.arange(G) == G - 1, B)
    prng = np.random.default_rng(seed + 1)          # same policy samples for every reference type
    rrng = np.random.default_rng(seed + 2)
    u = rrng.uniform(0.2, 0.8, B * G)
    torch.manual_seed(seed)
    K = np.zeros(B * G)
    for h in range(H):
        t = W + h
        thr, f, d = net.act(og, deterministic=False)
        thr, f, d = thr.copy(), f.copy(), d.copy()
        if ref == "safe":
            d[is_ref], thr[is_ref] = d[is_ref] * u[is_ref], thr[is_ref] + (1 - thr[is_ref]) * (1 - u[is_ref])
        elif ref == "fixed":
            d[is_ref], thr[is_ref] = 0.1, 0.4
        elif ref == "random":
            d[is_ref], thr[is_ref] = prng.uniform(0.01, 0.99, is_ref.sum()), prng.uniform(0.01, 0.99, is_ref.sum())
            f[is_ref] = prng.integers(0, 3, is_ref.sum())
        elif ref == "teacher":
            thr[is_ref], f[is_ref], d[is_ref] = teacher.act(og[is_ref], deterministic=True)
        og, info = E.step(og, t, tg, (typ[idx, t], inten[idx, t], mut[idx, t]), repair(og, thr, f, d, **kw)[:3],
                          np.ones(B * G, bool))
        K += info["severe"]
    K = K.reshape(B, G)
    pol, rk = K[:, :-1], K[:, -1]
    cancelled = (pol.min(1) == pol.max(1)) & (pol.min(1) > 0)
    restored = cancelled & (rk < pol.min(1))
    worse = rk > pol.max(1)
    span = K.max(1) != K.min(1)
    return dict(cancelled=float(cancelled.mean()), restored=float(restored.sum() / max(1, cancelled.sum())),
                ref_worse=float(worse.mean()), span_with_ref=float(span.mean()),
                span_policy_only=float((pol.max(1) != pol.min(1)).mean()))


def main():
    rows = []
    for seed in range(42, 52):
        teacher = load_sentinel_defender(os.path.join(SENTINEL_MODELS, f"best_benchmark_defender_seed{seed}.pt"))
        for m in ("span_nosafe", "span"):
            p = f"runs/inline/{m}/seed{seed}"
            net = DefenderNet()
            net.load_state_dict(torch.load(f"{p}/champion.pt", map_location="cpu", weights_only=True))
            kw = json.load(open(f"{p}/meta.json")).get("champion_shield") or {}
            for sc in ("strong", "polymorph"):
                for ref in REFS:
                    rows.append(dict(policy=m, seed=seed, scenario=sc, ref=ref, **probe(net, kw, teacher, seed, sc, ref)))
        print("seed", seed, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/restoration_probe_by_seed.csv", index=False)
    print(df.groupby(["policy", "scenario", "ref"])[["cancelled", "restored", "ref_worse", "span_with_ref",
                                                     "span_policy_only"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
