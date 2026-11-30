"""Concept figure: one real GRPO group in which the outage penalty cancels, and how the safe-side
member restores it.

A trained budget-only checkpoint (no reference member) is driven into overload; the context is
forked into G-1 stochastic policy members plus one safe-side member sharing traffic. We pick the
first group in which all policy members have the same, non-zero outage count and the safe-side
member has fewer, and plot (a) the outage counts and the group-normalised advantages as the
multiplier grows, (b) without and (c) with the safe-side member.
    python scripts/concept_example.py          # -> results/concept_example.json
    python scripts/concept_example.py --plot   # -> paper/coml/figures/concept.pdf
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nscsd import env as E  # noqa: E402
from nscsd import scenarios as S  # noqa: E402
from nscsd.policy import DefenderNet  # noqa: E402
from nscsd.shield import repair  # noqa: E402

torch.set_num_threads(1)


def groups(seed, scen, B=64, G=8, H=8, W=20):
    p = f"runs/inline/span_nosafe/seed{seed}"
    net = DefenderNet()
    net.load_state_dict(torch.load(f"{p}/champion.pt", map_location="cpu", weights_only=True))
    kw = json.load(open(f"{p}/meta.json")).get("champion_shield") or {}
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
    u = np.random.default_rng(seed + 2).uniform(0.2, 0.8, B * G)
    torch.manual_seed(seed)
    K, O = np.zeros(B * G), np.zeros(B * G)
    for h in range(H):
        t = W + h
        thr, f, d = net.act(og, deterministic=False)
        thr, f, d = thr.copy(), f.copy(), d.copy()
        d[is_ref], thr[is_ref] = d[is_ref] * u[is_ref], thr[is_ref] + (1 - thr[is_ref]) * (1 - u[is_ref])
        og, info = E.step(og, t, tg, (typ[idx, t], inten[idx, t], mut[idx, t]), repair(og, thr, f, d, **kw)[:3],
                          np.ones(B * G, bool))
        K += info["severe"]
        O += info["score"]
    return K.reshape(B, G), O.reshape(B, G)


def adv(O, K, lam):
    R = O - lam * K
    s = R.std()
    return (R - R.mean()) / s if s > 1e-12 else np.zeros_like(R)


def main():
    for seed in range(42, 52):
        for scen in ("polymorph", "strong"):
            K, O = groups(seed, scen)
            pol = K[:, :-1]
            ok = np.where((pol.min(1) == pol.max(1)) & (pol.min(1) > 0) & (K[:, -1] < pol.min(1)))[0]
            if len(ok):
                g = ok[0]
                ex = dict(seed=seed, scenario=scen, group=int(g), K=K[g].tolist(), O=O[g].tolist())
                os.makedirs("results", exist_ok=True)
                json.dump(ex, open("results/concept_example.json", "w"), indent=1)
                print(ex)
                return
    raise SystemExit("no cancelled-and-restored group found")


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, "scripts")
    from icc_assets import BLUE, GRAY, style
    style()
    ex = json.load(open("results/concept_example.json"))
    K, O = np.array(ex["K"]), np.array(ex["O"])
    lams = np.linspace(0, 8, 33)
    fig, ax = plt.subplots(1, 3, figsize=(3.5, 1.75), gridspec_kw=dict(width_ratios=[1, 1.15, 1.15]))
    cols = [GRAY] * (len(K) - 1) + [BLUE]
    ax[0].bar(np.arange(1, len(K) + 1), K, color=cols, width=0.7)
    ax[0].plot([len(K)], [0.04], marker="o", ms=3.5, color=BLUE, clip_on=False)
    ax[0].text(len(K), 0.18, "0", ha="center", fontsize=7, color=BLUE)
    ax[0].set_xticks([1, 4, 8], ["1", "4", "safe"])
    ax[0].set_ylim(0, 1.6)
    ax[0].set_yticks([0, 1])
    ax[0].set_ylabel("Outages $K_g$")
    ax[0].set_xlabel("(a) Member $g$")
    A0 = np.array([adv(O[:-1], K[:-1], l) for l in lams])
    A1 = np.array([adv(O, K, l) for l in lams])
    for g in range(len(K) - 1):
        ax[1].plot(lams, A0[:, g], color=GRAY, lw=0.9)
        ax[2].plot(lams, A1[:, g], color=GRAY, lw=0.9)
    ax[2].plot(lams, A1[:, -1], color=BLUE, lw=1.6)
    for a, lab in ((ax[1], "(b) Without safe member"), (ax[2], "(c) With safe member")):
        a.set_xlabel(f"{lab}\nmultiplier $\\lambda$", fontsize=7)
        a.set_ylim(-2.2, 3.0)
    ax[1].set_ylabel("Advantage $\\hat A_g$")
    ax[2].set_yticklabels([])
    ax[2].annotate("safe-side", xy=(6, A1[-8, -1]), xytext=(1.5, 2.75), fontsize=6.5, color=BLUE)
    fig.tight_layout(w_pad=0.4)
    os.makedirs("paper/coml/figures", exist_ok=True)
    fig.savefig("paper/coml/figures/concept.pdf")
    plt.close(fig)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--plot":
    plot()
