"""Learned adaptive attacker trained against each frozen defender (best-response test).

For every seed and defender (Sentinel's released checkpoint, Constrained GRPO, IMBANG), a PPO attacker
is trained from scratch in closed loop. Every window it observes the same aggregate telemetry as the
defender and chooses the attack family (all five, ICMP included), the intensity and the mutation
level. Its reward is minus the defender's composite score (zero-sum). The defender is frozen and
deterministic behind its shield. The trained attacker is then evaluated on fresh traffic.
    python scripts/adaptive_attacker.py            # -> results/adaptive_attacker_by_seed.csv
    python scripts/adaptive_attacker.py --quick    # short smoke run
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta, Categorical

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nscsd import env as E  # noqa: E402
from nscsd.agents import NetDefender  # noqa: E402
from nscsd.paths import SENTINEL_MODELS  # noqa: E402
from nscsd.policy import DefenderNet, load_sentinel_defender  # noqa: E402
from nscsd.rollout import benchmark_score, deploy  # noqa: E402

DEFENDERS = ["Sentinel", "span_cgrpo", "span"]


class Attacker(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(E.OBS_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.type_logits = nn.Linear(hidden, 6)
        self.beta = nn.Linear(hidden, 4)
        self.critic = nn.Sequential(nn.Linear(E.OBS_DIM, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def dists(self, obs):
        h = self.body(obs)
        ab = F.softplus(self.beta(h)) + 1.0
        return Categorical(logits=self.type_logits(h)), Beta(ab[:, 0], ab[:, 1]), Beta(ab[:, 2], ab[:, 3])

    def sample(self, obs):
        with torch.no_grad():
            t, i, m = self.dists(torch.as_tensor(obs, dtype=torch.float32))
            return t.sample(), i.sample().clamp(1e-4, 1 - 1e-4), m.sample().clamp(1e-4, 1 - 1e-4)

    def log_prob(self, obs, typ, inten, mut):
        t, i, m = self.dists(obs)
        return t.log_prob(typ) + i.log_prob(inten) + m.log_prob(mut)

    def entropy(self, obs):
        t, i, m = self.dists(obs)
        return t.entropy() + i.entropy() + m.entropy()


def load_defender(name, seed):
    if name == "Sentinel":
        return NetDefender(load_sentinel_defender(os.path.join(SENTINEL_MODELS, f"best_benchmark_defender_seed{seed}.pt")), True)
    p = f"runs/inline/{name}/seed{seed}"
    net = DefenderNet()
    net.load_state_dict(torch.load(f"{p}/champion.pt", map_location="cpu", weights_only=True))
    net.eval()
    return NetDefender(net, True, shield_kw=json.load(open(f"{p}/meta.json")).get("champion_shield"))


def episode(defender, attacker, rng, n, T, record=False):
    tape = E.Tape.sample(rng, n, T, flash_prob=0.0)
    obs = E.initial_obs(tape.legit0)
    defender.reset(n)
    icmp = np.ones(n, bool)
    O, A, R, info_acc = [], [], [], {k: np.zeros(n) for k in ("sq", "severe", "degraded", "attacked", "leak_att")}
    fam = np.zeros(6)
    for t in range(T):
        typ, inten, mut = attacker.sample(obs)
        action, _, _ = deploy(defender, obs)
        nxt, info = E.step(obs, t, tape, (typ.numpy(), inten.double().numpy(), mut.double().numpy()), action, icmp)
        O.append(obs); A.append((typ, inten, mut)); R.append(-info["score"])
        for k in ("sq", "severe", "degraded", "attacked"):
            info_acc[k] += info[k]
        info_acc["leak_att"] += info["leak"] * info["attacked"]
        fam += np.bincount(info["attack_type"], minlength=6)
        obs = nxt
    return O, A, np.stack(R), info_acc, fam


def train_attacker(task):
    name, seed, updates, n, T = task
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(5000 + seed)
    defender = load_defender(name, seed)
    att = Attacker()
    opt = torch.optim.Adam(att.parameters(), lr=3e-4)
    curve = []
    for u in range(updates):
        O, A, rew, _, _ = episode(defender, att, rng, n, T)
        obs_t = torch.as_tensor(np.stack(O), dtype=torch.float32)                      # (T, n, 12)
        with torch.no_grad():
            v = att.critic(obs_t).squeeze(-1).numpy()
        adv, last = np.zeros_like(rew), np.zeros(n)
        for t in reversed(range(T)):
            nv = 0.0 if t == T - 1 else v[t + 1]
            last = rew[t] + 0.99 * nv - v[t] + 0.99 * 0.95 * last
            adv[t] = last
        ret = adv + v
        o = obs_t.reshape(T * n, -1)
        ty = torch.stack([a[0] for a in A]).reshape(-1)
        it = torch.stack([a[1] for a in A]).reshape(-1)
        mu = torch.stack([a[2] for a in A]).reshape(-1)
        a_t = torch.as_tensor(adv.reshape(-1), dtype=torch.float32)
        a_t = (a_t - a_t.mean()) / (a_t.std() + 1e-8)
        r_t = torch.as_tensor(ret.reshape(-1), dtype=torch.float32)
        with torch.no_grad():
            old = att.log_prob(o, ty, it, mu)
        for _ in range(4):
            perm = torch.randperm(o.shape[0])
            for s in range(0, o.shape[0], 512):
                mb = perm[s:s + 512]
                ratio = torch.exp(att.log_prob(o[mb], ty[mb], it[mb], mu[mb]) - old[mb])
                pg = -torch.min(ratio * a_t[mb], ratio.clamp(0.8, 1.2) * a_t[mb]).mean()
                vl = F.mse_loss(att.critic(o[mb]).squeeze(-1), r_t[mb])
                loss = pg + 0.5 * vl - 0.01 * att.entropy(o[mb]).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(att.parameters(), 0.5)
                opt.step()
        curve.append(float(-rew.mean()))
    # evaluation of the trained attacker on fresh traffic
    _, _, _, acc, fam = episode(defender, att, np.random.default_rng(9000 + seed), 20, 100)
    sq, sev, deg = acc["sq"].mean() / 100, acc["severe"].mean() / 100, acc["degraded"].mean() / 100
    leak = float(np.mean(np.where(acc["attacked"] > 0, acc["leak_att"] / np.maximum(acc["attacked"], 1), 0)))
    fam = fam / fam.sum()
    return dict(defender=name, seed=seed, quality=sq, leakage=leak, severe=500 * sev, degraded=500 * deg,
                benchmark=benchmark_score(sq, leak, sev, deg), score_first=np.mean(curve[:5]),
                score_last=np.mean(curve[-5:]),
                **{f"share_{k}": fam[i] for i, k in enumerate(["none", "syn", "udp", "http", "icmp", "mixed"])})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--updates", type=int, default=150)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    seeds = [42] if args.quick else list(range(42, 52))
    upd = 3 if args.quick else args.updates
    tasks = [(d, s, upd, 32, 100) for s in seeds for d in DEFENDERS]
    with Pool(args.jobs) as pool:
        rows = pool.map(train_attacker, tasks)
    df = pd.DataFrame(rows)
    if not args.quick:
        df.to_csv("results/adaptive_attacker_by_seed.csv", index=False)
    print(df.groupby("defender")[["benchmark", "severe", "leakage", "quality", "score_first", "score_last",
                                  "share_icmp"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
