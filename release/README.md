# IMBANG: reproducibility code and data

This repository contains the code, per-seed results and trained checkpoints needed to reproduce
the results of

> M. Rahaman, A. Mahmud and A. Chehri, *IMBANG: Outage-Constrained Group-Relative Policy
> Optimisation for Shielded DDoS Mitigation at the Network Edge*, submitted, 2026.

IMBANG trains a DDoS mitigation policy with Group Relative Policy Optimization (GRPO). Plain GRPO
loses outage constraints when every rollout in a group suffers the same number of outages. IMBANG
restores the constraint by reserving one slot per group for a *safe-side member*, a gentler copy of
the policy's own action, and by enforcing an explicit outage budget. All experiments use the
simulator, symbolic shield and scenarios of Sentinel (Alfatemi et al., IEEE TNSM 2026), and every
comparison is paired with Sentinel's ten released checkpoints.

Every number in the paper can be regenerated from this repository. Evaluation is deterministic,
and retraining reproduces the included checkpoints bit for bit.

## Contents

```
nscsd/      library: batched port of Sentinel's simulator (env.py) and shield (shield.py), scenarios,
            policy networks, GRPO learner with the reference member (grpo.py), PPO baseline (ppo.py),
            MaxMC curriculum (archive.py), decision-tree distillation (crystallize.py), rollouts, statistics
scripts/    training, evaluation, probes, and table and figure generation
tests/      equivalence tests of the port against Sentinel's reference implementation
results/    per-seed CSV files behind every table and figure
runs/inline/  trained checkpoints, ten seeds per method:
              <method>/seed<42..51>/{champion.pt, final.pt, meta.json, history.csv, tree.pkl, tree_rules.txt}
NOTICE      attribution for the parts derived from Sentinel (MIT licence)
MANIFEST.sha256   SHA-256 of every shipped file
checks/     expected hashes of the generated tables and figures, and the tested library versions
```

## Setup

Python 3.10 or later. Tested with Python 3.11, PyTorch 2.14 (CPU), NumPy 2.4, pandas 3.0,
scikit-learn 1.9, SciPy 1.17 and Matplotlib 3.11. The equivalence tests also need `gymnasium`.

```bash
pip install -r requirements.txt gymnasium
git clone https://github.com/AliAlfatemi/sentinel-ddos ../sentinel-ddos
```

Sentinel's checkpoints and reference code are not redistributed here. The scripts expect a clone of
its public repository next to this one; to use another location, set
`SENTINEL_REPO=/path/to/sentinel-ddos`. The comparison uses the released paper-mode run
`outputs/run_20260523_200520_paper`.

## Reproducing the results

Run all commands from the top of the repository.

**1. Check the simulator port** (a few seconds)
```bash
python -m pytest -q tests
```

**2. Regenerate all tables and figures from the included results** (about a minute, no training)
```bash
bash scripts/reproduce_tables_figures.sh        # -> outputs/
```

**Verify the reproduction** (about a minute; optional steps take a few minutes more)
```bash
bash scripts/verify_reproduction.sh             # integrity + byte-identical tables and figures
bash scripts/verify_reproduction.sh all         # + re-evaluate seed 42, retrain IMBANG seed 42
```
`MANIFEST.sha256` lists the SHA-256 hash of every shipped file and `checks/outputs.sha256` those of
every generated table and figure. Tables are compared as text. Figures are byte-identical with the
fixed timestamp `SOURCE_DATE_EPOCH=0` (set by the scripts) and the Matplotlib version in
`checks/versions.txt`; another Matplotlib version may change the PDF bytes but not the data. The
optional steps recompute Protocols A and B for seed 42 from the included checkpoints and compare every
value with `results/full/` (almost all values are bit-identical; a few may differ in the last digit,
about 1e-16 relative, because NumPy's summation order can differ between builds), and retrain IMBANG
for seed 42 and compare `champion.pt` bit for bit.

**3. Re-run the evaluations and probes on the included checkpoints** (no training)
```bash
python scripts/evaluate.py --out results/full --methods span span_nosafe span_cgrpo span_cgrpo_safe \
       span_entropy span_abscost nscsd ppo maxmc_only          # Protocols A, B and C
python scripts/evaluate.py --out results/ablation_ref --methods ref_fixed ref_random ref_teacher ref_safe_random
python scripts/intensity_sweep.py                               # operating curve over attack intensity
python scripts/adaptive_attacker.py --updates 400               # learned best-response attacker
python scripts/concept_example.py                               # cancellation example
python scripts/safe_member_check.py                             # multi-step check of the safe-side member
python scripts/safe_member_check.py --physics upstream          # the same with assumption A3 violated
python scripts/restoration_probe.py                             # does a reference member restore the signal?
python scripts/human_in_loop.py                                 # simulated operator for ICMP floods
FULL=1 python scripts/cliff_probe.py span span_nosafe span_cgrpo span_cgrpo_safe nscsd grpo_vanilla ppo
```
All evaluations use common random numbers, so for a given seed and scenario every defender faces
identical traffic.

**4. Retrain from scratch** (optional). One run takes about 2.6 minutes on one core of a 2.1 GHz Xeon.
```bash
python scripts/train.py --method span --seed 42                 # one IMBANG run -> runs/inline/span/seed42
MAIN="span span_nosafe span_cgrpo ref_teacher ref_fixed ref_random ref_safe_random ppo" \
ABL="" JOBS=4 bash scripts/run_all.sh                           # main methods, seeds 42-51
```
Sentinel can be retrained with its own code for any number of generations (one generation is 100
learning windows); `bash scripts/sentinel_long_resume.sh` reruns the twenty runs of the paper (seeds
42-51 at 2,000 and 13,500 generations, about three hours per long run on one core). Runs resume from
snapshots saved every 250 generations if interrupted, with identical results.
Retraining overwrites the checkpoints in `runs/inline/`; use `--out runs/timing` with
`scripts/train.py` to time runs without touching them.

## Method names

The code predates the final name of the method. In file names and CSV columns, methods appear as:

| Code name | Method in the paper |
|---|---|
| `span` | **IMBANG** (safe-side reference member and outage budget) |
| `span_nosafe` | GRPO + budget, no reference member |
| `span_cgrpo` | Constrained GRPO (C-GRPO): channel-wise cost normalisation |
| `ref_teacher` | reference slot filled by Sentinel's action (expert teacher) |
| `ref_fixed` | reference slot filled by a fixed conservative action |
| `ref_random` | reference slot filled by a random action |
| `ref_safe_random` | IMBANG plus a random-action member |
| `span_cgrpo_safe` | IMBANG with C-GRPO normalisation |
| `span_entropy`, `span_abscost` | GRPO + budget with six times the entropy weight / an uncentred cost |
| `nscsd` | GRPO without a budget |
| `grpo_vanilla` | plain GRPO |
| `maxmc_only` | MaxMC curriculum without a budget |
| `ppo` | PPO + shield with the same simulator budget |
| `ppo_lag` | PPO-Lagrangian + shield (same outage budget and selection as IMBANG) |
| `span_k02`, `span_k10`, `span_umild` | IMBANG with budget 0.02 / 0.10 / shift u ~ U(0.5, 0.9) |
| `span@200k`, `span@600k` | IMBANG trained for 0.2M / 0.6M learning windows (`runs_rev/`) |
| `Sentinel` | Sentinel's released `best_benchmark` checkpoints (`Sentinel-safety`: `best_safety`) |
| `Sentinel-retrained`, `Sentinel@1.35M` | Sentinel retrained with its own code for 2,000 / 13,500 generations (`runs_rev/sentinel_long/`) |

In the CSV files, `benchmark` is the composite score, `severe` is severe outages per 500 windows,
`leakage` is the share of attack traffic delivered and `quality` is service quality.

## Where each result comes from

| Result in the paper | Data | Produced by | Tabulated or plotted by |
|---|---|---|---|
| Main comparison (every metric, eight scenarios) | `results/full/protocolB_by_seed.csv` | `evaluate.py` | `coml_assets.py`, `tnsm_assets.py` |
| Reference-slot ablation | `results/full/`, `results/ablation_ref/`, `runs/inline/*/seed*/history.csv` | `train.py`, `evaluate.py` | `coml_assets.py` |
| Generalisation (stress tests, ICMP, Sentinel's attackers, red team, learned attacker) | `results/full/protocol{A,B,C}_by_seed.csv`, `results/adaptive_attacker_by_seed.csv` | `evaluate.py`, `adaptive_attacker.py` | `coml_assets.py` |
| Cancellation example | `results/concept_example.json` | `concept_example.py` | `concept_example.py --plot` |
| 80-checkpoint mechanism evidence | `results/cliff_probe_final_by_seed.csv` | `cliff_probe.py` | `icc_assets.py` |
| Training dynamics | `runs/inline/{span,span_cgrpo,span_nosafe}/seed*/history.csv` | `train.py` | `nl_assets.py` |
| Operating curve over intensity | `results/intensity_sweep_by_seed.csv` | `intensity_sweep.py` | `nl_assets.py` |
| Restoration probe | `results/restoration_probe_by_seed.csv` | `restoration_probe.py` | `supp_assets.py` |
| Multi-step safety check (and with A3 violated) | `results/safe_member_check{,_upstream}_by_seed.csv` | `safe_member_check.py` | `supp_assets.py` |
| Training cost | `results/compute_timing_by_seed.csv` | `train.py --out runs/timing` | `supp_assets.py` |
| Simulated operator for ICMP floods | `results/human/` | `human_in_loop.py` | `supp_assets.py` |
| Rule-tree fidelity, certified shield constants | `runs/inline/span/seed*/meta.json` | `train.py` | `supp_assets.py` |
| Port check against Sentinel's published results | `results/reproduction.csv` | `diagnostics.py` | `supp_assets.py` |
| Controls: equal budget, PPO-Lagrangian, Sentinel lowest-outage, final checkpoints, sensitivity | `results/revision/protocolB_by_seed.csv`, `results/full/` | `revision_eval.py protocolB` | `tnsm_assets.py` |
| Outage decomposition (unavoidable vs mitigation-induced) | `results/revision/outage_decomposition_by_seed.csv` | `revision_eval.py decompose` | `tnsm_assets.py` |
| Benign-load sensitivity | `results/revision/load_sensitivity_by_seed.csv` | `revision_eval.py load` | `tnsm_assets.py` |
| Simulator-window accounting | `results/revision/window_count_span_{500,74}.json` | `count_windows.py` | `tnsm_assets.py` |
| Sentinel retrained at 0.2M and 1.35M learning windows | `results/revision/sentinel_long_by_seed.csv`, `runs_rev/sentinel_long/` | `sentinel_long.py`, `sentinel_long_resume.sh`, `revision_eval.py sentinel_long` | `tnsm_assets.py` |

## Settings

All settings were fixed before the ten-seed runs: seeds 42-51; 500 iterations with B = 32 contexts,
G = 8 members per group and horizon H = 8; validation every 20 iterations; Adam with learning rate
3e-4, clipping 0.2, KL weight 0.02 and entropy weight 0.005; outage budget 0.05 with multiplier step 4;
safe-side shift u ~ U(0.2, 0.8). ICMP traffic is never seen in training or model selection.

## Scope

All results come from Sentinel's simulator, a window-level fluid model with one bottleneck, not from
production traffic.

## Licence

MIT (see `LICENSE`). The simulator and shield port is derived from Sentinel's MIT-licensed code; see
`NOTICE`.
