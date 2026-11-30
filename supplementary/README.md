# IMBANG: supplementary material

Supplementary material for the letter *IMBANG: Balancing DDoS Mitigation and Service Outages with
Safety-Spanning Group-Relative Policy Optimisation* (M. Rahaman, A. Mahmud, A. Chehri),
submitted to IEEE Communications Letters.

IMBANG stands for **I**nterpretable, **M**onotone-safe, **B**udgeted, **A**dversary-free,
**N**euro-symbolic **G**RPO. The archive contains:

- the simulator, the training code and the evaluation code;
- the per-seed results behind every table and figure;
- the trained checkpoints (10 seeds) of every method reported in the letter;
- the supplementary document `IMBANG_supplementary_material.pdf`: full simulator and shield
  specification, complete proofs, all settings, extended results and the experiments added in
  revision (Tables S1-S22, Figs. S1-S6).

Every number in the letter can be regenerated from these files.

## Contents

```
nscsd/              library: batched port of Sentinel's simulator (env.py) and shield (shield.py),
                    scenarios, policy networks, GRPO learner with the reference member (grpo.py),
                    PPO baseline (ppo.py), MaxMC curriculum (archive.py), tree distillation
                    (crystallize.py), rollouts and statistics
scripts/            training, evaluation, probes, and table/figure generation (see below)
tests/              equivalence tests of the port against Sentinel's reference implementation
results/            per-seed CSV files and summaries used in the letter
runs/inline/        trained checkpoints: <method>/seed<42..51>/{champion.pt, final.pt, meta.json,
                    history.csv, tree.pkl, tree_rules.txt}
reference_figures/  Fig. 2 of the letter and Figs. S1, S4 and S6 of the supplement
IMBANG_supplementary_material.pdf   supplementary document
NOTICE              attribution for the parts derived from Sentinel (MIT licence)
```

## Method names used in the code

The code predates the final name. In file names and CSV columns, the methods appear as follows.

| Code name | Name in the letter |
|---|---|
| `span` | **IMBANG** (safe-side reference member) |
| `span_cgrpo` | Constrained GRPO (C-GRPO) |
| `span_nosafe` | GRPO + budget, no reference member |
| `ref_teacher` | reference slot filled by Sentinel's action (expert teacher) |
| `ref_fixed` | reference slot filled by a fixed conservative action |
| `ref_random` | reference slot filled by a random action |
| `ref_safe_random` | IMBANG plus a random-action member |
| `span_cgrpo_safe` | IMBANG + C-GRPO normalisation (supplement) |
| `span_entropy`, `span_abscost` | GRPO + budget with entropy bonus x6 / uncentred cost (supplement) |
| `nscsd` | GRPO, no budget (supplement) |
| `grpo_vanilla` | plain GRPO (supplement) |
| `ppo` | PPO + shield (equal training windows) |
| `maxmc_only` | MaxMC curriculum without a budget (supplement) |
| `Sentinel` | Sentinel's released `best_benchmark` checkpoints |

In the CSV files, `benchmark` is the composite score b, `severe` is severe outages per 500 windows,
`leakage` is the share of attack traffic delivered, and `quality` is service quality.

## Where each result comes from

| Item in the letter | Data | Produced by | Tabulated / plotted by |
|---|---|---|---|
| Fig. 2 (concept: one probe group, cancellation and restoration) | `results/concept_example.json` | `scripts/concept_example.py` | `scripts/concept_example.py --plot` |
| Table I (every metric, Protocol B) | `results/full/protocolB_by_seed.csv` | `scripts/evaluate.py` | `scripts/coml_assets.py` |
| Table II (reference-slot ablation) | `results/full/`, `results/ablation_ref/protocol{B,C}_by_seed.csv`, `runs/inline/*/seed*/history.csv` | `scripts/train.py`, `scripts/evaluate.py` | `scripts/coml_assets.py` |
| Fig. S1 (training dynamics; Sec. IV-C) | `runs/inline/{span,span_cgrpo,span_nosafe}/seed*/history.csv` | `scripts/train.py` | `scripts/nl_assets.py` |
| Table III (generalisation) | `results/full/protocol{A,B,C}_by_seed.csv`, `results/adaptive_attacker_by_seed.csv` | `scripts/evaluate.py`, `scripts/adaptive_attacker.py` | `scripts/coml_assets.py` |
| Fig. S4 (operating curve; Sec. IV-D) | `results/intensity_sweep_by_seed.csv` | `scripts/intensity_sweep.py` | `scripts/nl_assets.py` |
| 80-checkpoint evidence (Sec. III-A; Fig. S6) | `results/cliff_probe_final_by_seed.csv` | `scripts/cliff_probe.py` | `scripts/icc_assets.py` |
| Training cost | `results/compute_timing_by_seed.csv` | `scripts/train.py --out runs/timing` | `scripts/supp_assets.py` (Table S22) |
| Multi-step check of Prop. 2 (Sec. III-B; Table S5) and with A3 violated (Table S20) | `results/safe_member_check_by_seed.csv`, `results/safe_member_check_upstream_by_seed.csv` | `scripts/safe_member_check.py [--physics upstream]` | `scripts/supp_assets.py` |
| Signal-restoration probe (Table S19) | `results/restoration_probe_by_seed.csv` | `scripts/restoration_probe.py` | `scripts/supp_assets.py` |
| ICMP operator playbook (limitations) | `results/human/` | `scripts/human_in_loop.py` | `scripts/supp_assets.py` |
| Interpretability (tree fidelity, shield tuning) | `runs/inline/span/seed*/meta.json` | `scripts/train.py` | `scripts/supp_assets.py` (Table S16) |
| Port check against Sentinel's published results | `results/reproduction.csv` | `scripts/diagnostics.py` | `scripts/supp_assets.py` (Table S3) |

## Setup

Python 3.10 or later; tested with Python 3.11, PyTorch 2.14 (CPU), NumPy 2.4, pandas 3.0,
scikit-learn 1.9, SciPy 1.17 and Matplotlib 3.11. The equivalence tests also need `gymnasium`.

```bash
pip install -r requirements.txt gymnasium
git clone https://github.com/AliAlfatemi/sentinel-ddos ../sentinel-ddos   # reference code and checkpoints
```

Sentinel's checkpoints are not redistributed here. The scripts expect a clone of its public
repository next to this folder; to use another location, set `SENTINEL_REPO=/path/to/sentinel-ddos`.
The comparison uses the released paper-mode run `outputs/run_20260523_200520_paper`.

## Reproducing the results

Run all commands from the top of this folder.

**1. Check the simulator port** (a few seconds):
```bash
python -m pytest -q tests
```

**2. Regenerate the tables and figures from the included results** (about a minute; no training):
```bash
python scripts/icc_assets.py      # Fig. S6 -> paper/icc/figures/
python scripts/concept_example.py --plot   # Fig. 2 -> paper/coml/figures/
python scripts/nl_assets.py       # Figs. S1, S4 -> paper/nl/figures/
python scripts/coml_assets.py     # Tables I-III of the letter -> paper/coml/
python scripts/tnsm_assets.py     # tables and figures of the TNSM version -> paper/tnsm/
python scripts/supp_assets.py     # Tables S1-S22, Figs. S2, S3, S5 -> paper/coml/supp/
```

**3. Re-run the evaluations and probes on the included checkpoints** (no training):
```bash
python scripts/evaluate.py --out results/full --methods span span_nosafe span_cgrpo span_cgrpo_safe \
       span_entropy span_abscost nscsd ppo maxmc_only                # Protocols A, B, C
python scripts/evaluate.py --out results/ablation_ref --methods ref_fixed ref_random ref_teacher ref_safe_random
python scripts/intensity_sweep.py                                     # Fig. S4
python scripts/adaptive_attacker.py --updates 400                     # learned attacker (Table III)
python scripts/concept_example.py                                     # Fig. 2 example group
python scripts/safe_member_check.py; python scripts/safe_member_check.py --physics upstream
python scripts/restoration_probe.py
python scripts/human_in_loop.py
FULL=1 python scripts/cliff_probe.py span span_nosafe span_cgrpo span_cgrpo_safe nscsd grpo_vanilla ppo
```

All evaluations use common random numbers, so for a given seed and scenario every defender faces
identical traffic and the results are deterministic.

**4. Retrain from scratch** (optional). One run takes about 2.6 minutes on one core of a 2.1 GHz
Xeon, and retraining reproduces the included checkpoints bit for bit:
```bash
python scripts/train.py --method span --seed 42             # one IMBANG run -> runs/inline/span/seed42
MAIN="span span_nosafe span_cgrpo ref_teacher ref_fixed ref_random ref_safe_random ppo" \
ABL="" JOBS=4 bash scripts/run_all.sh                        # main methods, seeds 42-51
```
Retraining overwrites the checkpoints in `runs/inline/`; use `--out runs/timing` with
`scripts/train.py` to time runs without touching them.

## Settings

All settings were fixed before the ten-seed runs:
- **Seeds:** 42–51.
- **Training:** 500 iterations; B = 32 contexts and G = 8 members per group; horizon H = 8;
  validation every K = 20 iterations.
- **Optimiser:** Adam, learning rate 3e-4; clipping 0.2; KL weight 0.02; entropy weight 0.005.
- **Outage budget:** κ = 0.05; multiplier step η_λ = 4.
- **Safe-side member:** u ~ U(0.2, 0.8).
- **Held-out traffic:** ICMP is never seen in training or model selection.

## Scope

All results come from Sentinel's simulator, not from production traffic. The port of the simulator
and shield is derived from Sentinel's MIT-licensed code; see `NOTICE`.
