# IMBANG: changes made after the IEEE Networking Letters review (NL2026-0522)

Revised for IEEE Communications Letters (`paper/coml/imbang_coml.pdf`, 4 pages; supplement
`paper/coml/supp/imbang_supplementary.pdf`, 13 pages). Section, table and figure numbers refer to
the revised letter; S-numbers refer to the supplement.

**Restructured for readability.** The letter now follows the usual Communications Letters layout:
Introduction with three bulleted contributions (related work folded in), System Model and Problem
Formulation, the IMBANG Method (A. why GRPO loses the constraint, B. the safe-side member,
C. training procedure with Algorithm 1), Simulation Results (setup, comparison with Sentinel,
ablation, generalisation), Conclusion. A new Fig. 2 shows one real training group in which the
outage penalty cancels and how the safe-side member restores it, so the contribution is visible
at a glance. The title now states the contribution.

## Reviewer 1

| # | Comment | Change |
|---|---|---|
| 1 | How general is the cancellation result? | Proposition 1 now covers any per-member cost and any advantage invariant to a common shift within a group, including Constrained GRPO's channel-wise form. Sec. III-A states that nothing specific to Sentinel's reward is used, and Fig. 2 illustrates the effect on a real group. The introduction names threshold-type network costs (outage counts, SLA violations, packet-loss events) as typical cases. |
| 2 | State the guarantee precisely; what if the assumptions fail? | Sec. III-B lists assumptions A1-A3 (monotone collateral damage, clamp-type shield rules with action-independent triggers, congestion on the offered load). It states that the guarantee follows from these, not from a fallback policy, and that it is local to one window. New experiment: with A3 violated (filtering upstream of the bottleneck), the safe-shifted copy has more severe windows in 16-21% of flash-crowd episodes (Table S20). Under A1-A3, in 1,800 episodes it never had more (Table S5). |
| 3 | Report the underlying metrics separately | Table I now gives composite score, severe outages, leakage (= 1 - mitigation rate) and service quality for all eight scenarios, each Holm-tested. It also marks where IMBANG is worse (quality on mild floods). Every metric with its 95% CI for all four main defenders is in Tables S8-S9. |
| 4 | Uncertainty and stability across seeds | Table I gives the 95% CI of every metric. The text states that IMBANG scores higher than Sentinel on every one of the ten seeds. Per-seed results are in Table S16 and Fig. S1. |
| 5 | Transfer beyond training conditions | New Table III covers five tests: held-out stress scenarios, the unseen ICMP family, Sentinel's own co-trained attackers, a scenario-space red team, and a new learned best-response attacker (PPO, 400 updates, trained against each frozen defender). IMBANG is significantly better on the first four. All defenders, Sentinel included, fail against the learned attacker; this is reported as a limitation. Fig. 4 gives the intensity sweep. |

## Reviewer 2

| # | Comment | Change |
|---|---|---|
| a | Distinguish from reference-sample approaches; show the construction's independent benefit; local monotonicity vs restoring the signal | The introduction contrasts IMBANG with expert reference samples. New ablation (Table II, S18) keeps everything fixed and varies only the reference member: none, Sentinel as expert teacher, fixed conservative action, random action, safe-side + random, and safe-side (IMBANG). Every member helps. The expert teacher meets the budget in 3/10 seeds, fixed in 5/10, random in 6/10 (slightly higher score from lower leakage, but significantly lower service quality). Only variants with the safe-side member reach 9/10, with the best quality. Sec. III-B states that monotonicity is local and restores the signal only where a gentler action avoids an outage. A probe measures restoration directly (Table S19). |
| b | Training time and hardware, including validation and prioritised sampling | All phases timed on one core of an Intel Xeon at 2.1 GHz (Sec. IV-D, Table S22). IMBANG takes 2.6 min per run, C-GRPO 2.5 min, PPO 1.9 min. Validation plus prioritised sampling take 14 s (9%). Shield tuning (42 s) is shared by all GRPO variants. The safe-side member adds about 5%. Retraining reproduces the checkpoints bit for bit. |

## Reviewer 3

| # | Comment | Change |
|---|---|---|
| 1 | Intuitive explanation of the composite score | Sec. II explains each term and gives a worked example (-0.45 vs -0.90). |
| 2 | Equation references for R_g, A_g, K_g | Eqs. (1)-(5) are numbered; R_g and A_g are defined in Eq. (5) and K_g in the sentence before it. |
| 3, 6 | Intuitive definition of span rate | "The share of groups whose members differ in outage count" (Sec. III-A); Fig. 2 shows a group where it is zero. |
| 4 | How the shield works | Sec. II describes the rules with an example, and A2 in Sec. III-B their clamp structure; full rules in Table S4. |
| 5 | Why seeds 42-51 | They are the seeds of Sentinel's ten released checkpoints, fixed in advance, so every comparison is paired (Sec. IV-A). |
| 7 | Emphasise the 99.8% tree accuracy | Stated with the 99.8% figure and its practical use in Sec. IV-D. |
| 8 | Key hyperparameters in the text | Sec. III-C lists all key values; Algorithm 1 shows the iteration. |
| 9 | Training cost unchanged by the member | Stated in Sec. III-C and measured in Sec. IV-D (+5%). |
| 10 | Mitigation / future work for limitations | Each limitation now has a concrete next step: an ICMP-aware shield rule, a congestion-aware safe direction, adversarial training, trace-driven validation. |
| 11 | Expanded figure captions | Captions of Figs. 2-4 now explain the panels and what to read from them. |
| 12 | Why MaxMC sampling helps | Sec. III-C: levels on which the policy falls furthest below its best past score are replayed most. |
| 13 | Practical effect of λ | Sec. III-C (price of outages rises while the budget is violated) and Figs. 2-3. |
| 14 | Consistent notation | "Severe outage" lower case throughout; equations use one notation. |
| 15 | Brief description of attack families | Sec. II describes SYN, UDP, ICMP, HTTP and mixed floods in one sentence. |

## Scripts and data for the new experiments

- `scripts/train.py` variants `ref_teacher`, `ref_fixed`, `ref_random`, `ref_safe_random`;
  results in `results/ablation_ref/`.
- `scripts/adaptive_attacker.py` -> `results/adaptive_attacker_by_seed.csv`.
- `scripts/safe_member_check.py --physics upstream` -> `results/safe_member_check_upstream_by_seed.csv`.
- `scripts/restoration_probe.py` -> `results/restoration_probe_by_seed.csv`.
- Timing: `results/compute_timing_by_seed.csv`.
