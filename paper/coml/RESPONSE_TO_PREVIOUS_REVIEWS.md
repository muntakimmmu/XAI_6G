# IMBANG: changes made after the IEEE Networking Letters review (NL2026-0522)

Revised for IEEE Communications Letters (`paper/coml/imbang_coml.pdf`, 4 pages; supplement
`paper/coml/supp/imbang_supplementary.pdf`, 14 pages). Section, table and figure numbers refer to
the revised letter; S-numbers refer to the supplement.

**Restructured for readability.** The letter now follows the usual Communications Letters layout:
Introduction with three bulleted contributions (related work folded in), System Model and Problem
Formulation, the IMBANG Method (A. why GRPO loses the constraint, B. the safe-side member,
C. training procedure with Algorithm 1), Simulation Results (setup, comparison with PPO and
Sentinel, ablation, generalisation), Conclusion. The letter is self-contained: it cites no
supplementary item, and every number it relies on is stated in its text or tables. A new Fig. 2 shows one real training group in which the
outage penalty cancels and how the safe-side member restores it, so the contribution is visible
at a glance. The title now states the contribution.

## Reviewer 1

| # | Comment | Change |
|---|---|---|
| 1 | How general is the cancellation result? | Proposition 1 now covers any per-member cost and any advantage invariant to a common shift within a group, including Constrained GRPO's channel-wise form. Sec. III-A states that nothing specific to Sentinel's reward is used, and Fig. 2 illustrates the effect on a real group. The introduction names threshold-type network costs (outage counts, SLA violations, packet-loss events) as typical cases. |
| 2 | State the guarantee precisely; what if the assumptions fail? | Sec. III-B lists assumptions A1-A3 (monotone collateral damage, clamp-type shield rules with action-independent triggers, congestion on the offered load). It states that the guarantee follows from these, not from a fallback policy, and that it is local to one window. New experiment: with A3 violated (filtering upstream of the bottleneck), the safe-shifted copy has more severe windows in 16-21% of flash-crowd episodes (Table S20). Under A1-A3, in 1,800 episodes it never had more (Table S5). |
| 3 | Report the underlying metrics separately | Table I now gives composite score, severe outages, leakage (= 1 - mitigation rate) and service quality for all eight scenarios, each Holm-tested. It also marks where IMBANG is worse (quality on mild floods). Every metric with its 95% CI for all four main defenders is in Tables S8-S9. |
| 4 | Uncertainty and stability across seeds | Table I gives the 95% CI of every metric. The text states precisely that IMBANG's scenario-average score is higher than Sentinel's on every one of the ten seeds, and higher in 77 of 80 scenario-seed pairs. Per-seed results are in Table S16 and Fig. S1. |
| 5 | Transfer beyond training conditions | New Table III covers five tests: held-out stress scenarios, the unseen ICMP family, Sentinel's own co-trained attackers, a scenario-space red team, and a new learned best-response attacker (PPO, 400 updates, trained against each frozen defender). With Holm correction over the five tests, IMBANG is significantly better on the stress tests and against the red team, and higher but not significantly on ICMP and Sentinel's attackers (adjusted p = 0.07 and 0.06). All defenders, Sentinel included, fail against the learned attacker; this is reported as a limitation. Sec. IV-D summarises the intensity sweep in numbers; the curve is Fig. S4. |

## Reviewer 2

| # | Comment | Change |
|---|---|---|
| a | Distinguish from reference-sample approaches; show the construction's independent benefit; local monotonicity vs restoring the signal | The introduction contrasts IMBANG with expert reference samples. New ablation (Table II, S18) keeps everything fixed and varies only the reference member: none, Sentinel as expert teacher, fixed conservative action, random action, safe-side + random, and safe-side (IMBANG). Every member helps. The expert teacher meets the budget in 3/10 seeds, fixed in 5/10, random in 6/10 (slightly higher score from lower leakage, but significantly lower service quality). Only variants with the safe-side member reach 9/10, with the best quality. At test, random and safe-side members both meet the budget on all ten seeds, and their composite scores do not differ; the letter says so and states the safe-side member's added value as the guarantee, validation reliability and service quality. Sec. III-B states that monotonicity is local and restores the signal only where a gentler action avoids an outage. A probe measures restoration directly (Table S19). |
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
| 10 | Mitigation / future work for limitations | Each limitation now has a concrete next step: an ICMP-aware shield rule, a congestion-aware safe direction, trace-driven validation; robustness to a learned best response is stated as open. |
| 11 | Expanded figure captions | The captions of Figs. 1-2 and Tables I-III explain what to read from them. The training-dynamics and operating-curve figures moved to the supplement (Figs. S1, S4) to keep the letter within four pages; their key numbers are in the text. |
| 12 | Why MaxMC sampling helps | Sec. III-C: levels on which the policy falls furthest below its best past score are replayed most. |
| 13 | Practical effect of λ | Sec. III-C (price of outages rises while the budget is violated), Fig. 2(b)-(c), and Sec. IV-C (λ ends at 7.7 without a reference member, 0.4 with the safe-side member); curves in Fig. S1. |
| 14 | Consistent notation | "Severe outage" lower case throughout; equations use one notation. |
| 15 | Brief description of attack families | Sec. II describes SYN, UDP, ICMP, HTTP and mixed floods in one sentence. |

## Pre-submission review (points M1-M8, minor 1-10)

| # | Point | Change in the letter |
|---|---|---|
| M1 | Unequal training budgets; budget-matched baseline under-reported | Sec. IV-A states the budgets (Sentinel: 2,000 generations, 0.2M windows, shaped reward; IMBANG, C-GRPO, PPO: about 1.35M windows on the composite score) and names PPO the controlled baseline. Table I now shows Sentinel, PPO and IMBANG side by side with Holm marks against both; the abstract and contributions lead with the PPO comparison (higher score in 7 of 8 scenarios). |
| M2 | Random reference member as good as the safe-side member | The contribution is reframed: any reference member restores the signal; the safe-side member adds a guarantee, validation reliability (9/10 vs 6/10) and the best quality. Table II adds test-time budget compliance (random and IMBANG both 10/10). |
| M3 | No gain over C-GRPO in composite score | Stated in the contributions, Sec. IV-C and the conclusion; C-GRPO meets the budget in 3/10 validation and 7/10 test seeds. |
| M4 | "Explains" overstated for correlational evidence | "Is consistent with"; Sec. III-A says the correlations are no proof and points to the ablation. |
| M5 | Propositions oversold | Proposition 1 is called an elementary property in the abstract and contributions; Proposition 2 is labelled a simple monotonicity result. |
| M6 | Fig. 2 described as a training group | The caption says it is a probe group from a budget-only checkpoint with an appended safe-side member, the first such group of 64. |
| M7 | "Every scenario and every seed" imprecise | Higher seed-average score in all eight scenarios, higher scenario-average score on every seed, 77 of 80 scenario-seed pairs. |
| M8 | 6G framing; simulator limits | Opening sentence and keywords no longer claim 6G; Sec. II states that the model is a window-level fluid abstraction without packets, transport dynamics or traces. |
| m1 | Undefined components | Sec. III-C defines shield probes, archive elite, champion, KL anchor and certified shield tuning. |
| m2 | What is new and what is shared | Sec. II and III-C: the budget, propositions and safe-side member are new; shield, curriculum and actor are shared by all GRPO variants. |
| m3 | Acronym | Expanded once, in Sec. III-B, instead of in the contributions. |
| m4 | η_kf, α(τ), the 12 features | Defined in Sec. II. |
| m5 | Multiple comparisons in Tables II-III | Holm correction over the nine comparisons (Table II) and the five tests (Table III). |
| m6 | Incomplete references | ARMOR authors added; arXiv entries without venue are cited as preprints; three non-essential references removed. |
| m7 | "Wins" in the abstract; baseline not named | Abstract rewritten without "wins"; it names PPO with the same budget and Sentinel. |
| m8 | Mild-flood trade-off only stated late | Stated in the contributions (1% fewer users served under mild floods). |
| m9 | Adaptive heuristic and leakage missing from Table II | Both added. |
| m10 | Conflict of interest | Disclosed in the cover letter. |

## Scripts and data for the new experiments

- `scripts/train.py` variants `ref_teacher`, `ref_fixed`, `ref_random`, `ref_safe_random`;
  results in `results/ablation_ref/`.
- `scripts/adaptive_attacker.py` -> `results/adaptive_attacker_by_seed.csv`.
- `scripts/safe_member_check.py --physics upstream` -> `results/safe_member_check_upstream_by_seed.csv`.
- `scripts/restoration_probe.py` -> `results/restoration_probe_by_seed.csv`.
- Timing: `results/compute_timing_by_seed.csv`.
