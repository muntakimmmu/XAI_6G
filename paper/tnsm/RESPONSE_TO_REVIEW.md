# Response to the reviewer — IMBANG (IEEE TNSM)

We thank the reviewer for a careful and constructive review. We ran five new sets of experiments and
revised the manuscript throughout. All new numbers are paired with the existing results by seed and
traffic (common random numbers, seeds 42-51), come from files in the released archive
(`results/revision/`), and are produced by `scripts/revision_eval.py` and `scripts/count_windows.py`.
The revised manuscript remains within ten pages.

Summary of new evidence (Table IV of the revised manuscript, "Controls for Training Budget, Explicit
Constraint, Model Selection and Stability"; eight test scenarios, ten seeds):

| Method | Learning windows | Composite ↑ | Severe / 500 ↓ | 5% budget met (test) |
|---|---|---|---|---|
| Sentinel (released, best composite) | 0.2M | -0.304 | 34.4 | 2/10 |
| Sentinel, lowest-outage checkpoint | 0.2M | -0.313 | 34.3 | 2/10 |
| Sentinel, final checkpoint | 0.2M | -0.352 | 49.8 | 2/10 |
| PPO + shield | 1.35M | -0.276 | 19.6 | 6/10 |
| **PPO-Lagrangian + shield (new)** | 1.35M | -0.273 | 12.6 | 8/10 |
| GRPO + budget, no reference | 1.35M | -0.253 | 36.5 | 6/10 |
| **IMBANG at Sentinel's budget (new)** | 0.2M | -0.263 | 18.5 | 6/10 |
| **IMBANG (new)** | 0.6M | -0.248 | 12.9 | 10/10 |
| IMBANG | 1.35M | -0.246 | 14.8 | 10/10 |
| IMBANG, final checkpoint | 1.35M | -0.247 | 15.5 | 8/10 |
| **IMBANG, κ = 0.02 / 0.10 / u ~ U(0.5,0.9) (new)** | 1.35M | -0.251 / -0.247 / -0.241 | 10.0 / 13.3 / 16.5 | 10 / 10 / 9 of 10 |

## Major comment 1 — Fairness of the comparison with Sentinel (training budget)

**New experiment.** We trained IMBANG for 74 and 221 iterations, i.e. 0.2M (Sentinel's budget) and
0.6M learning windows, ten seeds each. At Sentinel's own budget, IMBANG scores higher than Sentinel on
all ten seeds (-0.263 vs -0.304, paired t-test p = 2×10⁻⁴) and has fewer severe outages (18.5 vs 34.4,
p = 0.03); it meets the budget on 6/10 test seeds against 2/10. At 0.6M windows it already matches its
full-budget result. The advantage over Sentinel is therefore not a consequence of the larger budget.

**Consistent accounting.** We instrumented the simulator and now report all windows (Section VII-B):
a full IMBANG run uses 1.36M learning windows plus 3.8M evaluation-only windows (curriculum scoring
2.67M, shield tuning 0.85M, validation 0.20M, distillation 0.10M) that no gradient sees. Sentinel uses
0.2M learning windows, shared by defender and attacker, plus about 0.16M validation windows. At equal
learning budget IMBANG still uses 0.86M windows in total against about 0.36M for Sentinel; we state this
explicitly in Section VIII-A. Retraining Sentinel at other budgets was not feasible within the revision;
we therefore followed the reviewer's alternative and reduced IMBANG's budget.

## Major comment 2 — Is replacing Sentinel necessary, or would a constraint suffice?

**New experiments.**
- *Sentinel with availability-aware selection:* Sentinel's released `best_safety` checkpoints (selected by
  its own validation for fewest outages) do not improve availability (34.3 outages, 2/10 seeds). L1 and
  L2 are therefore not a matter of model selection.
- *PPO-Lagrangian + shield:* PPO with a critic and exactly IMBANG's outage budget, dual ascent and
  feasibility-first selection. An explicit constraint helps substantially: 12.6 outages (not
  significantly different from IMBANG's 14.8) and 8/10 test seeds. It does so by leaking more attack
  traffic (0.875 vs 0.839), so its composite score remains lower (-0.273 vs -0.246, p < 10⁻⁴), and it
  needs a learned critic.

We now state the conclusion the reviewer anticipated: comparable availability with one learned component
fewer and a higher composite score is what the redesign buys (Section VIII-A). Retraining Sentinel's full
co-evolution with a constraint was beyond the revision; the PPO-Lagrangian row isolates the constraint
from the architecture.

**Q3 (safe-side member vs feasibility-first selection).** "GRPO + budget, no reference" uses the same
budget and the same feasibility-first selection as IMBANG but no safe-side member: 36.5 outages, 1/10
seeds feasible in training, 6/10 at test. The difference to IMBANG (14.8, 9/10, 10/10) is attributable to
the safe-side member; the text now says so explicitly (Section VIII-B).

## Major comment 3 — Novelty claims

- Proposition 1 is now presented as elementary algebra, with C-GRPO's observation that normalisation
  distorts Lagrangian signals acknowledged (Section III-C). What we claim as new is its consequence on
  overloaded links and the remedy.
- The safe-side member is now named the principal contribution in the abstract, the contributions and the
  new Table II ("What IMBANG Inherits, Adapts and Introduces").
- We distinguish removing the degeneracy from guaranteeing it (Section VI-B): the member restores
  sensitivity to λ only in groups where its outage count differs; if it suffers the same outages, the
  group remains degenerate. Proposition 2 guarantees only that any difference is in the safe direction.

## Major comment 4 — Training stability relative to Sentinel

**New evidence on the same yardstick.** Evaluating final and selected checkpoints on the eight test
scenarios: Sentinel's final checkpoints degrade from -0.304 to -0.352 and from 34.4 to 49.8 outages; IMBANG's
final checkpoints match its selected ones (-0.247, 15.5). From the training logs: Sentinel's validation
score falls by 0.19 on average from its peak, five of ten seeds peak at the first validation round
(generation 50 of 2,000), and four seeds end with a 26% outage rate; IMBANG's validation score falls by
0.007 from its peak. Because the two validation batteries differ, we report the log-based numbers only as
supporting evidence and base the claim on the same-yardstick comparison (Sections II and VIII-A, Table IV).
We also report training time (2.6 min per run) and the full simulator accounting (comment 1).

## Major comment 5 — The guarantee is conditional

We replaced all claims of "resolving" with "addressing ... within the evaluated environment" (abstract,
introduction, discussion, conclusion), and Section VI-B now states explicitly that Proposition 2 neither
guarantees budget compliance of the deployed policy nor restores sensitivity in every group, and that it
holds per window under A1-A3. The 1,800-episode check and the A3-violation experiment remain.

## Major comment 6 — Network model; congestion- vs mitigation-induced outages; sensitivity

**New analysis: outage decomposition.** A severe outage is unavoidable when the offered load exceeds 2C
(ρ < 0.5). This occurs only during flash crowds and accounts for 2.3 outages per 500 windows for every
defender. The remaining outages are mitigation-induced: 32.0 for Sentinel, 12.5 for IMBANG (a 61%
reduction); under strong and pulsing floods every outage is mitigation-induced (Section VIII-A).

**New sensitivity analyses.**
- Outage budget: κ = 0.02 lowers outages to 10.0 at a small score cost (-0.251); κ = 0.10 changes little.
- Strength of the safe-side shift: u ~ U(0.5, 0.9) keeps the budget on 9/10 seeds (16.5 outages).
- Benign load: at 1.25× nominal load IMBANG still has the best score (-0.341 vs -0.387) and fewest
  outages (83.8 vs 90.3); at 1.5× all defenders suffer about 163 outages and none meets the budget. We
  report this as a limitation: the advantage narrows as load approaches capacity (Section IX-B).

## Major comment 7 — Adaptive attacks

We now state that the absence of a significant difference does not establish equal robustness, and
position IMBANG as "an availability-aware alternative to Sentinel under the evaluated attack
distributions" (Section VIII-C); severe outages exceed 60% of windows for all defenders.

## Minor comments

| Location | Change |
|---|---|
| "most complete design to date" | "a closely related recent framework" |
| "no prior work describes" | "to our knowledge has not been examined for threshold-type network costs" |
| Table I | L4 separated under "Arises when co-evolution is replaced by GRPO"; L3 now with measured evidence |
| Shield retained / retuned | Stated in Sections I and IV-C; Table II |
| Fig. 2 novel components | New components marked ★; caption refers to Table II |
| Eq. (1) zero benign load | CD_t := 0 when L_t = 0 |
| Eq. (4) | Expectation over the training scenario distribution and episodes of 100 windows |
| Prop. 1, zero variance | Proof handles s_O = 0 explicitly |
| "only the continuous leakage term" | "only the continuous terms of the score, leakage and service quality" |
| "certified shield tuning" | "validation-gated shield tuning" throughout, incl. Fig. 2 |
| Eq. (7) reduction | Averaged over the reference windows of a minibatch; full training objective added (Eq. 8) |
| 1.35M windows | Accounting given in Section VII-B (comment 1) |
| PPO comparison | "higher mean in all eight scenarios, significantly so in seven" |
| Non-significant comparisons | "we detect no significant difference" instead of "matches" |
| Tree fidelity | Threshold and drop MAE 0.013 and 0.017 reported with focus accuracy 99.8% |
| "resolves all four" | "addresses all four" |

## Answers to the reviewer's questions

- **Q1** Yes: at 0.2M learning windows IMBANG scores higher than Sentinel on all ten seeds and has fewer
  outages; total simulator use including evaluation-only runs is still higher (0.86M vs 0.36M).
- **Q2** Sentinel with outage-aware selection: no improvement. PPO-Lagrangian: comparable outages, lower
  score, more leakage, 8/10 vs 10/10 seeds.
- **Q3** With identical budget and selection, removing the safe-side member raises outages from 14.8 to
  36.5 and lowers training feasibility from 9/10 to 1/10 seeds.
- **Q4** Yes, on the same yardstick: Sentinel's final checkpoints degrade (34.4 → 49.8 outages), IMBANG's
  do not (14.8 → 15.5).
- **Q5** In groups where the gentler action avoids an outage that at least one policy member suffers;
  never otherwise (Section VI-B). Within cancelled groups this happens in 65-80% of groups under
  polymorphic floods and 20% under strong floods.
- **Q6** See comment 6: robust to κ and u; advantage narrows at 1.25× benign load and vanishes at 1.5×.
- **Q7** Table II: simulator, scenarios, telemetry, actor and shield rules inherited; GRPO and MaxMC
  adapted; outage budget with feasibility-first selection is standard but new to this setting; the
  cancellation analysis and the safe-side member are new, the latter being the principal contribution.

## Space

To keep ten pages we removed Algorithm 1 (Fig. 2b shows the same iteration and Eq. 8 the update) and
the 80-checkpoint scatter figure (its statistics, r = 0.91 and r = -0.61, remain in Section V-C), and
replaced the related-work positioning table by Table II, which answers Q7.
