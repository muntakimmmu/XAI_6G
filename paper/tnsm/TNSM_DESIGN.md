# IMBANG for IEEE TNSM: exemplar analysis and paper design

## 1. Closest TNSM papers and what they look like

| Paper | Why it is close | Length | Figures / tables | References |
|---|---|---|---|---|
| Alfatemi et al., *Sentinel*, TNSM 23 (2026) 7252-7261 | Our baseline; same simulator, shield, scenarios | 10 pp. | (paywalled) | 30 |
| Hammar & Stadler, *Learning Near-Optimal Intrusion Responses Against Dynamic Attackers*, TNSM 21(1) (2024) 1158-1177 | RL defender, adversary, theory with proofs, simulation + emulation | 20 pp. | 14 fig., 0 tab. | 187 |
| Doriguzzi-Corin et al., *LUCID*, TNSM 17(2) (2020) 876-889 | DDoS, deep learning, edge use case | 14 pp. | 5 fig., 11 tab. | 77 |
| PHaul (i2CAT), *A PPO-based forwarding agent ...*, TNSM (2024) | Recent PPO agent for network management; simulation-based | 18 pp. (preprint) | 14 fig., 1 tab. | 26 |
| Hasan et al., *From Detection to Policy: Closed-Loop DDoS Management in 5G/B5G*, TNSM 23 (2026) 5155-5167 | Closed-loop DDoS mitigation that trades blocking against collateral damage | 13 pp. | (paywalled) | - |

Other close Transactions papers to cite: Luo et al., TMC 25(6) 2026 (DDPG edge-DDoS mitigation under
uncertainty); Wang et al., TDSC 23(4) 2026 (QoE-ensured edge DDoS mitigation, potential game);
Pan et al., TDSC 23(3) 2026 (fairness-aware edge DDoS mitigation, game).

## 2. The common TNSM pattern

1. **Abstract (150-200 words)**: operational problem -> gap -> method -> numbered or listed contributions
   -> headline numbers -> practical relevance. (LUCID enumerates four contributions in the abstract.)
2. **Introduction (about 1.5 pages)**: operator context; two named challenges (Hammar: the
   simulation-to-reality gap and the dynamic attacker); "In this paper" paragraph; a framework
   figure early (Hammar Fig. 2, PHaul architecture); an enumerated contribution list (3-4 items,
   one of them reproducibility / open code); relation to the authors' earlier work; a roadmap.
3. **Related work as its own section** (TNSM requires it), split by theme; PHaul adds a
   *summary table of the state of the art*.
4. **Use case / system and threat model** before any method (Hammar Sec. II "The intrusion response
   use case"; INDDoS "Threat model and deployment scenario").
5. **Formal model and theory**: problem as an MDP or game, structural results as theorems; long
   proofs in an appendix (Hammar).
6. **Method**: design principles first (PHaul "Design principles"), then components, then the
   algorithm box; an "implementation discussion" subsection.
7. **Experimental setup**: datasets or scenarios, baselines, metrics, statistics, hyperparameter table.
8. **Results as numbered experiments or questions** (INDDoS "Exp. 1, Exp. 2"; PHaul "training",
   "inference vs competing heuristics", "execution time", "untrained topologies").
   Typical extra subsections: training cost / execution time, robustness to untrained conditions.
9. **Discussion**: enumerated key findings (Hammar (i)-(iv)), limitations, deployment implications,
   future directions (LUCID "Discussion", "Future directions").
10. **Conclusion and future work**; code availability statement (PHaul, footnote with repository).

## 3. How our material maps onto this pattern

| TNSM section | Source in our material | Change |
|---|---|---|
| Abstract (<=200 words) | letter abstract | Expanded: operator framing, three contributions, PPO and Sentinel numbers, budget compliance |
| I Introduction | letter Sec. I | Operator framing (availability vs mitigation), two challenges, Fig. 1 framework, four contributions, roadmap |
| II Related work + Table I | letter Sec. I, refs | New section: A. learning-based DDoS mitigation (Sentinel, Luo, TDSC games, Hasan, LUCID, Hammar); B. safe/constrained RL in networking; C. group-relative optimisation and its failure modes; summary table |
| III System, threat model, problem | letter Sec. II + supp. S2-S3 | Full traffic/service model, shield rule table, threat model, constrained POMDP |
| IV Why GRPO loses the constraint | letter III-A + supp. S4, S7 | Proposition 1 with proof, overload mechanism, 80-checkpoint evidence (figure) |
| V IMBANG | letter III-B/C + supp. S5 | Design principles, safe-side member + Prop. 2 with proof, budget and selection, curriculum, certified shield tuning, Algorithm 1, rule distillation |
| VI Experimental setup | letter IV-A + supp. S6 | Simulator port, baselines (budget-matched PPO, C-GRPO, Sentinel, adaptive heuristic), protocols A/B/C + learned attacker, statistics, hyperparameters |
| VII Results (RQ1-RQ5) | letter IV + supp. S7-S10 | RQ1 comparison; RQ2 what restores the constraint; RQ3 generalisation; RQ4 how far the guarantee holds; RQ5 cost and interpretability |
| VIII Discussion | letter limitations + supp. S9 | Key findings (i)-(v); limitations and threats to validity; deployment guidance |
| IX Conclusion | letter Sec. V | - |

Target length: 10-12 pages (10 free; US$220 per extra page up to 16).

## 4. Open items before submission

- Public code URL (GitHub or Zenodo): the exemplars open-source their code; we have not decided.
- Author biographies: required for the final version (they count towards the page limit).
- Disclosure: A. Chehri is a co-author of Sentinel; repeat in the cover letter.
- TNSM does not consider a resubmission of a paper it has rejected: the first submission counts.
