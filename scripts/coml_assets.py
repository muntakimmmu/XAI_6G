"""Tables for the IEEE Communications Letters revision (paper/coml).

Reads only committed result files, so every number in the letter is traceable.
    python scripts/coml_assets.py
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nscsd.stats import ci95, holm, paired  # noqa: E402

OUT = "paper/coml"
ATT = ["mild", "strong", "chaos", "icmp", "pulse", "polymorph", "boundary", "icmp_chaos"]
STRESS = ["pulse", "polymorph", "boundary", "icmp_chaos"]
LAB = {"mild": "Mild", "strong": "Strong", "chaos": "Chaos/flash", "icmp": "ICMP$^\\ddagger$",
       "pulse": "Pulsing$^\\ast$", "polymorph": "Polymorphic$^\\ast$", "boundary": "Boundary$^\\ast$",
       "icmp_chaos": "ICMP-chaos$^\\ast$"}
# metric, decimals, True if higher is better
MET = [("benchmark", 3, True), ("severe", 1, False), ("leakage", 3, False), ("quality", 3, True)]


def load(P):
    full = pd.read_csv(f"results/full/protocol{P}_by_seed.csv")
    abl = pd.read_csv(f"results/ablation_ref/protocol{P}_by_seed.csv")
    return pd.concat([full, abl[~abl.defender.isin(full.defender.unique())]])


def seedvals(df, d, scen=None, col="benchmark"):
    x = df[df.defender == d]
    if scen is not None:
        x = x[x.scenario.isin(scen)]
    return x.groupby("seed")[col].mean().sort_index()


def mark(p, better):
    return "\\textsuperscript{$\\star$}" if p < 0.05 and better else ("\\textsuperscript{$\\circ$}" if p < 0.05 else "")


def _holm_marks(B, a_def, b_def, scen, col, hi):
    ps, dirs = [], []
    for sc in scen:
        a, b = seedvals(B, a_def, [sc], col), seedvals(B, b_def, [sc], col)
        r = paired(a.values, b.loc[a.index].values)
        ps.append(r["t_p"])
        dirs.append((r["diff"] > 0) == hi)
    return {sc: (p < 0.05, bt) for sc, p, bt in zip(scen, holm(ps), dirs)}


def table_main():
    """Protocol B, every metric separately: Sentinel, budget-matched PPO and IMBANG (Holm-marked)."""
    B = load("B")
    defs = ("Sentinel", "ppo", "span")
    vsP = {col: _holm_marks(B, "span", "ppo", ATT, col, hi) for col, _, hi in MET}
    vsS = {col: _holm_marks(B, "span", "Sentinel", ATT, col, hi) for col, _, hi in MET}
    rows = []
    for sc in ATT:
        cells = []
        for col, dd, hi in MET:
            for d in defs:
                v = f"{seedvals(B, d, [sc], col).mean():.{dd}f}"
                if d == "span":
                    sigP, betP = vsP[col][sc]
                    sigS, betS = vsS[col][sc]
                    m = ("$^\\star$" if betP else "$^\\circ$") if sigP else ""
                    m += "$^\\dagger$" if (sigS and betS) else ""
                    v += m
                cells.append(v)
        rows.append(f"{LAB[sc]} & " + " & ".join(cells) + " \\\\")
    means, cis = [], []
    for col, dd, hi in MET:
        for d in defs:
            m, h = ci95(seedvals(B, d, ATT, col))
            means.append(f"{m:.{dd}f}")
            cis.append(f"$\\pm${h:.{dd}f}")
    rows += ["\\midrule", "Mean & " + " & ".join(means) + " \\\\", "95\\% CI & " + " & ".join(cis) + " \\\\"]
    hdr = " & ".join(["Sent.", "PPO", "IMB."] * 4)
    tex = r"""\begin{table*}[t]
\centering
\caption{Eight Test Scenarios over Ten Seeds: Each Metric for Sentinel, PPO with IMBANG's Training Budget, and IMBANG}
\label{tab:main}
\setlength{\tabcolsep}{4.2pt}
{%
\begin{tabular}{@{}lcccccccccccc@{}}
\toprule
 & \multicolumn{3}{c}{Composite score $\uparrow$} & \multicolumn{3}{c}{Severe outages / 500 $\downarrow$} & \multicolumn{3}{c}{Leakage $\downarrow$} & \multicolumn{3}{c}{Service quality $\uparrow$} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(l){11-13}
Scenario & """ + hdr + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}

\vspace{2pt}
\parbox{\textwidth}{\scriptsize $^\ddagger$Attack family never seen in training. $^\ast$Held-out stress test. IMBANG against PPO: $^\star$better, $^\circ$worse; IMBANG against Sentinel: $^\dagger$better (paired $t$-tests over ten seeds, Holm-corrected over the eight scenarios, $p<0.05$). Leakage $=1-$ share of attack traffic removed.}
\end{table*}
"""
    open(os.path.join(OUT, "tab_main.tex"), "w").write(tex)


def table_transfer():
    """Generalisation beyond the training conditions (Holm over the five tests)."""
    A, B, C = load("A"), load("B"), load("C")
    L = pd.read_csv("results/adaptive_attacker_by_seed.csv")
    Aa = A[A.scenario != "benign"]
    defs = ["Sentinel", "span_cgrpo", "span"]
    tests = [
        ("Held-out stress tests (4)", lambda d: seedvals(B, d, STRESS), lambda d: seedvals(B, d, STRESS, "severe")),
        ("Unseen ICMP floods", lambda d: seedvals(B, d, ["icmp"]), lambda d: seedvals(B, d, ["icmp"], "severe")),
        ("Sentinel's trained attackers", lambda d: seedvals(Aa, d), lambda d: seedvals(Aa, d, None, "severe")),
        ("Red team (worst scenario)", lambda d: C[C.defender == d].set_index("seed").worst_benchmark.sort_index(),
         lambda d: C[C.defender == d].set_index("seed").worst_severe.sort_index()),
        ("Learned attacker (best response)", lambda d: L[L.defender == d].set_index("seed").benchmark.sort_index(),
         lambda d: L[L.defender == d].set_index("seed").severe.sort_index()),
    ]
    res = [paired(comp("span").values, comp("Sentinel").loc[comp("span").index].values) for _, comp, _ in tests]
    adj = holm([r["t_p"] for r in res])
    rows = []
    for (name, comp, sev), r, p in zip(tests, res, adj):
        cells = []
        for d in defs:
            m = ""
            if d == "span" and p < 0.05:
                m = "$^\\star$" if r["diff"] > 0 else "$^\\circ$"
            cells.append(f"{comp(d).mean():.3f}{m} ({sev(d).mean():.0f})")
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    tex = r"""\begin{table}[t]
\centering
\caption{Generalisation: Composite Score (Severe Outages / 500)}
\label{tab:transfer}
\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{@{}lccc@{}}
\toprule
Test condition & Sentinel & C-GRPO & IMBANG \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}

\vspace{2pt}
\parbox{\columnwidth}{\scriptsize $^\star$IMBANG better, $^\circ$worse than Sentinel (paired $t$-test over ten seeds, Holm-corrected over the five tests, $p<0.05$).}
\end{table}
"""
    open(os.path.join(OUT, "tab_transfer.tex"), "w").write(tex)


def budget(m):
    hs = sorted(glob.glob(f"runs/inline/{m}/seed*/history.csv"))
    if not hs:
        return "--"
    v = [pd.read_csv(h).val_sev_mean.iloc[-1] for h in hs]
    return f"{sum(x <= 0.05 for x in v)}/{len(v)}"


def table_ablation():
    """Reference-member ablation plus baselines; Holm over the compared rows per metric."""
    B, C = load("B"), load("C")
    rows_def = [("Adaptive", "Adaptive heuristic~\\cite{alfatemi2026sentinel}", False),
                ("Sentinel", "Sentinel~\\cite{alfatemi2026sentinel}", False),
                ("ppo", "PPO + shield (same budget)", False),
                ("span_cgrpo", "C-GRPO~\\cite{girgis2026cgrpo}", True),
                ("span_nosafe", "GRPO + budget, no reference", True),
                ("ref_teacher", "\;\;+ expert teacher (Sentinel)", True),
                ("ref_fixed", "\;\;+ fixed conservative action", True),
                ("ref_random", "\;\;+ random action", True),
                ("ref_safe_random", "\;\;+ safe-side and random", True),
                ("span", "\;\;+ safe-side member (\\textbf{IMBANG})", True)]
    cols = (("benchmark", 3, True), ("severe", 1, False), ("leakage", 3, False), ("quality", 3, True))
    I = {c: seedvals(B, "span", ATT, c) for c, _, _ in cols}
    others = [d for d, _, _ in rows_def if d != "span"]
    marks = {}
    for col, _, hi in cols:
        res = [paired(I[col].values, seedvals(B, d, ATT, col).loc[I[col].index].values) for d in others]
        for d, r, p in zip(others, res, holm([r["t_p"] for r in res])):
            marks[(d, col)] = ("$^\\circ$" if (r["diff"] > 0) == hi else "$^\\star$") if p < 0.05 else ""
    rows = []
    for d, lab, show_b in rows_def:
        cells = []
        for col, dd, hi in cols:
            v = f"{seedvals(B, d, ATT, col).mean():.{dd}f}" + ("" if d == "span" else marks[(d, col)])
            cells.append(f"\\textbf{{{v}}}" if d == "span" else v)
        cells.append(f"{C[C.defender == d].worst_benchmark.mean():.2f}")
        test_ok = int((seedvals(B, d, ATT, "severe") / 500 <= 0.05).sum())
        cells.append(budget(d) if show_b else "--")
        cells.append(f"{test_ok}/10")
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        if d == "span_cgrpo":
            rows.append("\\midrule")
    tex = r"""\begin{table}[t]
\centering
\caption{What Fills the Reference Slot? (Ten Seeds, Eight Test Scenarios)}
\label{tab:ablation}
\setlength{\tabcolsep}{2pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{@{}lccccccc@{}}
\toprule
 & & & & & & \multicolumn{2}{c}{Budget met} \\
\cmidrule(l){7-8}
Method & Comp. $\uparrow$ & Severe $\downarrow$ & Leak. $\downarrow$ & Quality $\uparrow$ & Worst $\uparrow$ & Val. & Test \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}

\vspace{2pt}
\parbox{\columnwidth}{\scriptsize C-GRPO and the rows below the line share the outage budget, curriculum and shield tuning. Worst: red-team worst case. Budget met: seeds whose outage rate is at most $\kappa$ on the validation battery used in training (Val.) and on the eight test scenarios (Test). $^\star$Better, $^\circ$worse than IMBANG (paired $t$-test, Holm-corrected over the nine comparisons, $p<0.05$).}
\end{table}
"""
    open(os.path.join(OUT, "tab_ablation.tex"), "w").write(tex)


def compute_summary():
    t = pd.read_csv("results/compute_timing_by_seed.csv").groupby("method").mean(numeric_only=True)
    print(t[["wall_minutes", "t_update", "t_rollouts", "t_shield_tuning", "t_curriculum", "t_validation",
             "t_contexts", "t_rule_distillation"]].round(2).to_string())


def main():
    os.makedirs(OUT, exist_ok=True)
    table_main()
    table_transfer()
    table_ablation()
    compute_summary()
    print("wrote", OUT)


if __name__ == "__main__":
    main()
