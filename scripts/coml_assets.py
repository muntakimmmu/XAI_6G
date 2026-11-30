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
LAB = {"mild": "Mild", "strong": "Strong", "chaos": "Chaos/flash", "icmp": "ICMP$^\\dagger$",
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


def table_main():
    """Protocol B, every metric separately, Sentinel against IMBANG, Holm-marked."""
    B = load("B")
    marks = {}
    for col, _, hi in MET:
        ps, better = [], []
        for sc in ATT:
            a, b = seedvals(B, "span", [sc], col), seedvals(B, "Sentinel", [sc], col)
            r = paired(a.values, b.loc[a.index].values)
            ps.append(r["t_p"])
            better.append((r["diff"] > 0) == hi)
        for sc, p, bt in zip(ATT, holm(ps), better):
            marks[(sc, col)] = mark(p, bt)
    rows = []
    for sc in ATT:
        cells = []
        for col, dd, hi in MET:
            s, i = seedvals(B, "Sentinel", [sc], col).mean(), seedvals(B, "span", [sc], col).mean()
            cells += [f"{s:.{dd}f}", f"{i:.{dd}f}{marks[(sc, col)]}"]
        rows.append(f"{LAB[sc]} & " + " & ".join(cells) + " \\\\")
    means, cis = [], []
    for col, dd, hi in MET:
        for d in ("Sentinel", "span"):
            m, h = ci95(seedvals(B, d, ATT, col))
            means.append(f"{m:.{dd}f}")
            cis.append(f"$\\pm${h:.{dd}f}")
    rows += ["\\midrule", "Mean & " + " & ".join(means) + " \\\\",
             "95\\% CI & " + " & ".join(cis) + " \\\\"]
    tex = r"""\begin{table}[t]
\centering
\caption{Protocol B over Ten Seeds: Each Metric Separately (Sentinel / IMBANG)}
\label{tab:main}
\setlength{\tabcolsep}{2pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & \multicolumn{2}{c}{Composite $\uparrow$} & \multicolumn{2}{c}{Severe / 500 $\downarrow$} & \multicolumn{2}{c}{Leakage $\downarrow$} & \multicolumn{2}{c}{Quality $\uparrow$} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}
Scenario & Sent. & IMB. & Sent. & IMB. & Sent. & IMB. & Sent. & IMB. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}

\vspace{2pt}
\parbox{\columnwidth}{\scriptsize $^\dagger$Family never seen in training. $^\ast$Held-out stress test. $^\star$IMBANG better, $^\circ$IMBANG worse than Sentinel (paired $t$-test over seeds, Holm-corrected over the eight scenarios, $p<0.05$). Leakage $=1-$ share of attack traffic removed.}
\end{table}
"""
    open(os.path.join(OUT, "tab_main.tex"), "w").write(tex)


def table_transfer():
    """Generalisation ladder beyond the training conditions."""
    A, B, C = load("A"), load("B"), load("C")
    L = pd.read_csv("results/adaptive_attacker_by_seed.csv")
    Aa = A[A.scenario != "benign"]
    defs = ["Sentinel", "span_cgrpo", "span"]

    def cell(get, d, dd=3):
        return get(d).mean()

    tests = [
        ("Held-out stress tests (4)", lambda d: seedvals(B, d, STRESS), lambda d: seedvals(B, d, STRESS, "severe")),
        ("Zero-shot ICMP floods", lambda d: seedvals(B, d, ["icmp"]), lambda d: seedvals(B, d, ["icmp"], "severe")),
        ("Sentinel's trained attackers", lambda d: seedvals(Aa, d), lambda d: seedvals(Aa, d, None, "severe")),
        ("Red team (worst scenario)", lambda d: C[C.defender == d].set_index("seed").worst_benchmark.sort_index(),
         lambda d: C[C.defender == d].set_index("seed").worst_severe.sort_index()),
        ("Learned best-response attacker", lambda d: L[L.defender == d].set_index("seed").benchmark.sort_index(),
         lambda d: L[L.defender == d].set_index("seed").severe.sort_index()),
    ]
    rows = []
    for name, comp, sev in tests:
        p = paired(comp("span").values, comp("Sentinel").loc[comp("span").index].values)
        cells = []
        for d in defs:
            c, s = comp(d).mean(), sev(d).mean()
            m = ""
            if d == "span" and p["t_p"] < 0.05:
                m = "\\textsuperscript{$\\star$}" if p["diff"] > 0 else "\\textsuperscript{$\\circ$}"
            cells.append(f"{c:.3f}{m} ({s:.0f})")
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
\parbox{\columnwidth}{\scriptsize $^\star$IMBANG better, $^\circ$worse than Sentinel (paired $t$-test over ten seeds, $p<0.05$).}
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
    """Reference-member ablation plus baselines."""
    B, C = load("B"), load("C")
    rows_def = [("Sentinel", "Sentinel~\\cite{alfatemi2026sentinel}", False),
                ("ppo", "PPO + shield (equal windows)", False),
                ("span_cgrpo", "C-GRPO~\\cite{girgis2026cgrpo}", False),
                ("span_nosafe", "GRPO + budget, no reference", True),
                ("ref_teacher", "\\;\\;+ expert teacher (Sentinel)", True),
                ("ref_fixed", "\\;\\;+ fixed conservative action", True),
                ("ref_random", "\\;\\;+ random action", True),
                ("ref_safe_random", "\\;\\;+ safe-side and random", True),
                ("span", "\\;\\;+ safe-side member (\\textbf{IMBANG})", True)]
    I = {c: seedvals(B, "span", ATT, c) for c, _, _ in MET}
    rows = []
    for d, lab, show_b in rows_def:
        g = {c: seedvals(B, d, ATT, c) for c, _, _ in MET}
        cells = []
        for col, dd, hi in (("benchmark", 3, True), ("severe", 1, False), ("quality", 3, True)):
            m = ""
            if d != "span":
                r = paired(I[col].values, g[col].loc[I[col].index].values)
                if r["t_p"] < 0.05:
                    m = "\\textsuperscript{$\\circ$}" if (r["diff"] > 0) == hi else "\\textsuperscript{$\\star$}"
            v = f"{g[col].mean():.{dd}f}{m}"
            cells.append(f"\\textbf{{{v}}}" if d == "span" else v)
        w = C[C.defender == d].worst_benchmark.mean()
        cells.append(f"{w:.2f}")
        cells.append(budget(d) if show_b else "--")
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        if d == "span_cgrpo":
            rows.append("\\midrule")
    tex = r"""\begin{table}[t]
\centering
\caption{What Fills the Reference Slot? (Ten Seeds, Protocol B)}
\label{tab:ablation}
\setlength{\tabcolsep}{2.5pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{@{}lccccc@{}}
\toprule
Method & Composite $\uparrow$ & Severe $\downarrow$ & Quality $\uparrow$ & Worst $\uparrow$ & Budget \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}

\vspace{2pt}
\parbox{\columnwidth}{\scriptsize Rows below the line share the outage budget and MaxMC curriculum. Worst: red-team worst case. Budget: seeds with $\sigma\le\kappa$. $^\star$Better, $^\circ$worse than IMBANG (paired $t$-test, $p<0.05$).}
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
