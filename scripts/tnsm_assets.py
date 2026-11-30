"""Tables and figures for the IEEE TNSM version (paper/tnsm).

Reuses the generators of the letter (coml_assets.py) and the supplement (supp_assets.py), so every
number stays traceable to the committed result files, and adapts the floats to a two-column page:
narrow tables use the column width, wide ones span both columns.
    python scripts/tnsm_assets.py
"""
import os
import re
import shutil

import pandas as pd
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coml_assets as CA  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import supp_assets as SA  # noqa: E402

OUT = "paper/tnsm"
FIG = os.path.join(OUT, "figures")


def ncols(colspec):
    return len(re.findall(r"[lcrp]", re.sub(r"@\{[^}]*\}", "", colspec)))


def table(name, caption, label, colspec, header, rows, note=None, size="\\small"):
    wide = ncols(colspec) > 5
    env, width = ("table*", "\\textwidth") if wide else ("table", "\\columnwidth")
    body = "\n".join(rows)
    foot = f"\n\\vspace{{2pt}}\n\\parbox{{{width}}}{{\\scriptsize {note}}}" if note else ""
    SA.write(name, f"""\\begin{{{env}}}[t]
\\centering
\\caption{{{caption}}}
\\label{{{label}}}
\\footnotesize
\\setlength{{\\tabcolsep}}{{3pt}}
\\resizebox{{\\ifdim\\width>{width}{width}\\else\\width\\fi}}{{!}}{{%
\\begin{{tabular}}{{{colspec}}}
\\toprule
{header}
\\midrule
{body}
\\bottomrule
\\end{{tabular}}}}{foot}
\\end{{{env}}}
""")


def fix_floats():
    """Tables written by supp_assets without the helper: move to [t] and to the right width."""
    for f in os.listdir(OUT):
        if not (f.startswith("tab_") and f.endswith(".tex")):
            continue
        p = os.path.join(OUT, f)
        s = open(p).read()
        s = s.replace("[!htbp]", "[t]")
        if "\\begin{table}" in s:
            s = s.replace("\\parbox{\\textwidth}", "\\parbox{\\columnwidth}")
            s = s.replace("\\ifdim\\width>\\textwidth\\textwidth", "\\ifdim\\width>\\columnwidth\\columnwidth")
        s = s.replace("the letter", "this paper")
        s = s.replace("Tables~\\ref{tab:s-b1}--\\ref{tab:s-b2}", "Table~\\ref{tab:main}").replace("Table~\\ref{tab:s-b1}", "Table~\\ref{tab:main}")
        open(p, "w").write(s)


def trim_restore():
    """Keep the budget-only rows of the restoration probe; IMBANG's own rows show the same ordering."""
    p = os.path.join(OUT, "tab_restore.tex")
    lines = open(p).read().split("\n")
    out, seen_body = [], False
    for ln in lines:
        if ln.startswith("IMBANG &"):
            continue
        out.append(ln)
    s = "\n".join(out)
    i = s.rindex("\\midrule\n\\bottomrule")
    s = s[:i] + "\\bottomrule" + s[i + len("\\midrule\n\\bottomrule"):]
    s = s.replace("The same policy and traffic are used for every reference type.",
                  "The same policy and traffic are used for every reference type. Rows: final GRPO + budget checkpoints; "
                  "IMBANG's own checkpoints show the same ordering (released data).")
    open(p, "w").write(s)


def table_controls():
    """Controls added in revision: training budget, explicit constraint, model selection, stability, sensitivity."""
    from nscsd.stats import holm, paired
    full = pd.read_csv("results/full/protocolB_by_seed.csv")
    rev = pd.read_csv("results/revision/protocolB_by_seed.csv")
    df = pd.concat([full, rev[~rev.defender.isin(full.defender.unique())]])
    df = df[df.scenario != "benign"]
    g = df.groupby(["defender", "seed"])[["benchmark", "severe"]].mean()
    rows = [("Sentinel~\\cite{alfatemi2026sentinel}", "Sentinel", "0.2M", "PPO", "yes", "--"),
            ("\\;\\;lowest-outage checkpoint", "Sentinel-safety", "0.2M", "PPO", "yes", "sel."),
            ("\\;\\;final checkpoint", "Sentinel-final", "0.2M", "PPO", "yes", "--"),
            ("PPO + shield", "ppo", "1.35M", "PPO", "no", "--"),
            ("PPO-Lagrangian + shield", "ppo_lag", "1.35M", "PPO", "no", "yes"),
            ("GRPO + budget, no reference", "span_nosafe", "1.35M", "GRPO", "no", "yes"),
            ("IMBANG", "span@200k", "0.2M", "GRPO", "no", "yes"),
            ("IMBANG", "span@600k", "0.6M", "GRPO", "no", "yes"),
            ("\\textbf{IMBANG}", "span", "1.35M", "GRPO", "no", "yes"),
            ("\\;\\;final checkpoint", "span-final", "1.35M", "GRPO", "no", "yes"),
            ("\\;\\;budget $\\kappa=0.02$", "span_k02", "1.35M", "GRPO", "no", "yes"),
            ("\\;\\;budget $\\kappa=0.10$", "span_k10", "1.35M", "GRPO", "no", "yes"),
            ("\\;\\;milder shift $u\\sim\\mathcal{U}(0.5,0.9)$", "span_umild", "1.35M", "GRPO", "no", "yes")]
    I = g.loc["span"]
    others = [r[1] for r in rows if r[1] != "span"]
    marks = {}
    for col, hi in (("benchmark", True), ("severe", False)):
        res = [paired(I[col].values, g.loc[d][col].loc[I.index].values) for d in others]
        for d, r, p in zip(others, res, holm([r["t_p"] for r in res])):
            marks[(d, col)] = ("$^\\circ$" if (r["diff"] > 0) == hi else "$^\\star$") if p < 0.05 else ""
    lines = []
    for lab, d, win, opt, att, bud in rows:
        x = g.loc[d]
        comp = f"{x.benchmark.mean():.3f}" + marks.get((d, "benchmark"), "")
        sev = f"{x.severe.mean():.1f}" + marks.get((d, "severe"), "")
        ok = int((x.severe / 500 <= 0.05).sum())
        if d == "span":
            comp, sev = f"\\textbf{{{comp}}}", f"\\textbf{{{sev}}}"
        lines.append(f"{lab} & {win} & {opt} & {att} & {bud} & {comp} & {sev} & {ok}/10 \\\\")
        if d in ("Sentinel-final", "span_nosafe", "span-final"):
            lines.append("\\midrule")
    tex = r"""\begin{table}[t]
\centering
\caption{Controls for Training Budget, Explicit Constraint, Model Selection and Stability (Ten Seeds, Eight Test Scenarios)}
\label{tab:controls}
\footnotesize
\setlength{\tabcolsep}{2pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{@{}lccccccc@{}}
\toprule
Method & Learn. & Optimiser & Attacker & Budget & Comp. $\uparrow$ & Severe $\downarrow$ & Test \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}

\vspace{2pt}
\parbox{\columnwidth}{\scriptsize Learn.: simulator windows used for learning. Budget: outage budget in training (sel.: Sentinel's own lowest-outage checkpoint selection). Test: seeds with severe-outage rate at most 0.05. $^\star$Better, $^\circ$worse than IMBANG (paired $t$-test, Holm-corrected over the twelve comparisons, $p<0.05$).}
\end{table}
"""
    open(os.path.join(OUT, "tab_controls.tex"), "w").write(tex)


def main():
    os.makedirs(FIG, exist_ok=True)
    SA.OUT, SA.FIG, SA.table = OUT, FIG, table
    CA.OUT = OUT
    CA.table_main()
    CA.table_transfer()
    CA.table_ablation()
    table_controls()
    for fn in (SA.tab_scenarios, SA.tab_hyper, SA.tab_safecheck, SA.tab_restore, SA.tab_upstream,
               SA.tab_attacker, SA.tab_compute, SA.tab_methods, SA.tab_human, SA.figures, SA.numbers):
        fn()
    fix_floats()
    trim_restore()
    # figures produced by other scripts: concept_example.py --plot, nl_assets.py, icc_assets.py
    for src in ("paper/coml/figures/concept.pdf", "paper/nl/figures/dynamics.pdf",
                "paper/nl/figures/intensity.pdf", "paper/icc/figures/mechanism.pdf"):
        shutil.copy(src, os.path.join(FIG, os.path.basename(src)))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
