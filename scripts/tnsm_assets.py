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


def tables_supplement():
    """Supplementary tables for the revision analyses: decomposition, load sensitivity, window accounting."""
    import json
    lab = {"Sentinel": "Sentinel", "ppo": "PPO", "span_cgrpo": "C-GRPO", "span": "IMBANG"}
    scl = {"mild": "Mild", "strong": "Strong", "chaos": "Chaos/flash", "icmp": "ICMP", "pulse": "Pulsing",
           "polymorph": "Polymorphic", "boundary": "Boundary", "icmp_chaos": "ICMP-chaos"}
    D = pd.read_csv("results/revision/outage_decomposition_by_seed.csv")
    D = D[D.scenario != "benign"]
    t = D.groupby(["scenario", "defender"])[["severe", "unavoidable", "mitigation"]].mean()
    rows = []
    for sc in scl:
        cells = [f"{t.loc[(sc, d), 'unavoidable']:.1f}" if d == "Sentinel" else None for d in lab]
        mit = " & ".join(f"{t.loc[(sc, d), 'mitigation']:.1f}" for d in lab)
        rows.append(f"{scl[sc]} & {t.loc[(sc, 'Sentinel'), 'unavoidable']:.1f} & {mit} \\\\")
    m = D.groupby(["defender", "seed"])[["unavoidable", "mitigation"]].mean().groupby("defender").mean()
    rows.append("\\midrule")
    rows.append(f"Mean & {m.loc['Sentinel', 'unavoidable']:.1f} & " + " & ".join(f"{m.loc[d, 'mitigation']:.1f}" for d in lab) + " \\\\")
    open(os.path.join(OUT, "tab_decomp.tex"), "w").write(r"""\begin{table}[!htbp]
\centering
\caption{Severe Outages per 500 Windows Split into Unavoidable (Offered Load $>2C$) and Mitigation-Induced}
\label{tab:s-decomp}
\small
\begin{tabular}{@{}lccccc@{}}
\toprule
 & Unavoidable & \multicolumn{4}{c}{Mitigation-induced} \\
\cmidrule(l){3-6}
Scenario & (all defenders) & Sentinel & PPO & C-GRPO & IMBANG \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    L = pd.read_csv("results/revision/load_sensitivity_by_seed.csv")
    L = L[L.scenario != "benign"]
    g = L.groupby(["load_factor", "defender", "seed"])[["benchmark", "severe"]].mean()
    rows = []
    for fct in sorted(L.load_factor.unique()):
        cells = []
        for d in ("Sentinel", "ppo", "span"):
            x = g.loc[(fct, d)]
            cells.append(f"{x.benchmark.mean():.3f} & {x.severe.mean():.1f} & {int((x.severe / 500 <= 0.05).sum())}/10")
        rows.append(f"$\\times{fct:g}$ & " + " & ".join(cells) + " \\\\")
    open(os.path.join(OUT, "tab_load.tex"), "w").write(r"""\begin{table}[!htbp]
\centering
\caption{Sensitivity to Benign Load (Mean Benign Load Scaled; Policies Trained at the Nominal Load)}
\label{tab:s-load}
\small
\begin{tabular}{@{}lccccccccc@{}}
\toprule
 & \multicolumn{3}{c}{Sentinel} & \multicolumn{3}{c}{PPO + shield} & \multicolumn{3}{c}{IMBANG} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}
Load & Comp. & Severe & Budget & Comp. & Severe & Budget & Comp. & Severe & Budget \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    rows = []
    for it, name in ((500, "Full run (500 iterations)"), (74, "Equal learning budget (74 iterations)")):
        w = json.load(open(f"results/revision/window_count_span_{it}.json"))["windows"]
        tot = sum(w.values())
        rows.append(f"{name} & " + " & ".join(f"{w.get(k, 0) / 1e6:.2f}" for k in
                    ("learning", "curriculum", "shield tuning", "validation", "rule distillation")) + f" & {tot / 1e6:.2f} \\\\")
    open(os.path.join(OUT, "tab_windows.tex"), "w").write(r"""\begin{table}[!htbp]
\centering
\caption{Simulator Windows (Millions) Used by One IMBANG Training Run, by Purpose (Seed 42, Instrumented)}
\label{tab:s-windows}
\small
\begin{tabular}{@{}lcccccc@{}}
\toprule
Run & Learning & Curriculum & Shield tuning & Validation & Distillation & Total \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}

\vspace{2pt}
\parbox{\textwidth}{\footnotesize Only learning windows enter a gradient. For comparison, Sentinel uses 0.2M learning windows, shared by defender and attacker, and about 0.16M validation windows.}
\end{table}
""")


def main():
    os.makedirs(FIG, exist_ok=True)
    SA.OUT, SA.FIG, SA.table = OUT, FIG, table
    CA.OUT = OUT
    CA.table_main()
    CA.table_transfer()
    CA.table_ablation()
    table_controls()
    tables_supplement()
    for fn in (SA.tab_scenarios, SA.tab_hyper, SA.tab_safecheck, SA.tab_restore, SA.tab_upstream,
               SA.tab_attacker, SA.tab_compute, SA.tab_methods, SA.tab_human, SA.figures, SA.numbers):
        fn()
    fix_floats()
    trim_restore()
    # figures produced by other scripts: concept_example.py --plot, nl_assets.py, icc_assets.py
    for src in ("paper/coml/figures/concept.pdf", "paper/nl/figures/dynamics.pdf",
                "paper/nl/figures/intensity.pdf", "paper/icc/figures/mechanism.pdf"):
        shutil.copy(src, os.path.join(FIG, os.path.basename(src)))
    # extended one-column tables of the supplementary material, produced by supp_assets.py
    os.makedirs(os.path.join(OUT, "supp"), exist_ok=True)
    for t in ("repro", "protB1", "protB2", "tests", "protA", "redteam", "intensity", "mechanism", "seeds"):
        tex = open(f"paper/coml/supp/tab_{t}.tex").read().replace("Certified Shield", "Validation-Gated Shield")
        open(os.path.join(OUT, "supp", f"tab_{t}.tex"), "w").write(tex)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
