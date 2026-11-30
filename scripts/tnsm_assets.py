"""Tables and figures for the IEEE TNSM version (paper/tnsm).

Reuses the generators of the letter (coml_assets.py) and the supplement (supp_assets.py), so every
number stays traceable to the committed result files, and adapts the floats to a two-column page:
narrow tables use the column width, wide ones span both columns.
    python scripts/tnsm_assets.py
"""
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coml_assets as CA  # noqa: E402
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


def main():
    os.makedirs(FIG, exist_ok=True)
    SA.OUT, SA.FIG, SA.table = OUT, FIG, table
    CA.OUT = OUT
    CA.table_main()
    CA.table_transfer()
    CA.table_ablation()
    for fn in (SA.tab_scenarios, SA.tab_hyper, SA.tab_safecheck, SA.tab_restore, SA.tab_upstream,
               SA.tab_attacker, SA.tab_compute, SA.tab_methods, SA.tab_human, SA.figures, SA.numbers):
        fn()
    fix_floats()
    for f in ("concept", "dynamics", "intensity", "mechanism"):
        shutil.copy(f"paper/coml/figures/{f}.pdf", os.path.join(FIG, f"{f}.pdf"))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
