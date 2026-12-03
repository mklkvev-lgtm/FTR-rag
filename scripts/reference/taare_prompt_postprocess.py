"""Post-process the TA-ARE prompt-variant runs: Holm-adjust per variant,
tabulate, and emit a LaTeX table for the manuscript appendix."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "taare_prompt_variants.json"
OUT = Path(r"D:/python_project/python/vanilla_rag/vailna-rag/artification/paper-qwen/aligned-qwen")

ORDER = ["retrievalqa", "nq", "squad", "hotpot", "triviaqa"]
LABEL = {"retrievalqa": "RetrievalQA", "nq": "NQ", "squad": "SQuAD v2",
         "hotpot": "HotpotQA", "triviaqa": "TriviaQA"}
VARIANTS = ["official", "official_chat", "zero", "few2", "reason"]


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adjusted[idx] = running
    return adjusted


def main() -> None:
    data = json.loads(SRC.read_text(encoding="utf8"))
    lines = []
    latex_rows = []
    for variant in VARIANTS:
        if variant not in data:
            continue
        rows = data[variant]
        pvals = [rows[d]["fixed_g2_mcnemar_p"] for d in ORDER if d in rows]
        adj = holm(pvals)
        print(f"\n[{variant}]")
        for d, p in zip([d for d in ORDER if d in rows], adj):
            e = rows[d]
            flag = "*" if p < 0.05 else ""
            print(f"  {LABEL[d]:12s} n={e['n']:5d} retr={e['rate']*100:5.2f}% "
                  f"taare={e['taare']*100:5.2f} g2={e['fixed_g2']*100:5.2f} "
                  f"delta={e['fixed_g2_delta_pp']:+5.2f}pp  p_holm={p:.3g}{flag}")
            latex_rows.append((variant, LABEL[d], e, p))

    best = {}
    for d in ORDER:
        cands = [(data[v][d]["taare"], v) for v in VARIANTS if v in data and d in data[v]]
        if cands:
            best[d] = max(cands)
    print("\nbest variant per domain (by TA-ARE accuracy):")
    for d, (acc, v) in best.items():
        print(f"  {LABEL[d]:12s} {v:9s} {acc*100:.2f}")

    table = ["\\begin{table}[htbp]", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
             "\\tbl{TA-ARE prompt robustness at a matched retrieval budget. Each row is one prompt variant; "
             "$\\Delta$ is the FTR-G2 minus TA-ARE accuracy difference in percentage points and $p$ is the "
             "Holm-adjusted exact McNemar value across domains.}{%",
             "\\begin{tabular}{@{}p{0.13\\textwidth}p{0.16\\textwidth}p{0.10\\textwidth}p{0.10\\textwidth}"
             "p{0.10\\textwidth}p{0.10\\textwidth}p{0.13\\textwidth}@{}}",
             "\\toprule",
             "\\textbf{Variant} & \\textbf{Dataset} & \\textbf{Retr.} & \\textbf{TA-ARE} & \\textbf{FTR-G2} & "
             "$\\boldsymbol{\\Delta}$ & \\textbf{$p_{\\mathrm{Holm}}$}\\\\", "\\colrule"]
    for variant, label, e, p in latex_rows:
        table.append(f"{variant} & {label} & {e['rate']*100:.1f}\\% & {e['taare']*100:.2f} & "
                     f"{e['fixed_g2']*100:.2f} & {e['fixed_g2_delta_pp']:+.2f} & {p:.2g}\\\\")
    table += ["\\botrule", "\\end{tabular}}", "\\end{table}"]
    out_tex = HERE / "taare_prompt_variants_table.tex"
    out_tex.write_text("\n".join(table), encoding="utf8")
    print("\nwritten", out_tex)


if __name__ == "__main__":
    main()
