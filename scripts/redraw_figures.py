"""Redraw manuscript figures from saved five-fold results; no new experiments."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path(__file__).resolve().parents[1] / "figures"
SOURCE = Path(__file__).resolve().parents[1] / "results/reference/new_experiment_summary.json"
METHODS = {
 "first_token_margin": ("Margin-RIND", "#9c755f"),
 "first_token_entropy": ("DRAGIN-RIND-style entropy", "#e15759"),
 "tfidf_question_proxy": ("Adaptive-RAG-style TF-IDF", "#59a14f"),
 "ungated": ("FTR-U", "#4e79a7"),
 "fixed_g2": ("FTR-G2", "#663f8f"),
}
LABELS = dict(retrievalqa="RetrievalQA", nq="NQ", squad="SQuAD v2", hotpot="HotpotQA", triviaqa="TriviaQA Clean")
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "pdf.fonttype":42, "axes.spines.top":False, "axes.spines.right":False})
data=json.loads(SOURCE.read_bytes())["domains"]
fig,ax=plt.subplots(figsize=(9,4.5))
fig.subplots_adjust(top=.76,bottom=.15,left=.09,right=.99)
x=np.arange(len(data)); width=.15
for offset,(method,(label,color)) in enumerate(METHODS.items(),-2):
 y=[100*d["methods"][method]["max_saving_at_1pp"] for d in data.values()]
 err=[100*np.std(d["budget_curves"][method]["folds_max_saving"],ddof=1) for d in data.values()]
 ax.bar(x+offset*width,y,width,yerr=err,capsize=2,label=label,color=color,error_kw={"elinewidth":1})
ax.set_xticks(x,[LABELS[d] for d in data]); ax.set_ylabel("Retrospective retrieval savings (%)")
ax.set_ylim(bottom=0); ax.grid(axis="y",alpha=.2); ax.set_axisbelow(True)
# Figure-level legend occupies a reserved band above the axes, never the bars.
fig.legend(*ax.get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.53,.99),ncol=3,frameon=False,fontsize=10)
for ext in ("png","pdf"): fig.savefig(ROOT/f"retrieval-savings.{ext}",dpi=400)
plt.close(fig)
fig,panels=plt.subplots(2,3,figsize=(10,6),sharex=True,layout="constrained")
for ax,(domain,result) in zip(panels.flat,data.items()):
 for method,(label,color) in METHODS.items():
  c=result["budget_curves"][method]; x=100*np.array(c["retrieval_rates"]); y=np.array(c["mean_delta_pp"]); sd=np.array(c["sd_delta_pp"])
  ax.plot(x,y,color=color,label=label,lw=1.6)
  if method=="fixed_g2": ax.fill_between(x,y-sd,y+sd,color=color,alpha=.14,lw=0)
 ax.axhline(-1,color=".3",ls="--",lw=.9); ax.set_title(LABELS[domain],fontsize=12); ax.set_xlim(0,100); ax.grid(alpha=.2)
panels.flat[-1].set_axis_off(); panels.flat[-1].legend(*panels.flat[0].get_legend_handles_labels(),loc="center",frameon=False,fontsize=10)
fig.supxlabel("Retrieval rate (%)"); fig.supylabel("Accuracy difference from always retrieving (pp)")
for ext in ("png","pdf"): fig.savefig(ROOT/f"budget-curves.{ext}",dpi=400)
plt.close(fig)
print("Saved PNG and vector PDF figures from",SOURCE)
