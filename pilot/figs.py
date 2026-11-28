import csv, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# Fig 5.1: mean normalised edit distance vs requested severity
s = list(csv.DictReader(open("summary.csv", encoding="utf-8")))
names = {"en":"English","hi":"Hindi","te":"Telugu","ta":"Tamil"}
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for ax, typ, title in [(axes[0],"orthographic","Orthographic errors"),(axes[1],"word_order","Word-order swaps")]:
    for lang, m in zip(["en","hi","te","ta"], ["o","s","^","D"]):
        rows = [r for r in s if r["lang"]==lang and r["type"]==typ]
        ax.plot([int(r["severity"]) for r in rows], [float(r["mean_applied"]) for r in rows], marker=m, label=names[lang])
    ax.plot([1,5],[1,5],"k--",lw=0.8,label="Target")
    ax.set_title(title); ax.set_xlabel("Requested severity (errors per answer)"); ax.set_xticks([1,3,5]); ax.grid(alpha=.3)
axes[0].set_ylabel("Mean errors actually applied")
axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig("fig_severity.png", dpi=200)

# Fig 4.1: pipeline
fig, ax = plt.subplots(figsize=(11, 3.8)); ax.axis("off"); ax.set_xlim(0,12.4); ax.set_ylim(0,4)
def box(x,y,w,h,t,c):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.06",fc=c,ec="black",lw=1))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=8)
def arr(x1,y1,x2,y2): ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="->",lw=1.1))
W,H=2.0,1.0
box(0.1,1.5,W,H,"Seed QA items\n(reference answers)\nEn / Hi / Te / Ta","#dbe8f5")
box(2.7,2.7,W+0.2,H,"Language perturbations\n(orthography, word order)\nseverity 1 / 3 / 5","#fde9cf")
box(2.7,0.3,W+0.2,H,"Content perturbations\n(factual substitution,\nomission)","#fde9cf")
box(5.5,1.5,W,H,"Validation\n(automatic checks +\nnative speakers)","#e3f1dd")
box(8.0,1.5,W-0.2,H,"LLM judges\n× 5 evaluation\nconditions","#ead9f2")
box(10.3,1.5,W,H,"Metrics\n(leakage, sensitivity,\nselectivity)","#f6d6d6")
arr(2.15,2.0,2.65,3.2); arr(2.15,2.0,2.65,0.8); arr(4.95,3.2,5.45,2.0); arr(4.95,0.8,5.45,2.0)
arr(7.55,2.0,7.95,2.0); arr(9.85,2.0,10.25,2.0)
plt.savefig("fig_pipeline.png", dpi=200, bbox_inches="tight")
print("done")
