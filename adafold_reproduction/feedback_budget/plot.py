"""Regenerate the development learning curves from executed fold choices."""
import json
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def score(rows):
    return mean(row["iou"] for row in rows)

def main():
    folder=Path(__file__).resolve().parent/"results"
    pilot=json.loads((folder/"pilot.json").read_text())
    scorer=json.loads((folder/"matched-scorer.json").read_text())
    actor=pilot["online"]["curve"]
    ns=sorted(int(k) for k in scorer)
    fig,ax=plt.subplots(figsize=(7.2,4.3),layout="constrained")
    for key,label,color in (("source_best","Best fixed path on training cloths","#4e5965"),
                            ("oracle","Best path per validation cloth in hindsight","#848284")):
        ax.axhline(score(pilot["fixed"][key]),ls="--",lw=1.2,color=color,label=label)
    ax.plot([0,*ns],[score(actor[str(k)]) for k in [0,*ns]],"-o",color="#10756c",lw=2,label="Online actor with one correction")
    ax.plot(ns,[score(scorer[str(k)]["rows"]) for k in ns],"-s",color="#b05634",lw=2,label="One-shot scorer on the same folds")
    ax.set_xticks([0,*ns])
    ax.set_xlabel("Executed source folds available to the learner")
    ax.set_ylabel("Mean settled fold IoU")
    ax.set_title("Learning from the same 128 source folds",loc="left",fontweight="bold")
    ax.grid(axis="y",alpha=.18)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(loc="best",frameon=True,fontsize=8)
    fig.savefig(folder/"learning-curves.png",dpi=160)

if __name__=='__main__':
    main()
