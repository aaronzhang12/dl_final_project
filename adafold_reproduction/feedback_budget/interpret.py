"""Summarize the frozen ten-cloth methods and the source-selected fixed competitor."""
import json
from pathlib import Path
from statistics import mean

def main():
    dest=Path(__file__).resolve().parent/"results"
    p=json.loads((dest/"pilot.json").read_text())
    r=json.loads((dest/"reference.json").read_text())
    choice=p["fixed"]["source_best"][0]
    a,b=choice["first"],choice["last"]
    scores=[]
    for material in r["materials"]:
        e,k=material["cloth"]
        outcome=json.loads((dest/"reference"/f"e{e}_b{k}-{a}-{b}.json").read_text())
        scores.append(outcome["iou"])
    planner=[row["paper"] for row in r["materials"]]
    mixture=mean(max(x,y) for x,y in zip(planner,scores))
    count=sum(x>y for x,y in zip(planner,scores))
    numbers=[("Original shared path (new execution)",r["means"]["replayed_shared"]),
             ("Best single path selected on source cloths",mean(scores)),
             ("Full AdaFold reproduction",mean(planner)),
             ("One-shot video scorer",r["means"]["scorer"]),
             ("Two-decision offline Q policy",r["means"]["q"]),
             ("Online actor after 128 training folds",r["means"]["actor"]),
             ("Best of nine per cloth in hindsight",r["means"]["oracle"])]
    table=["# Same-cloth comparison","","Exploratory results on ten previously examined materials. Each cheap trajectory was physically executed. AdaFold means use 20 planner seeds per cloth. The scorer and offline Q results average three fitting seeds. The online actor uses one training seed.","",
           "| Controller | Mean settled IoU |","|---|---:|"]
    table.extend(f"| {label} | {val:.4f} |" for label,val in numbers)
    table+=["",f"The new fixed competitor was selected using only the 144 source outcomes. Its apex and descent indices are ({a}, {b}). Retrospectively taking the better of this single motion and AdaFold yields {mixture:.4f} with AdaFold on {count} of ten cloths. This uses the known average performance on each benchmark cloth. It describes potential for selective planning and does not evaluate a deployable selector.",
            "",f"All {r['matched_initials']} starting-state hashes matched. Re-executing the original shared motion changed IoU by {r['mean_abs_shared_replay_difference']:.4f} on average in absolute value and at most {r['max_abs_shared_replay_difference']:.4f}. The original shared motion averaged {r['means']['historical_shared']:.4f}. Hardware, feedback and motion families differ between systems. The experiment has not established head-to-head equivalence.",
            "","The two middle comparisons benchmark inexpensive decision rules, using cached DINOv2 features and the simulator's opening geometry. Two of three scorer seeds selected a single source-best motion for every cloth. The actor selected the same pair for every cloth. The mean alone gives insufficient evidence of learned material adaptation."]
    (dest/"BENCHMARK.md").write_text("\n".join(table)+"\n")

if __name__=='__main__':
    main()
