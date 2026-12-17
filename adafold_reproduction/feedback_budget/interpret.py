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
    assert (a,b) == (0,1)  # The recorded movement described below.
    scores=[]
    for material in r["materials"]:
        e,k=material["cloth"]
        outcome=json.loads((dest/"reference"/f"e{e}_b{k}-{a}-{b}.json").read_text())
        scores.append(outcome["iou"])
    planner=[row["paper"] for row in r["materials"]]
    mixture=mean(max(x,y) for x,y in zip(planner,scores))
    count=sum(x>y for x,y in zip(planner,scores))
    numbers=[("Repeat the original path chosen in the earlier pilot",r["means"]["replayed_shared"]),
             ("Use one of nine paths, chosen using only training folds",mean(scores)),
             ("Use AdaFold to look again and choose each next movement",mean(planner)),
             ("Choose the full motion once using the lift video and starting observation",r["means"]["scorer"]),
             ("Use past training folds to learn an initial choice and a second choice during folding",r["means"]["q"]),
             ("Use a model that practiced 128 new folds during training",r["means"]["actor"]),
             ("Try all nine on each test cloth and report the best measured overlap",r["means"]["oracle"])]
    table=["# Would one path fold as well as a controller that watches and adjusts?","","We repeated the half-fold on ten previously examined simulated materials. After release we measured the area where the two halves overlapped divided by the area covered by either half. Higher is better. AdaFold made 20 attempts per cloth using different random choices during planning. The two models fitted to recorded folds were each trained three times. The model learning through fresh practice folds was trained once.","",
           "| How the arm movement was chosen | Mean overlap after release |","|---|---:|"]
    table.extend(f"| {label} | {val:.4f} |" for label,val in numbers)
    table+=["",f"We chose the new single path using 144 training folds. It lifted the gripper 4 cm above the table and 6 cm to one side of the midpoint between the grasp and the goal. On the way down it curved back in the opposite direction by up to 3 cm relative to a straight descent. If we first look at how both methods performed on each test cloth, taking the better result gives {mixture:.4f} with AdaFold on {count} of ten cloths. This uses the known average performance on each benchmark cloth. A robot facing a new cloth would have to make this choice before seeing either result.",
            "",f"All {r['matched_initials']} starting-state hashes matched. Repeating the original single path changed overlap by {r['mean_abs_shared_replay_difference']:.4f} on average in absolute value and at most {r['max_abs_shared_replay_difference']:.4f}. The original shared motion averaged {r['means']['historical_shared']:.4f}. Hardware, feedback and motion families differ between systems. The experiment has not established head-to-head equivalence.",
            "","Two of the three models trained to choose a path from the video chose the same path on every test cloth. The model that practiced new folds also chose the same two movements for every cloth. A high average overlap can therefore come from learning one useful movement."]
    (dest/"BENCHMARK.md").write_text("\n".join(table)+"\n")

if __name__=='__main__':
    main()
