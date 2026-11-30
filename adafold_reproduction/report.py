"""Validate every paired execution and report uncertainty across material settings."""
import argparse
import json
from pathlib import Path
import numpy as np
from protocol import BASE, TEST, HISTORICAL, atomic_json

def main(folder, out):
    rows = [json.loads(p.read_text()) for phase in ("eval-paper","eval-probe")
            for p in (folder/phase).glob("*.json")]
    indexed = {(r["cohort"], tuple(r["cloth"]), r["rep"], r["arm"]):r for r in rows}
    assert len(rows)==len(indexed)
    arms = ("triangle","shared","paper","matched","correct","swapped")
    summary = {}
    table = ["| Cohort | Motion selection | Mean final IoU |","|---|---|---:|"]
    for cohort, cloths, reps in (("fresh",TEST,20),("historical",HISTORICAL,3)):
        material_means = []
        for cloth in cloths:
            measured = []
            for rep in range(reps):
                paired = [indexed[cohort,cloth,0 if arm in arms[:2] else rep,arm] for arm in arms]
                assert len({r["initial_sha256"] for r in paired})==1
                assert all(r["seed"]==paired[2]["seed"] for r in paired[2:])
                assert tuple(paired[4]["probe_owner"])==cloth
                assert tuple(paired[5]["probe_owner"])!=cloth
                scores = [r["iou"] for r in paired]
                assert all(0<=s<=1 for s in scores)
                measured.append(scores)
            material_means.append(np.mean(measured,axis=0))
        matrix = np.stack(material_means)
        means = dict(zip(arms,matrix.mean(0).tolist()))
        table.extend(f"| {cohort} | {a} | {v:.4f} |" for a,v in means.items())
        comparisons = {}
        for a,b in (("paper","triangle"),("paper","shared"),("correct","matched"),("correct","swapped")):
            d = matrix[:,arms.index(a)]-matrix[:,arms.index(b)]
            draws = np.random.default_rng(2470).choice(d,(20000,len(d))).mean(1)
            comparisons[a+" minus "+b] = dict(mean=float(d.mean()),
                ci95=np.quantile(draws,[.025,.975]).tolist(), per_material=d.tolist())
        summary[cohort] = dict(means=means, comparisons=comparisons,
                               material_order=cloths,material_means=matrix.tolist())
    out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/"comparison.json",summary)
    (out/"TABLE.md").write_text("# Executed half-folds\n\n"+"\n".join(table)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=BASE/"results")
    p.add_argument("--out",type=Path,default=BASE/"results")
    a=p.parse_args()
    main(a.folder,a.out)
