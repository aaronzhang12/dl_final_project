"""Validate every paired execution and report uncertainty across material settings."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from protocol import BASE, TEST, HISTORICAL, atomic_json

def write_table(summary, path):
    labels = {
        "triangle": "Follow the triangular path with an 8 cm lift",
        "shared": "Use the path chosen in the earlier pilot on every cloth",
        "paper": "Use AdaFold to observe the cloth and plan again during the fold",
        "matched": "Give AdaFold extra training using feedback during the fold",
        "correct": "Use the equally trained model with this cloth’s lift video",
        "swapped": "Give the video model a different cloth’s lift video",
    }
    rows = ["# How closely did the two halves of the square overlap?", "",
            "We folded each simulated square in half and let it settle. The overlap score is the area covered by both halves divided by the area covered by either half, measured from above. A score of 1 means complete overlap.", "",
            "The first group contains ten new fabric settings. The second contains nine settings from the earlier pilot. Each pair of methods below starts from the same cloth state. For controllers that choose moves while folding we average repeat planning runs within each fabric before comparing fabrics.", ""]
    for name, title in (("fresh","Ten new fabric settings"),("historical","Nine previously examined settings")):
        result = summary[name]
        rows += ["## " + title, "", "| What the robot used | Average final overlap |", "| --- | ---: |"]
        for method, label in labels.items():
            rows.append("| {} | {:.4f} |".format(label, result["means"][method]))
        rows += ["", "| Difference in average overlap | Change | 95% interval |", "| --- | ---: | ---: |"]
        differences = [("paper minus triangle", "AdaFold compared with the triangular path"),
                       ("paper minus shared", "AdaFold compared with the single path chosen in the pilot"),
                       ("correct minus matched", "Giving the model the correct video compared with equally trained feedback alone"),
                       ("correct minus swapped", "Giving the video model the correct cloth’s recording compared with another cloth’s recording")]
        for key, label in differences:
            diff = result["comparisons"][key]
            rows.append("| {} | {:+.4f} | [{:+.4f}, {:+.4f}] |".format(label, diff["mean"], *diff["ci95"]))
        rows.append("")
    rows += ["A positive change means the first method listed produced more overlap. Each interval resamples whole fabric settings. For the two prescribed paths, the simulator executed each path once from each saved starting state. The video comparison on new fabrics gave no clear advantage to recording the correct cloth.", ""]
    path.write_text("\n".join(rows))

def main(folder, out):
    rows = [json.loads(p.read_text()) for phase in ("eval-paper","eval-probe")
            for p in (folder/phase).glob("*.json")]
    indexed = {(r["cohort"], tuple(r["cloth"]), r["rep"], r["arm"]):r for r in rows}
    assert len(rows)==len(indexed)
    arms = ("triangle","shared","paper","matched","correct","swapped")
    summary = {}
    for cohort, cloths, reps in (("fresh",TEST,20),("historical",HISTORICAL,3)):
        material_means = []
        for cloth in cloths:
            measured = []
            for rep in range(reps):
                paired = [indexed[cohort,cloth,0 if arm in arms[:2] else rep,arm] for arm in arms]
                assert len({r["initial_sha256"] for r in paired})==1
                assert all(r["seed"]==paired[2]["seed"] for r in paired[2:])
                assert tuple(paired[4]["probe_owner"])==cloth
                donor = cloths[(cloths.index(cloth)+1+rep%(len(cloths)-1))%len(cloths)]
                assert tuple(paired[5]["probe_owner"])==donor and donor!=cloth
                scores = [r["iou"] for r in paired]
                assert all(0<=s<=1 for s in scores)
                measured.append(scores)
            material_means.append(np.mean(measured,axis=0))
        matrix = np.stack(material_means)
        means = dict(zip(arms,matrix.mean(0).tolist()))
        comparisons = {}
        for a,b in (("paper","triangle"),("paper","shared"),("correct","matched"),("correct","swapped")):
            d = matrix[:,arms.index(a)]-matrix[:,arms.index(b)]
            draws = np.random.default_rng(2470).choice(d,(20000,len(d))).mean(1)
            comparisons[a+" minus "+b] = dict(mean=float(d.mean()),
                ci95=np.quantile(draws,[.025,.975]).tolist(), per_material=d.tolist())
        summary[cohort] = dict(means=means, comparisons=comparisons,
                               material_order=cloths,material_means=matrix.tolist())
    out.mkdir(parents=True,exist_ok=True)
    assert len(indexed) == sum(2*len(cloths)+4*len(cloths)*reps
                               for cloths,reps in ((TEST,20),(HISTORICAL,3)))
    atomic_json(out/"comparison.json",summary)
    write_table(summary, out/"TABLE.md")
    checkpoint_dir = folder.parent / "checkpoints"
    if checkpoint_dir.is_dir():
        hashes = {}
        for model in ("paper","matched","probe"):
            with (checkpoint_dir/model/"latest.pt").open("rb") as weights:
                hashes[model] = hashlib.file_digest(weights,"sha256").hexdigest()
        atomic_json(out/"checkpoint-sha256.json",hashes)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=BASE/"results")
    p.add_argument("--out",type=Path,default=BASE/"results")
    a=p.parse_args()
    main(a.folder,a.out)
