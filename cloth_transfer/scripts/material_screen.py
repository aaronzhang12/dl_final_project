"""Bounded probe-only calibration; Python 3.6 compatible, never a training dataset."""

import argparse
import html
import json
import math
import re
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from cloth_transfer.sim.demo_config import validate_config


def screen_configs(plan, base):
    if plan.get("schema_version") != 1 or not 2 <= len(plan["cases"]) <= 8:
        raise ValueError("Screen requires 2..8 cases under schema 1.")
    if plan.get("observation_seconds", 3.22) not in (1.8, 3.22):
        raise ValueError("Unsupported observation window.")
    names = set()
    configs = []
    for case in plan["cases"]:
        name = case["name"]
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in names:
            raise ValueError("Case names must be unique safe directory names.")
        names.add(name)
        if len(case["stiffness"]) != 3:
            raise ValueError("Expected stretch, bend, shear.")
        settings = dict(base)
        settings.update(zip(("stretch_stiffness", "bend_stiffness", "shear_stiffness"), case["stiffness"]))
        configs.append((name, validate_config(settings)))
    return configs


def select_review_frames(frames, end_time, frame_count):
    if not math.isfinite(end_time) or end_time <= 0 or type(frame_count) is not int or frame_count < 2:
        raise ValueError("Require a positive end time and at least two frames.")
    eligible = [frame for frame in frames if 0 <= frame["time"] <= end_time]
    if len(eligible) < frame_count:
        raise ValueError("Not enough recorded frames; never duplicate frames to meet the budget.")
    return [eligible[round(index * (len(eligible) - 1) / (frame_count - 1))]
            for index in range(frame_count)]


def write_gallery(output, rows, end_time=None, frame_count=32):
    output_name = "index.html" if end_time is None else "index-short.html"
    if end_time is not None and ((output / output_name).exists() or (output / "short-selection.json").exists()):
        raise ValueError("Shortened review exists; preserving the previous output.")
    cards = []
    clips = []
    selections = []
    for row in rows:
        title = html.escape("{} / {} — S/B/H {}".format(row["case"], row["probe"], row["stiffness"]))
        if row["valid"]:
            relative = "{}/{}".format(row["case"], row["probe"])
            manifest = json.loads((output / relative / "manifest.json").read_text())
            frames = manifest["diagnostic_frames"]
            if end_time is not None:
                frames = select_review_frames(frames, end_time, frame_count)
            clips.append([dict(frame, path=relative + "/" + frame["path"]) for frame in frames])
            selections.append({"case": row["case"], "probe": row["probe"], "frames": clips[-1]})
            cards.append('<section><h2>{}</h2><img id="clip{}"><p><a href="{}/debug.html">Picker debug</a> · <a href="{}/index.html">32 frames</a></p></section>'.format(title, len(clips)-1, relative, relative))
        else:
            cards.append('<section><h2>{}</h2><p>INVALID: {}</p></section>'.format(title, html.escape(row.get("error", "failed"))))
    page = '''<!doctype html><meta charset="utf-8"><title>Probe material screen</title>
<style>body{background:#17191e;color:#eee;font:16px system-ui;margin:24px}main{display:grid;grid-template-columns:repeat(2,minmax(260px,1fr));gap:16px}img{width:100%;max-width:480px}h2{font-size:16px}a{color:#9dd9ff}header{position:sticky;top:0;background:#17191e;padding:12px}input{width:50%}</style>
<header><h1>Temporary material calibration — RGB only</h1><p>Left: lift. Right: pull. S/B/H = stretch/bend/shear; labels are review-only, never model inputs.</p><button id="play">Play</button><input id="step" type="range" min="0" value="0"><span id="stamp"></span></header><main>CARDS</main>
<script>const clips=DATA,slider=document.getElementById('step'),button=document.getElementById('play');let timer=null;
slider.max=clips.length?clips[0].length-1:0;
function show(){const index=Number(slider.value);clips.forEach((frames,clip)=>document.getElementById('clip'+clip).src=frames[index].path);document.getElementById('stamp').textContent=clips.length?clips[0][index].time.toFixed(2)+' s':'';}
function stop(){clearTimeout(timer);timer=null;button.textContent='Play';}
function advance(){const index=Number(slider.value);if(!clips.length||index>=clips[0].length-1){stop();return;}timer=setTimeout(()=>{slider.value=index+1;show();advance();},1000*(clips[0][index+1].time-clips[0][index].time));}
slider.oninput=()=>{stop();show();};button.onclick=()=>{if(timer!==null){stop();return;}if(Number(slider.value)>=Number(slider.max))slider.value=0;button.textContent='Pause';show();advance();};show();</script>'''
    if clips and any([frame["time"] for frame in clip] != [frame["time"] for frame in clips[0]] for clip in clips):
        raise ValueError("Comparison requires identical capture times across materials.")
    if end_time is not None:
        page = page.replace("<h1>Temporary material calibration — RGB only</h1>",
                            "<h1>Shortened review: {} frames within {} seconds</h1><p>Original clips and model allowlists are unchanged. Links below open original full-length replays.</p>".format(frame_count, end_time))
        (output / "short-selection.json").write_text(json.dumps(
            {"purpose": "review_only", "requested_end_seconds": end_time, "frame_count": frame_count,
             "sampling": "evenly_spaced_indices_of_existing_frames_within_window", "selections": selections}, indent=2), encoding="utf-8")
    (output / output_name).write_text(page.replace("CARDS", "".join(cards)).replace("DATA", json.dumps(clips).replace("<", "\\u003c")), encoding="utf-8")


def summarize(output, rows):
    import numpy as np
    from PIL import Image
    for row in rows:
        if not row["valid"]:
            continue
        root = output / row["case"] / row["probe"]
        manifest = json.loads((root / "manifest.json").read_text())
        boxes = [Image.open(str(root / frame["path"])).getbbox() for frame in manifest["diagnostic_frames"]]
        row["camera_clipped"] = any(box is None or box[0] == 0 or box[1] == 0 or
                                    box[2] == manifest["settings"]["image_size"] or
                                    box[3] == manifest["settings"]["image_size"] for box in boxes)
        row["diagnostics"] = manifest["diagnostics"]
        reference = output / "baseline" / row["probe"] / "privileged_geometry.npz"
        if reference.exists():
            with np.load(str(reference)) as baseline, np.load(str(root / "privileged_geometry.npz")) as current:
                distance = np.linalg.norm(current["sampled"] - baseline["sampled"], axis=2)
                row["mean_particle_distance_from_baseline"] = float(distance.mean())
                row["peak_mean_particle_distance_from_baseline"] = float(distance.mean(axis=1).max())
    (output / "summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    write_gallery(output, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=PROJECT / "configs/material_screen.json")
    parser.add_argument("--review-existing", action="store_true", help="Create a separate shortened gallery without simulation")
    parser.add_argument("--end-time", type=float, default=1.8)
    parser.add_argument("--frame-count", type=int, default=32)
    args = parser.parse_args()
    if args.review_existing:
        rows = json.loads((args.output / "summary.json").read_text())
        write_gallery(args.output, rows, args.end_time, args.frame_count)
        return
    plan_path = args.plan
    plan = json.loads(plan_path.read_text())
    base = json.loads((PROJECT / "configs" / plan["base_config"]).read_text())
    configs = screen_configs(plan, base)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    references = {}
    rows = []
    for name, settings in configs:
        case_root = args.output / name
        case_root.mkdir()
        config_path = case_root / "config.json"
        config_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        for probe in ("lift", "pull"):
            print("Running {} / {}".format(name, probe), flush=True)
            with (case_root / (probe + ".log")).open("w") as log:
                try:
                    result = subprocess.run(["bash", str(PROJECT / "scripts/softgym.sh"), "probe",
                                             "--probe", probe, "--config", str(config_path),
                                             "--observation-seconds", str(plan.get("observation_seconds", 3.22)),
                                             "--output", str(case_root / probe)], stdout=log, stderr=subprocess.STDOUT,
                                            timeout=180)
                    exit_code = result.returncode
                except subprocess.TimeoutExpired:
                    exit_code = 124
            row = {"case": name, "probe": probe, "stiffness": [settings[key] for key in
                   ("stretch_stiffness", "bend_stiffness", "shear_stiffness")], "valid": False,
                   "exit_code": exit_code}
            try:
                manifest = json.loads((case_root / probe / "manifest.json").read_text())
                fingerprint = (manifest.get("commands_sha256"), [frame["time"] for frame in manifest["frames"]])
                if exit_code != 0 or not manifest.get("valid"):
                    raise ValueError(manifest.get("failure_reason", "Probe failed; inspect log."))
                if fingerprint[0] is None or len(fingerprint[1]) != 32:
                    raise ValueError("Missing command hash or incomplete capture schedule.")
                if probe in references and fingerprint != references[probe]:
                    raise ValueError("Commands or capture schedule changed across materials.")
                references[probe] = fingerprint
                row.update(valid=True, commands_sha256=fingerprint[0])
            except (ValueError, OSError, KeyError) as error:
                row["error"] = str(error)
            rows.append(row)
            (args.output / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    summarize(args.output, rows)
    if not all(row["valid"] for row in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
