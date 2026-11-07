"""Offline synchronized render grid and descriptive pilot quality tables."""

import html
import json


def write_review(directory, ledger):
    sections = []
    clips = []
    summaries = []
    for entry in ledger["batches"]:
        root = directory / entry["token"] / "screen"
        heading = "Repeat {} · job {} · {}".format(entry["repeat"], entry.get("job_id", "unconfirmed"), entry["state"])
        if not (root / "summary.json").exists():
            sections.append("<h2>{}</h2><p>No collected render results yet.</p>".format(html.escape(heading)))
            continue
        rows = json.loads((root / "summary.json").read_text())
        summaries.append({"repeat": entry["repeat"], "rows": rows})
        materials = list(dict.fromkeys(row["material"] for row in rows))
        trajectories = list(dict.fromkeys(row["trajectory"] for row in rows))
        scores = {(row["material"], row["trajectory"]): row.get("quality") for row in rows if row["valid"]}
        table = '<table><tr><th>Material</th>' + ''.join('<th>{}</th>'.format(html.escape(name)) for name in trajectories) + '</tr>'
        for material in materials:
            available = [scores[material, name] for name in trajectories if (material, name) in scores]
            best = max(available) if available else None
            table += '<tr><th>{}</th>'.format(html.escape(material))
            for trajectory in trajectories:
                quality = scores.get((material, trajectory))
                label = 'FAILED' if quality is None else '{:.4f}{}'.format(quality, ' ★' if quality == best else '')
                table += '<td style="background:{}">{}</td>'.format('#d4edda' if quality is not None and quality == best else '#fff', label)
            table += '</tr>'
        table += '</table><p>★ Best sampled quality for that material; not a calibrated success label.</p>'
        cards = []
        for row in rows:
            episode = root / row["episode"]
            manifest_path = episode / "manifest.json"
            record = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
            frames = [{"time": frame["time"], "path": str((episode / frame["path"]).relative_to(directory))}
                      for frame in record.get("frames", [])]
            index = len(clips)
            clips.append(frames)
            quality = "{:.4f}".format(row["quality"]) if row["valid"] else "FAILED"
            label = row["material"] + " / " + row["trajectory"]
            link = str((episode / "index.html").relative_to(directory))
            cards.append('<article><strong>{}</strong><p>Q = {} · <a href="{}">individual replay</a></p><img id="clip-{}" alt="{}"><small id="time-{}"></small></article>'.format(
                html.escape(label), quality, html.escape(link), index, html.escape(label), index))
        sections.append("<h2>{}</h2>{}<div class=grid>{}</div>".format(html.escape(heading), table, "".join(cards)))
    comparison = compare_repeats(summaries, ledger.get("plan", {}).get("decision_rule"), 4 * len(ledger.get("plan", {}).get("trajectories", [0] * 4)))
    (directory / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    page = '''<!doctype html><meta charset="utf-8"><title>Folding pilot review</title>
<style>body{font:15px system-ui;margin:24px;background:#fafafa;color:#222}.grid{display:grid;grid-template-columns:repeat(4,minmax(160px,1fr));gap:12px}article{background:white;border:1px solid #ccc;padding:10px}img{width:100%;aspect-ratio:1;object-fit:contain;background:#ddd}small{display:block}header{position:sticky;top:0;background:#fafafa;padding:12px;z-index:1;border-bottom:1px solid #aaa}pre{white-space:pre-wrap}input{width:45%}@media(max-width:850px){.grid{grid-template-columns:repeat(2,1fr)}}</style>
<style>table{border-collapse:collapse;margin:16px 0}td,th{padding:10px;border:1px solid #bbb}</style>
<h1>Folding pilot: same trajectories across materials</h1>
<p>Clips are grouped by material in the fixed trajectory order shown in the score table. Higher Q is better (closer to zero). No success threshold has been calibrated. These are simulated folds, not learned-policy results.</p>
<header><button id=play>Play</button> <button id=final>Final frames</button> <input id=seek type=range min=0 max=3.22 step=0.01 value=0> <span id=clock></span><p>Playback uses actual seconds; shorter clips hold their final frame. Pickers are shown for debugging, not encoder inputs.</p></header>
SECTIONS
<h2>Descriptive comparison</h2><pre>COMPARISON</pre>
<script>const clips=CLIPS;const seek=document.getElementById('seek');let timer=null;let finalMode=false;
seek.max=Math.max(0,...clips.flat().map(frame=>frame.time));
function show(){const time=Number(seek.value);document.getElementById('clock').textContent=finalMode?'Final settled frames':time.toFixed(2)+' s';clips.forEach((frames,index)=>{if(!frames.length)return;const eligible=frames.filter(frame=>frame.time<=time+1e-6);const frame=finalMode?frames[frames.length-1]:(eligible[eligible.length-1]||frames[0]);document.getElementById('clip-'+index).src=frame.path;document.getElementById('time-'+index).textContent='Frame at '+frame.time.toFixed(2)+' s';});}
function stop(){clearInterval(timer);timer=null;document.getElementById('play').textContent='Play';}
seek.oninput=()=>{stop();finalMode=false;show();};document.getElementById('final').onclick=()=>{stop();finalMode=true;show();};
document.getElementById('play').onclick=()=>{if(timer){stop();return;}finalMode=false;if(Number(seek.value)>=Number(seek.max))seek.value=0;document.getElementById('play').textContent='Pause';timer=setInterval(()=>{seek.value=Math.min(Number(seek.max),Number(seek.value)+.05);show();if(Number(seek.value)>=Number(seek.max))stop();},50);};show();</script>'''
    page = page.replace("SECTIONS", "".join(sections)).replace("COMPARISON", html.escape(json.dumps(comparison, indent=2)))
    (directory / "index.html").write_text(page.replace("CLIPS", json.dumps(clips).replace("<", "\\u003c")), encoding="utf-8")


def compare_repeats(summaries, decision_rule=None, expected_count=16):
    if len(summaries) != 2 or any(len(item["rows"]) != expected_count or not all(row["valid"] for row in item["rows"]) for item in summaries):
        return {"status": "incomplete", "note": "Both valid repeats are needed for the full comparison."}
    tables = [{(row["material"], row["trajectory"]): row["quality"] for row in item["rows"]} for item in summaries]
    if tables[0].keys() != tables[1].keys():
        raise ValueError("Repeat cells do not match.")
    materials = sorted({material for material, trajectory in tables[0]})
    trajectories = sorted({trajectory for material, trajectory in tables[0]})
    means = {key: (tables[0][key] + tables[1][key]) / 2 for key in tables[0]}
    global_best = max(trajectories, key=lambda trajectory: sum(means[material, trajectory] for material in materials))
    per_material = {}
    for material in materials:
        best = max(trajectories, key=lambda trajectory: means[material, trajectory])
        per_material[material] = {"best_mean_trajectory": best,
            "repeat_winners": [max(trajectories, key=lambda trajectory: table[material, trajectory]) for table in tables],
            "mean_quality": {trajectory: means[material, trajectory] for trajectory in trajectories},
            "repeat_absolute_difference": {trajectory: abs(tables[0][material, trajectory] - tables[1][material, trajectory]) for trajectory in trajectories},
            "in_sample_oracle_gain": means[material, best] - means[material, global_best]}
    diagnostic = {}
    if decision_rule:
        qualifying = []
        for material, item in per_material.items():
            best = item["best_mean_trajectory"]
            noise = max(item["repeat_absolute_difference"][best], item["repeat_absolute_difference"][global_best])
            threshold = max(decision_rule["minimum_quality_gain"], decision_rule["repeat_difference_multiplier"] * noise)
            item["diagnostic_gain_threshold"] = threshold
            item["qualifies"] = (item["repeat_winners"] == [best, best] and best != global_best
                                  and item["in_sample_oracle_gain"] > threshold)
            if item["qualifies"]:
                qualifying.append(material)
        cross_repeat = []
        for source, target in ((tables[0], tables[1]), (tables[1], tables[0])):
            fixed = max(trajectories, key=lambda trajectory: sum(source[material, trajectory] for material in materials))
            gains = {material: target[material, max(trajectories, key=lambda trajectory: source[material, trajectory])] - target[material, fixed]
                     for material in materials}
            cross_repeat.append({"source_selected_fixed": fixed, "gains_on_other_repeat": gains})
        diagnostic = {"predeclared_rule": decision_rule, "qualifying_materials": qualifying,
                      "cross_repeat_selection": cross_repeat,
                      "next_step": "Review qualifying differences before training" if qualifying else "Stop search; task has not demonstrated material-dependent selection benefit"}
    return {"status": "complete", "best_global_mean_trajectory": global_best, "materials": per_material, "diagnostic": diagnostic,
            "warning": "Descriptive in-sample comparison, not held-out policy performance or proof of success. Inspect geometry/renders; two repeats do not establish statistical significance."}
