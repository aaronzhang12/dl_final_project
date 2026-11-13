"""Dependency-free, offline task-screen review; no simulation or job operations.

Quality is assumed higher-is-better *within* a task. Completeness is checked
against batch plan cases when supplied and an identical observed candidate grid.
Smoke clips are visual diagnostics only and never enter numeric comparisons.
"""

import json
import math
from pathlib import Path
from urllib.parse import quote, unquote
import zipfile


_NOTICE = ("Exploratory in-sample oracle comparison, not held-out performance or a "
           "success claim. Higher quality is better within each task only. Scores "
           "must not be pooled across task families. Inspect rendered behavior. "
           "Smoke batches are excluded from comparisons. Completeness uses batch "
           "plan cases when available; otherwise wholly absent candidates cannot "
           "be detected from observed unions. All tasks are custom protocols on "
           "the ClothFold scene, not separate benchmark environments.")


_TASKS = {
    "laydown_fold": {
        "label": "Laydown then fold · continuous two-phase path",
        "use_case": "Place and fold a hanging cloth without first flattening it completely.",
        "setup": "Lift held edge above the free-edge target, hold hanging, then lower/move left to the transition waypoint and fold back right. Both phases are precomputed.",
        "pros": "Top and side views show whether partial support and half-fold overlap actually form. The lower schematic shows commands, not measured cloth.",
        "caveats": "One repeat only. No intermediate reset, contact-success gate, dwell, or cloth-state feedback. Gray schematic interval is the intended target, not guaranteed support."},
    "speed_fold": {
        "label": "Speed fold · timing a fold",
        "use_case": "Explore fold timing for a cloth-handling cycle.",
        "setup": "Fold motion durations: 0.7, 1 and 2 seconds.",
        "pros": "A simple timing contrast for inspecting motion and final shape.",
        "caveats": "Speed differences alone do not establish material-specific benefit."},
    "raised_release": {
        "label": "Raised release · pre-drop placement",
        "use_case": "Inspect cloth placement while held above a receiving surface.",
        "setup": "Raised heights: 0.04 and 0.10 simulator units; picker motion stops before the drop. Recording includes release and settling.",
        "pros": "Makes pre-drop geometry visible at two heights.",
        "caveats": "No drop or settled landing outcome is observed; do not infer release performance."},
    "hanging_laydown": {
        "label": "Hanging laydown · placing suspended cloth",
        "use_case": "Explore laying hanging fabric onto a surface.",
        "setup": "Lift for 2 seconds, hold for 1 second, then lay down.",
        "pros": "Exposes the transition from hanging geometry to surface contact.",
        "caveats": "Inspect the lift and hold as well as task motion; setup state can affect the outcome."},
    "hanging_fold": {
        "label": "Hanging fold · folding suspended cloth",
        "use_case": "Explore folding cloth from a suspended starting state.",
        "setup": "Lift for 2 seconds, hold for 1 second, then fold to the opposite edge.",
        "pros": "Shows a fold starting from a hanging configuration.",
        "caveats": "Hanging setup and grasp fidelity require visual review before interpreting scores."},
    "disturbed_fold": {
        "label": "Disturbed fold · folding an uneven start",
        "use_case": "Explore folding fabric that is not initially flat.",
        "setup": "Compress to 0.85× with a 0.035-unit sinusoidal disturbance; settle for 1 second.",
        "pros": "Provides a controlled non-flat starting condition.",
        "caveats": "This synthetic disturbance is not evidence of robustness to real-world wrinkles."},
    "spread": {
        "label": "Spread · opening compressed cloth",
        "use_case": "Explore spreading fabric before later handling.",
        "setup": "Compress to 0.55× with a 0.06-unit disturbance; settle for 1 second, then pull mid-edge.",
        "pros": "Makes unfolding and surface coverage changes inspectable.",
        "caveats": "Coverage alone may conceal wrinkles or grasp problems; inspect the frames."},
    "second_fold": {
        "label": "Second fold · sequential cloth handling",
        "use_case": "Explore a second manipulation after a physical first fold.",
        "setup": "Execute the first fold, then regrasp with a ONE-PARTICLE picker.",
        "pros": "Retains the physical first-fold state for examining a subsequent motion.",
        "caveats": "NOT a multilayer grasp. One-particle regrasp can move one layer; inspect actual grasp mismatch warnings. No multilayer folding capability is claimed."},
}


def _local(root, relative):
    """Resolve only relative paths contained by root, including through symlinks."""
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("Expected a relative artifact path")
    path = (root / relative).resolve()
    path.relative_to(root.resolve())
    return path


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _png(path):
    if path.suffix.lower() != ".png":
        return False
    try:
        with path.open("rb") as stream:
            return stream.read(8) == b"\x89PNG\r\n\x1a\n"
    except OSError:
        return False


def _safe_json(value):
    # Escape HTML parser delimiters, including closing script tags in JSON strings.
    return (json.dumps(value, ensure_ascii=True, allow_nan=False)
            .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))


def _clean(value):
    """Keep malformed non-finite metadata from breaking the embedded JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean(item) for item in value]
    return value


def _card_fields(record, metrics):
    """Recorded values only; stiffness ordering matches the ClothFold settings."""
    config = record.get("task_config", {})
    settings = record.get("settings", {})
    config = config if isinstance(config, dict) else {}
    settings = settings if isinstance(settings, dict) else {}
    stiffness = config.get("stiffness", [])
    stiffness = stiffness if isinstance(stiffness, list) else []
    fields = {key: config.get(key) for key in ("duration", "arc", "forward", "release_height")}
    for index, name in enumerate(("stretch", "bend", "shear")):
        fields[name] = settings.get(name + "_stiffness",
                                    stiffness[index] if index < len(stiffness) else None)
    width, error = metrics.get("initial_width"), metrics.get("corner_error")
    fields["corner_error_over_width"] = error / width if (
        _finite(width) and width > 0 and _finite(error)) else None
    fields["footprint_iou"] = metrics.get("footprint_iou")
    return {key: value if _finite(value) else None for key, value in fields.items()}


def _compare(clips, unavailable, entries, issues):
    planned = {}
    scopes = {}
    smoke_tokens = set()
    for entry in entries:
        token = str(entry.get("token", ""))
        if entry.get("batch") in ("smoke", "smoke_camera"):
            smoke_tokens.add(token)
            continue
        plan = entry.get("plan", {})
        cases = plan.get("cases") if isinstance(plan, dict) else None
        if isinstance(cases, list) and all(isinstance(case, dict) and
                all(key in case for key in ("task", "variant", "material", "repeat")) for case in cases):
            scopes[token] = {str(case["task"]) for case in cases}
            for case in cases:
                planned.setdefault(str(case["task"]), set()).add(
                    tuple(str(case[key]) for key in ("material", "variant", "repeat")))
    tasks = {}
    for task in sorted({clip["task"] for clip in clips} | set(planned)):
        rows = [clip for clip in clips if clip["task"] == task and not clip["smoke"]]
        planned_cells = planned.get(task, set())
        observed = {(row["material"], row["variant"], row["repeat"]) for row in rows}
        all_cells = planned_cells | observed
        materials = sorted({cell[0] for cell in all_cells})
        variants = sorted({cell[1] for cell in all_cells})
        repeats = sorted({cell[2] for cell in all_cells})
        cells = {}
        problems = [message for token, message in issues if token not in smoke_tokens
                    and (token not in scopes or task in scopes[token])]
        missing = planned_cells - observed
        if missing:
            problems.append("Missing planned cells: " + repr(sorted(missing)))
        if not rows:
            problems.append("No non-smoke numeric rows collected")
        for row in rows:
            key = (row["material"], row["variant"], row["repeat"])
            if key in cells:
                problems.append("Duplicate cell: " + repr(key))
            quality = row["metrics"].get("quality")
            if row["valid"] is not True or not _finite(quality):
                problems.append("Invalid or missing finite quality: " + repr(key))
            cells[key] = quality
        expected = len(materials) * len(variants) * len(repeats)
        if len(cells) != expected:
            problems.append("Incomplete material × variant × repeat grid")
        result = {"status": "incomplete" if problems else "complete",
                  "materials": materials, "variants": variants, "repeats": repeats,
                  "observed_cells": len(cells), "expected_cells": expected,
                  "planned_cells": len(planned_cells),
                  "missing_planned_cells": [list(cell) for cell in sorted(missing)],
                  "completeness_basis": "planned cases and identical grid" if task in planned else "observed union",
                  "reasons": problems}
        if not problems:
            means = {material: {variant: sum(cells[material, variant, repeat] / len(repeats)
                                           for repeat in repeats)
                                for variant in variants} for material in materials}
            shared = {variant: sum(means[material][variant] / len(materials)
                                   for material in materials) for variant in variants}
            # Lexical order breaks exact ties; all co-winners are also recorded.
            def ranking(scores):
                return [{"variant": variant, "mean_quality": scores[variant]}
                        for variant in sorted(scores, key=lambda v: (-scores[v], v))]
            shared_best = ranking(shared)[0]["variant"]
            per_material = {}
            for material, scores in means.items():
                best = max(scores.values())
                per_material[material] = {
                    "best_variants": [v for v in variants if scores[v] == best],
                    "ranking": ranking(scores),
                    "best_quality": best, "shared_quality": scores[shared_best],
                    "exploratory_oracle_gain": best - scores[shared_best]}
            result.update(best_shared_variant=shared_best,
                          best_shared_variants=[v for v in variants if shared[v] == shared[shared_best]],
                          shared_ranking=ranking(shared), per_material=per_material,
                          exploratory_oracle_gain=sum(item["exploratory_oracle_gain"] / len(materials)
                                                      for item in per_material.values()))
        tasks[task] = result
    return {"notice": _NOTICE, "tasks": tasks, "unavailable_artifacts": unavailable}


def write_task_review(directory, ledger):
    """Write index.html and comparison.json, returning the comparison dictionary.

    Reads only roots/<batch token>/screen summaries and referenced manifests/PNGs.
    Invalid/missing renders are reported independently of numeric row validity.
    Missing summaries block only their planned tasks; unknown membership blocks
    comparisons conservatively. Smoke batches never block or enter comparisons.
    At most 200 frames per clip are retained, including motion start/endpoints.
    """
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    clips, batches, unavailable, issues = [], [], [], []
    def issue(token, message):
        message = token + ": " + message
        unavailable.append(message)
        issues.append((token, message))
    for entry in ledger.get("batches", []):
        token = str(entry.get("token", ""))
        batches.append({key: str(entry.get(key, "unknown")) for key in ("token", "job_id", "state", "batch")})
        try:
            # Tokens identify a single root, not arbitrary relative directories.
            if not token or token in (".", "..") or "/" in token or "\\" in token:
                raise ValueError("Invalid token")
            screen = _local(directory, "roots/" + token + "/screen")
            rows = _read(_local(screen, "summary.json"))
            if not isinstance(rows, list):
                raise ValueError("Summary must be a list")
        except (OSError, ValueError, TypeError):
            issue(token, "missing, unsafe or unreadable summary.json")
            continue
        if not rows:
            issue(token, "empty summary.json")
        for row in rows:
            if not isinstance(row, dict) or any(key not in row for key in ("task", "variant", "material", "repeat")):
                issue(token, "malformed summary row")
                continue
            clip = {key: str(row[key]) for key in ("task", "variant", "material", "repeat")}
            clip.update(token=token, smoke=entry.get("batch") in ("smoke", "smoke_camera"), valid=row.get("valid") is True,
                        metrics=_clean(row.get("metrics")) if isinstance(row.get("metrics"), dict) else {},
                        error=str(row.get("error") or ""), frames=[], warnings=[])
            record = {}
            try:
                episode = _local(screen, row.get("episode"))
                record = _read(_local(episode, "manifest.json"))
                if not isinstance(record, dict):
                    raise ValueError("Manifest must be an object")
            except (OSError, ValueError, TypeError):
                record = {}
                clip["warnings"].append("Missing, unsafe or unreadable episode manifest")
            for key in ("setup", "settings", "task_config"):
                clip[key] = _clean(record.get(key, {}))
            # Manifest diagnostics can supplement summary metrics without altering
            # the summary quality used for numerical comparisons.
            card_metrics = record.get("metrics", {})
            card_metrics = dict(card_metrics) if isinstance(card_metrics, dict) else {}
            card_metrics.update(clip["metrics"])
            clip["card_fields"] = _card_fields(record, card_metrics)
            for source in (row, record):
                warnings = source.get("warnings", [])
                if not isinstance(warnings, list):
                    warnings = [warnings]
                clip["warnings"].extend(item if isinstance(item, str) else json.dumps(_clean(item))
                                        for item in warnings if item)
            motion_start = record.get("task_start_time")
            clip["task_start_time"] = motion_start if _finite(motion_start) and motion_start >= 0 else 0
            if motion_start is None or not _finite(motion_start) or motion_start < 0:
                clip["warnings"].append("Task start time unavailable; motion playback uses full setup origin")
            frames = record.get("frames", [])
            if not isinstance(frames, list):
                frames = []
                clip["warnings"].append("Malformed frame list")
            valid_frames = []
            for frame in frames:
                try:
                    if not isinstance(frame, dict) or not _finite(frame.get("time")) or frame["time"] < 0:
                        raise ValueError("Invalid timestamp")
                    path = _local(episode, frame.get("path"))
                    if not _png(path):
                        raise ValueError("Missing PNG")
                    valid_frames.append({"path": quote(path.relative_to(directory).as_posix(), safe="/"),
                                         "time": frame["time"], "phase": str(frame.get("phase", ""))})
                except (OSError, ValueError, TypeError):
                    clip["warnings"].append("Missing or unsafe frame / invalid timestamp")
            valid_frames.sort(key=lambda frame: frame["time"])
            clip["available_frame_count"] = len(valid_frames)
            if len(valid_frames) > 200:
                indices = {round(i * (len(valid_frames) - 1) / 197) for i in range(198)}
                after = next((i for i, frame in enumerate(valid_frames)
                              if frame["time"] >= clip["task_start_time"]), len(valid_frames) - 1)
                indices.update((max(0, after - 1), after))
                # Fill spare slots if motion-boundary frames were already sampled.
                for i in range(len(valid_frames)):
                    if len(indices) >= 200:
                        break
                    indices.add(i)
                valid_frames = [valid_frames[i] for i in sorted(indices)]
            clip["frames"] = valid_frames
            clip["warnings"] = sorted(set(clip["warnings"]))
            clips.append(clip)
    comparison = _compare(clips, unavailable, ledger.get("batches", []), issues)
    payload = {"clips": clips, "batches": batches, "comparison": comparison, "task_descriptions": _TASKS}
    payload["initial_task"] = ("hanging_laydown" if "hanging_laydown" in comparison["tasks"]
                               else next(iter(comparison["tasks"]), ""))
    (directory / "comparison.json").write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (directory / "index.html").write_text(_HTML.replace("__PAYLOAD__", _safe_json(payload)), encoding="utf-8")
    return comparison


def export_gallery(directory, output_zip):
    """Export generated index.html and only PNGs referenced by its embedded data.

    No directory recursion, manifests, logs, source, or arbitrary HTML links are
    included. Paths are revalidated on export; missing images are skipped.
    """
    directory = Path(directory).resolve()
    page = _local(directory, "index.html").read_text(encoding="utf-8")
    marker = '<script id="review-data" type="application/json">'
    payload = json.loads(page.split(marker, 1)[1].split("</script>", 1)[0])
    paths = set()
    for clip in payload["clips"]:
        for frame in clip["frames"]:
            try:
                path = _local(directory, unquote(frame["path"]))
                if _png(path):
                    paths.add(path)
            except (ValueError, TypeError, OSError):
                continue
    output_zip = Path(output_zip)
    if output_zip.resolve() in paths or output_zip.resolve() == (directory / "index.html"):
        raise ValueError("Archive would overwrite a gallery asset")
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("index.html", page)
        for path in sorted(paths):
            archive.write(path, path.relative_to(directory).as_posix())
    return output_zip


_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Task screen · offline review</title>
<style>
:root{color-scheme:light;font:15px/1.5 system-ui,sans-serif;color:#1b3041;background:#eef3f6}
body{max-width:1600px;margin:auto;padding:24px}h1{font-size:2.2rem;margin:0}h2{margin:12px 0}p{max-width:100ch}.eyebrow{color:#136c75;letter-spacing:.15em;font-size:.8rem;font-weight:700}
.controls,article,.panel{background:white;border:1px solid #d1dfe6;border-radius:14px;padding:18px;box-shadow:0 3px 14px #19364b08}
.controls{position:sticky;top:8px;z-index:1;display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:22px 0}button,select{font:inherit;border:1px solid #aabfc9;border-radius:7px;background:#f5fafb;padding:7px 12px}button{cursor:pointer}#play{background:#176b74;color:white}#seek{flex:1;min-width:140px}#clock{font-variant-numeric:tabular-nums}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin:20px 0}article img{width:100%;aspect-ratio:1;object-fit:contain;background:#e9eef2;border-radius:8px}article h3{margin:0}.muted,small{color:#526976}small{display:block}.warn{color:#852e16;background:#fff0e5;border-left:4px solid #c95124;padding:12px;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.5 ui-monospace,monospace;background:#f0f5f7;padding:12px;border-radius:8px}summary{cursor:pointer;padding:6px 0}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:10px;border-bottom:1px solid #dbe5eb}.panel{margin:18px 0;overflow:auto}label{white-space:nowrap}button:focus-visible,select:focus-visible{outline:3px solid #e5b44d}
.grid.dual{grid-template-columns:repeat(2,minmax(0,1fr))}@media(max-width:650px){.grid.dual{grid-template-columns:1fr}}
@media(max-width:1100px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:600px){.grid{grid-template-columns:minmax(0,1fr)}body{padding:12px}}article{min-width:0;overflow-wrap:anywhere}.params{font-size:13px;background:#f0f5f7;padding:9px;border-radius:8px}article a{display:block}
</style></head><body>
<div class="eyebrow">SIMULATION / EXPLORATORY REVIEW</div><h1>Task screen</h1>
<p id="notice"></p><p class="muted">Offline · recorded RGB frames · 1× wall-clock playback. Choose full setup or synchronize each clip at its recorded task motion start; shorter clips hold their last frame. Up to 200 frames per clip. Setup and commands are diagnostic records.</p>
<details class="panel"><summary>Collection status & missing artifacts</summary><pre id="status"></pre></details>
<div class="controls"><label>Task <select id="task"></select></label><label>Repeat <select id="repeat"></select></label><label>Material <select id="material"></select></label><label><input id="hide-smoke" type="checkbox" checked> Hide smoke</label><label>Timeline <select id="timeline"><option value="motion">Task motion</option><option value="full">Full setup</option></select></label><button id="play">Play</button><button id="final">Final frames</button><input id="seek" aria-label="Simulation time" type="range" min="0" max="0" step="0.001" value="0"><output id="clock"></output></div>
<p id="filter-note" class="muted"></p><section id="task-help" class="panel"></section><section id="analysis" class="panel"></section><main id="grid" class="grid"></main>
<script id="review-data" type="application/json">__PAYLOAD__</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('review-data').textContent);
const $=id=>document.getElementById(id), clips=data.clips;
const node=(tag,text,parent,cls)=>{const el=document.createElement(tag);if(text!==undefined)el.textContent=text;if(cls)el.className=cls;if(parent)parent.append(el);return el;};
const pretty=x=>JSON.stringify(x,null,2), fmt=x=>Number(x).toFixed(5);
$('notice').textContent=data.comparison.notice;
$('status').textContent=pretty({batches:data.batches,unavailable:data.comparison.unavailable_artifacts});
let active=[],views=[],playing=false,request=null,start=0,origin=0,finalMode=false;
function options(select,values){select.replaceChildren();values.forEach(value=>{const o=node('option',value,select);o.value=value;});}
function stop(){playing=false;cancelAnimationFrame(request);$('play').textContent='Play';}
function offset(clip){return $('timeline').value==='motion'?clip.task_start_time:0;}
function frameAt(clip,time,final){let frame=clip.frames[0];if(final)return clip.frames[clip.frames.length-1];const target=time+offset(clip);for(const f of clip.frames){if(f.time>target)break;frame=f;}return frame;}
function show(){const t=Number($('seek').value);$('clock').textContent=finalMode?'Final frames':t.toFixed(2)+' s '+($('timeline').value==='motion'?'from task motion':'from setup');views.forEach(({clip,img,caption,link})=>{if(!clip.frames.length)return;const frame=frameAt(clip,t,finalMode);if(img.getAttribute('src')!==frame.path){img.hidden=false;img.setAttribute('src',frame.path);link.setAttribute('href',frame.path);}caption.textContent=frame.time.toFixed(3)+' s recorded · '+(frame.time-clip.task_start_time).toFixed(3)+' s from task motion · '+frame.phase;});}
function visibleClips(pool,hideSmoke){const ordinary=pool.filter(c=>!c.smoke);return hideSmoke&&ordinary.length?ordinary:pool;}
function cardText(fields){const n=(key,unit='')=>Number.isFinite(fields[key])?String(Number(fields[key].toFixed(4)))+unit:'unavailable';return ['Duration '+n('duration',' s')+' · arc '+n('arc',' units')+' · forward '+n('forward',' units')+' · release height '+n('release_height',' units'),'Stiffness: stretch '+n('stretch')+' · bend '+n('bend')+' · shear '+n('shear'),'Corner error / width '+n('corner_error_over_width')+' · footprint IoU '+n('footprint_iou')];}
function taskHelp(){const box=$('task-help');box.replaceChildren();const task=$('task').value,d=data.task_descriptions[task];node('h2',d?d.label:task||'Task context',box);node('p','Custom protocol on the ClothFold scene. These are exploratory task designs; no benefit has been established.',box,'muted');node('p','Units: duration in seconds; arc, forward and release height in simulator units, not calibrated physical distances. Stiffness values are dimensionless simulator coefficients. Corner error / initial cloth width is dimensionless (lower is better). Footprint IoU is a dimensionless overlap ratio, 0–1 (higher is better), against this task’s target. Quality is dimensionless and task-specific; do not compare across task families. Missing values are unavailable, never zero. Click a frame to inspect its actual PNG.',box,'muted');if(d){[['Use case',d.use_case],['Setup',d.setup],['What to inspect',d.pros],['Caveats',d.caveats]].forEach(([label,text])=>node('p',label+': '+text,box));}else node('p','No task-specific description supplied. Review the recorded setup and commands below.',box);}
function details(parent,title,value){const d=node('details',undefined,parent);node('summary',title,d);node('pre',pretty(value),d);}
function analysis(){const box=$('analysis');box.replaceChildren();node('h2','Within-task candidate comparison',box);const result=data.comparison.tasks[$('task').value];if(!result){node('p','No collected results yet.',box);return;}node('p','Uses all non-smoke repeats for this task, regardless of playback selection. Smoke renders remain visible but never enter comparisons. Equal weight per repeat and material. Ties use lexical order; co-winners are recorded.',box,'muted');if(result.status!=='complete'){node('p','Comparison withheld: candidate grid is incomplete or invalid.',box,'warn');node('pre',result.reasons.join('\n'),box);return;}
node('p','Best shared candidate: '+result.best_shared_variant+' · exploratory mean oracle gain: '+fmt(result.exploratory_oracle_gain),box);
const table=node('table',undefined,box),head=node('tr',undefined,node('thead',undefined,table));['Material','Best candidate(s)','Best quality','Shared quality','Oracle gain'].forEach(t=>node('th',t,head));const body=node('tbody',undefined,table);Object.entries(result.per_material).forEach(([material,r])=>{const tr=node('tr',undefined,body);[material,r.best_variants.join(', '),fmt(r.best_quality),fmt(r.shared_quality),fmt(r.exploratory_oracle_gain)].forEach(t=>node('td',t,tr));});details(box,'Candidate rankings & comparison record',result);}
function render(){stop();finalMode=false;$('grid').classList.toggle('dual',$('task').value==='laydown_fold');const pool=clips.filter(c=>c.task===$('task').value&&c.repeat===$('repeat').value&&(!$('material').value||c.material===$('material').value));active=visibleClips(pool,$('hide-smoke').checked);$('filter-note').textContent=active.length?(active.every(c=>c.smoke)&&$('hide-smoke').checked?'Showing smoke because no non-smoke clips match these filters.':'Gallery filters affect renders only; comparisons use all eligible materials and repeats.'):'No clips match these filters.';$('grid').replaceChildren();views=[];let duration=0;active.forEach(clip=>{const card=node('article',undefined,$('grid'));node('h3',clip.variant,card);node('p',clip.material+' · repeat '+clip.repeat,card);node('small',clip.token+(clip.smoke?' · SMOKE — visual diagnostic only; excluded from comparisons':''),card);if(clip.error||clip.warnings.length)node('p','Review warnings: '+[clip.error,...clip.warnings].filter(Boolean).join(' · '),card,'warn');node('p',(clip.valid?'Valid numeric row':'INVALID row')+' · quality '+(clip.metrics.quality==null?'unavailable':clip.metrics.quality),card);cardText(clip.card_fields).forEach(text=>node('p',text,card,'params'));const link=node('a',undefined,card);link.target='_blank';link.rel='noopener noreferrer';link.title='Open actual PNG in a new tab';const img=node('img',undefined,link);img.alt=clip.task+' / '+clip.variant+' / '+clip.material;img.hidden=!clip.frames.length;if(clip.task==='laydown_fold')img.style.aspectRatio='16 / 11';const caption=node('small',clip.frames.length?'':'No rendered frames available.',card);img.onerror=()=>{img.hidden=true;caption.textContent='Rendered frame unavailable.';};if(clip.frames.length)duration=Math.max(duration,clip.frames[clip.frames.length-1].time-offset(clip));details(card,'Setup',clip.setup);details(card,'Commands / task configuration',clip.task_config);details(card,'Settings & metrics',{settings:clip.settings,metrics:clip.metrics,available_frames:clip.available_frame_count,shown_frames:clip.frames.length,task_start_time:clip.task_start_time});views.push({clip,img,caption,link});});$('seek').max=duration;$('seek').value=0;taskHelp();analysis();show();}
function chooseTask(){const previous=$('material').value;options($('material'),['',...[...new Set(clips.filter(c=>c.task===$('task').value).map(c=>c.material))].sort()]);$('material').options[0].textContent='All';if([...$('material').options].some(o=>o.value===previous))$('material').value=previous;options($('repeat'),[...new Set(clips.filter(c=>c.task===$('task').value).map(c=>c.repeat))].sort());render();}
options($('task'),Object.keys(data.comparison.tasks));$('task').value=data.initial_task;[...$('task').options].forEach(o=>{const d=data.task_descriptions[o.value];if(d)o.textContent=d.label;});$('task').onchange=chooseTask;$('repeat').onchange=render;$('timeline').onchange=render;$('material').onchange=render;$('hide-smoke').onchange=render;
$('seek').oninput=()=>{stop();finalMode=false;show();};$('final').onclick=()=>{stop();finalMode=true;$('seek').value=$('seek').max;show();};
function tick(now){if(!playing)return;const t=Math.min(Number($('seek').max),origin+(now-start)/1000);$('seek').value=t;show();if(t>=Number($('seek').max))stop();else request=requestAnimationFrame(tick);}
$('play').onclick=()=>{if(playing){stop();return;}if(Number($('seek').max)===0)return;finalMode=false;if(Number($('seek').value)>=Number($('seek').max))$('seek').value=0;origin=Number($('seek').value);start=performance.now();playing=true;$('play').textContent='Pause';request=requestAnimationFrame(tick);};chooseTask();
</script></body></html>
'''
