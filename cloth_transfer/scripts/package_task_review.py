"""Package an explicitly curated offline preview without simulation artifacts."""

import argparse
import json
from pathlib import Path
from urllib.parse import unquote
import zipfile

SELECTION = {
    "speed_fold": {"firm": ("slow", "fast"), "both_soft": ("slow", "fast_low")},
    "raised_release": {"firm": ("place", "drop_low"), "both_soft": ("place", "drop_low")},
    "hanging_laydown": {"firm": ("slow", "high_release"), "both_soft": ("slow", "high_release")},
    "hanging_fold": {"firm": ("slow", "sweep"), "both_soft": ("slow", "sweep")},
    "disturbed_fold": {"firm": ("anchor", "low"), "both_soft": ("anchor", "forward")},
    "spread": {"firm": ("table_pull", "high_lift"), "both_soft": ("table_pull", "lift_pull")},
    "second_fold": {"firm": ("anchor", "low"), "both_soft": ("anchor", "low")}}


def package(directory, output):
    directory = Path(directory).resolve()
    page = (directory / "index.html").read_text()
    marker = '<script id="review-data" type="application/json">'
    prefix, remainder = page.split(marker, 1)
    raw, suffix = remainder.split("</script>", 1)
    data = json.loads(raw)
    layfold = "laydown_fold" in data["comparison"]["tasks"]
    selection = {"laydown_fold": {"firm": ("center_mid", "retreat_low", "center_high"),
                                  "both_soft": ("center_mid", "center_low", "center_high")}} if layfold else SELECTION
    expected_clips = 6 if layfold else 28
    selected = []
    files = set()
    for clip in data["clips"]:
        if clip["smoke"] or clip["repeat"] != "0":
            continue
        if clip["variant"] not in selection.get(clip["task"], {}).get(clip["material"], ()):
            continue
        frames = clip["frames"]
        indices = set(range(0, len(frames), 2)) | {len(frames) - 1}
        if frames:
            indices.add(min(range(len(frames)), key=lambda index: abs(frames[index]["time"] - clip["task_start_time"])))
        clip["frames"] = [frames[index] for index in sorted(indices) if index >= 0]
        for frame in clip["frames"]:
            relative = Path(unquote(frame["path"]))
            if relative.is_absolute():
                raise ValueError("Absolute frame path")
            path = (directory / relative).resolve()
            path.relative_to(directory)
            if path.suffix != ".png" or not path.is_file():
                raise ValueError("Missing or invalid frame")
            files.add(path)
        selected.append(clip)
    if len(selected) != expected_clips:
        raise ValueError("Expected {} selected clips, found {}".format(expected_clips, len(selected)))
    data["clips"] = selected
    data["comparison"]["notice"] = (
        "CURATED TEAMMATE PREVIEW: {} selected repeat-0 clips, approximately 10 displayed frames/s. ".format(expected_clips) +
        ("Only ONE repeat exists for this feasibility pilot. " if layfold else "Two repeats collected. ") +
        "Candidate comparison tables retain the FULL collected grid, not just these selected clips. "
        "The full gallery contains all four materials and all variants/repeats. "
        "No physics or experimental sampling was changed for this preview. " + data["comparison"]["notice"])
    encoded = json.dumps(data, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    page = (prefix + marker + encoded + "</script>" + suffix).replace("<h1>Task screen</h1>", "<h1>Task screen — teammate highlights</h1>")
    (directory / "highlights.html").write_text(page)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("START_HERE.html", page)
        archive.writestr("README.txt", "Extract the WHOLE ZIP, then open START_HERE.html in a desktop browser. No installation, login, or server needed. Choose task/material, Play, or Final frames. Click an image for full resolution. Full setup shows preparation; Task motion synchronizes actions. This is a curated preview; score tables use the full collected grid. Check the page notice for the number of repeats. Simulation-only, not learned-policy or held-out results.\n")
        for path in sorted(files):
            archive.write(path, path.relative_to(directory).as_posix())
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive integrity check failed")
    print(str(output) + " ({:.1f} MiB, {} frames)".format(Path(output).stat().st_size / 1024 ** 2, len(files)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    package(arguments.directory, arguments.output)
