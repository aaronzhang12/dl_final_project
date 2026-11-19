"""Render the companion tables from the archived numerical results."""

import json
from physics import OUT


def write():
    r = json.loads((OUT / "results.json").read_text())
    names = {
        "shared-net": "Learned shared",
        "empirical": "Empirical shared",
        "surface": "Smooth shared",
        "image": "Initial image",
        "nudge-video": "Nudge video",
        "full-video": "Full video",
        "nudge-motion": "Nudge motion",
        "full-motion": "Full motion",
        "full-error": "Full scalar error",
    }
    out = [
        "# Executed placement tables",
        "",
        "Means on 40 confirmation exteriors. Pose and center errors are millimeters. Heading error is degrees across the three orientation-scored families. Success uses 20 mm and 20° tolerances with orientation symmetry as in the original study.",
        "",
    ]
    for goalset in ("continuous", "original", "full_goal"):
        for n in ("64", "512"):
            group = {
                "continuous": "Twelve continuous goals",
                "original": "Four original goals",
                "full_goal": "Designated full-push goal",
            }[goalset]
            out.extend(
                [
                    f"## {group}, {n} candidates",
                    "",
                    "| Input | Practice | Pose mm | Center mm | Heading ° | Success |",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            for m, name in names.items():
                for k in ("0", "2", "5"):
                    a = r["placement"][m][k][n][goalset]
                    out.append(
                        f"| {name} | {k} | {a['error_mm']:.2f} | {a['translation_mm']:.2f} | {a['rotation_deg_non_cyl']:.2f} | {a['success']:.1%} |"
                    )
            out.append("")
    out.extend(
        [
            "## Searching 512 instead of 64",
            "",
            "Positive paired differences favor 512. Conditional gain and fraction helped are restricted to cases where a new command won. Numeric ties can share an execution.",
            "",
            "| Input | Practice | Gain mm [95% interval] | New command won | Gain on new choices, mm | New choices helped |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for m, name in names.items():
        for k, p in r["bank"][m].items():
            x, lo, hi = p["paired_mm"]
            cond = (
                "—"
                if p["novel_only_gain_mm"] is None
                else f"{p['novel_only_gain_mm']:+.2f}"
            )
            frac = (
                "—"
                if p["novel_help_fraction"] is None
                else f"{p['novel_help_fraction']:.1%}"
            )
            out.append(
                f"| {name} | {k} | {x:+.2f} [{lo:+.2f}, {hi:+.2f}] | {p['novel_fraction']:.1%} | {cond} | {frac} |"
            )
    out.extend(
        [
            "",
            "## Placement by family and friction",
            "",
            "Twelve goals, 512 candidates. All entries are executed pose error in millimeters.",
            "",
            "| Input | Practice | Box | Cylinder | Triangle | Chamfered | Low friction | High friction |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m, name in names.items():
        for k in ("0", "2", "5"):
            p = r["placement"][m][k]["512"]
            v = [*p["by_family"].values(), *p["by_friction"]]
            out.append(
                "| "
                + name
                + " | "
                + k
                + " | "
                + " | ".join(f"{y:.2f}" for y in v)
                + " |"
            )
    (OUT / "TABLES.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    write()
