"""Illustrate median wins and losses from the prespecified opposite-load tray intervention."""

import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from bank import ART, DATA, GOALS, ACTIONS, FAMILIES, RATE, reset_seed, objects, run, p
from collect import VIEW, PROJ
from analyze import IDS, load


def font(size, bold=False):
    for pattern in [
        f'/System/Library/Fonts/Supplemental/Arial{" Bold" if bold else ""}.ttf',
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ]:
        try:
            return ImageFont.truetype(pattern, size)
        except OSError:
            pass
    return ImageFont.load_default()


def project(world):
    point = (
        np.array(PROJ).reshape(4, 4, order="F")
        @ np.array(VIEW).reshape(4, 4, order="F")
        @ np.r_[world, 1]
    )
    return np.array([1 + point[0] / point[3], 1 - point[1] / point[3]]) * 120


def tile(rgb):
    return Image.fromarray(np.asarray(rgb)).resize((240, 240), Image.Resampling.NEAREST)


def illustrate(label, view, idx, choices, poses, delta):
    i, b, r, t = map(int, idx)
    g = IDS[i]
    obj = objects(g)[b]
    goal = GOALS[t]
    correct = f"ordered-{view}_31"
    wrong = correct + "_wrong_load"
    kind = "pulse" if view == "tray" else "nudge"
    slot = 1 if view == "tray" else 0
    picks = [int(choices[k][idx]) for k in (correct, wrong)]
    assert picks[0] != picks[1]
    clips = []
    pushes = []
    scores = []
    from bank import score

    for j, (donor, a) in enumerate(zip([b, b ^ 1], picks)):
        clips.append(run(objects(g)[donor], reset_seed(g, r, kind), kind, 0, rate=RATE))
        seed = reset_seed(g, r, "task")
        frames, start, yaw = run(
            obj,
            seed,
            "parking",
            ACTIONS[a],
            rate=RATE,
            capture=True,
            capture_origin=True,
        )
        endpoint = run(obj, seed, "parking", ACTIONS[a], rate=RATE)
        np.testing.assert_allclose(endpoint, poses[i, b, r, a], atol=1e-12, rtol=0)
        with np.load(DATA / "test" / f"{g}.npz") as f:
            assert np.array_equal(clips[-1], f["clips"][2 * donor + r, slot])
        scores.append(score(obj, np.array([endpoint]))[t, 0, 0])
        dest = np.array(start) + np.r_[goal[:2] / 1000, 0]
        xy = project(dest)
        goal_heading = goal[2] + yaw
        end = project(
            dest + 0.027 * np.array([np.cos(goal_heading), np.sin(goal_heading), 0])
        )
        marked = []
        for photo in frames:
            scene = tile(photo).convert("RGB")
            m = ImageDraw.Draw(scene)
            px, py = xy
            m.ellipse((px - 4, py - 4, px + 4, py + 4), outline="#af237d", width=2)
            if obj[0] != 1:
                m.line([tuple(xy), tuple(end)], fill="#af237d", width=2)
            marked.append(scene)
        pushes.append(marked)
    np.testing.assert_allclose(scores[1] - scores[0], delta, atol=1e-8)
    imgs = []
    for phase in range(2):
        for frame in range(12):
            img = Image.new("RGB", (600, 398), "#faf9f6")
            draw = ImageDraw.Draw(img)
            draw.text(
                (16, 9),
                f"Matched {view} recording "
                + ("helps" if label == "gain" else "hurts"),
                font=font(23, True),
                fill="#1e3037",
            )
            direction = (
                f"{view.capitalize()} observations from opposite loads"
                if phase == 0
                else "Selected pushes on the same recipient and reset"
            )
            draw.text((16, 43), direction, font=font(17), fill="#1e3037")
            for j in range(2):
                x = 16 + j * 292
                draw.text(
                    (x, 73),
                    (f"Correct {view} clip", f"Exchanged {view} clip")[j],
                    font=font(15, True),
                    fill="#1e3037",
                )
                img.paste(
                    tile(clips[j][frame]) if phase == 0 else pushes[j][frame], (x, 97)
                )
                off, length, duration = ACTIONS[picks[j]]
                draw.text(
                    (x, 343),
                    f"Offset {off*1000:+.0f} mm  ·  {length*1000:.0f} mm in {duration:.2f} s",
                    font=font(13),
                    fill="#344a52",
                )
                draw.text(
                    (x, 367),
                    f"Executed pose error   {scores[j]:.1f} mm",
                    font=font(16, True),
                    fill="#202930",
                )
            imgs.append(img)
    imgs[0].save(
        ART / (("" if view == "tray" else "nudge-") + label + ".gif"),
        save_all=True,
        append_images=imgs[1:],
        duration=[130] * 11 + [950] + [130] * 11 + [1700],
        loop=0,
        optimize=False,
    )
    return dict(
        exterior=g,
        family=FAMILIES[g % 5],
        build=b,
        donor=b ^ 1,
        repeat=r,
        goal_id=t,
        target_mm_deg=[*goal[:2], np.rad2deg(goal[2])],
        matched_action=picks[0],
        exchanged_action=picks[1],
        matched_error_mm=scores[0],
        exchanged_error_mm=scores[1],
        difference_mm=float(delta),
    )


def main():
    vals, choices, pose, _ = load()
    p.connect(p.DIRECT)
    results = {}
    for view in ("tray", "nudge"):
        right = f"ordered-{view}_31"
        wrong = right + "_wrong_load"
        delta = vals[wrong][..., 0] - vals[right][..., 0]
        changed = choices[wrong] != choices[right]
        for sign, label in [(1, "gain"), (-1, "failure")]:
            key = f"{view}_{label}"
            mask = changed & (delta * sign > 0)
            if not mask.any():
                results[key] = None
                continue
            median = np.median(delta[mask])
            i = np.unravel_index(
                np.where(mask, abs(delta - median), np.inf).argmin(), delta.shape
            )
            results[key] = illustrate(label, view, i, choices, pose, delta[i])
            results[key].update(eligible=int(mask.sum()), group_median_mm=float(median))
    p.disconnect()
    (ART / "replays.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
