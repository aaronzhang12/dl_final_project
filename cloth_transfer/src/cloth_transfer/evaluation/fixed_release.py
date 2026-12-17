from statistics import mean


def fit_fixed_releases(plan, runs):
    winners = {}
    scores = []
    for goal in plan["reference_releases"]:
        candidates = []
        for release in plan["groups"][0]["releases"]:
            errors = []
            misses = 0
            for start in plan["starts"]:
                reference = runs.outcome((plan["reference_bend"], start, goal))
                if not reference.on_rail:
                    raise ValueError("A reference demonstration missed the rail")
                for bend in plan["training_bends"]:
                    outcome = runs.outcome((bend, start, release))
                    errors.append(100 * outcome.error(reference))
                    misses += int(not outcome.on_rail)
            candidates.append((mean(errors), misses, release))
            scores.append(dict(goal=goal, release=release, mean_error_pp=mean(errors),
                               missed_hangs=misses, runs=len(errors)))
        winners[goal] = min(candidates)[2]
    return winners, scores
