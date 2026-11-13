"""Repeat transfer over a joint spatial-path/duration grid, without learned models."""
import math


def analyze_timing_grid(rows, plan):
    key = lambda r: (r['material'], r['variant'], r['repeat'])
    cases = {key(c): c for c in plan['cases']}
    records = {key(r): r for r in rows}
    if not cases or len(cases) != len(plan['cases']) or len(records) != len(rows) or records.keys() != cases.keys():
        raise ValueError('Require an exact, complete, nonduplicated planned grid')
    materials = sorted({k[0] for k in cases})
    variants = sorted({k[1] for k in cases})
    if set(cases) != {(m,v,r) for m in materials for v in variants for r in (0,1)}:
        raise ValueError('Require two repeats of every candidate for every material')
    q = {k:r['metrics']['quality'] for k,r in records.items()}
    if any(r['valid'] is not True for r in rows) or not all(math.isfinite(x) for x in q.values()):
        raise ValueError('Invalid or nonfinite trial; do not silently discard')
    reports = []
    for choose, evaluate in ((0,1),(1,0)):
        shared = max(variants, key=lambda v: sum(q[m,v,choose] for m in materials))
        picks = {m:max(variants, key=lambda v:q[m,v,choose]) for m in materials}
        gains = {m:q[m,picks[m],evaluate]-q[m,shared,evaluate] for m in materials}
        reports.append(dict(selection_repeat=choose, evaluation_repeat=evaluate, shared=shared,
                            picks=picks, gains=gains, mean_gain=sum(gains.values())/len(materials),
                            shared_mean_quality=sum(q[m,shared,evaluate] for m in materials)/len(materials),
                            selected_mean_quality=sum(q[m,picks[m],evaluate] for m in materials)/len(materials),
                            selected_durations={m:cases[m,picks[m],choose]['duration'] for m in materials}))
    return dict(cross_repeat=reports, numeric_eligible=all(r['mean_gain'] >= .03 for r in reports),
                visual_review_required=True, means={m:{v:sum(q[m,v,r] for r in (0,1))/2 for v in variants} for m in materials},
                interpretation='Calibration repeat transfer, not held-out-material or learned performance. Inspect component metrics and renders.')
