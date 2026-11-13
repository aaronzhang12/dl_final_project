"""Same-deadline, cross-repeat diagnostic; numeric eligibility is not visual success."""
import math


def analyze_speed_screen(rows, plan):
    cases = {(c['material'],c['variant'],c['repeat']):c for c in plan['cases']}
    records = {(r['material'],r['variant'],r['repeat']):r for r in rows}
    if len(records)!=len(rows) or records.keys()!=cases.keys() or any(not r['valid'] for r in rows):
        raise ValueError('Require the complete valid grid; never silently drop failed cells')
    reports = []
    for duration in sorted({c['duration'] for c in cases.values()}):
        selected = {key:r for key,r in records.items() if cases[key]['duration']==duration}
        materials = sorted({key[0] for key in selected})
        variants = sorted({key[1] for key in selected})
        if len(variants)!=2 or set(selected)!={(m,v,k) for m in materials for v in variants for k in (0,1)}:
            raise ValueError('Require both paths and repeats at each shared deadline')
        q = {key:r['metrics']['quality'] for key,r in selected.items()}
        if not all(math.isfinite(value) for value in q.values()):
            raise ValueError('Nonfinite quality')
        directions = []
        for choose,evaluate in ((0,1),(1,0)):
            shared = max(variants,key=lambda v:sum(q[m,v,choose] for m in materials))
            picks = {m:max(variants,key=lambda v:q[m,v,choose]) for m in materials}
            gains = {m:q[m,picks[m],evaluate]-q[m,shared,evaluate] for m in materials}
            directions.append(dict(selection_repeat=choose,evaluation_repeat=evaluate,
                                   shared=shared,picks=picks,gains=gains,mean_gain=sum(gains.values())/len(materials)))
        means = {m:{v:sum(q[m,v,k] for k in (0,1))/2 for v in variants} for m in materials}
        reports.append(dict(duration=duration,means=means,cross_repeat=directions,
                            numeric_eligible=duration<3 and all(d['mean_gain']>=.03 for d in directions)))
    return dict(deadlines=reports,visual_review_required=True,
                decision='Numeric eligibility alone is not a pass; inspect folds and component metrics.')
