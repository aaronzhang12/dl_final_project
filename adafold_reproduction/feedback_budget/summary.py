"""Compare controllers on identical on-policy training folds and summarize development results."""
import json
import statistics
import time
import torch
import torch.nn.functional as F
from learn import OUT, SOURCE, Trials, Policy, atomic_json

DISPLAY = {
    "shared": "Original single path from the earlier pilot",
    "source_best": "One of nine paths chosen on training cloths",
    "oracle": "Try all nine paths on each evaluation cloth and report the best measured result",
    "scorer-video0-apex0": "Choose the whole path from the opening observation",
    "scorer-video1-apex0": "Choose the whole path with a video of the edge lift as well",
    "q-video1-apex0": "Choose twice, with the video available but no new observation at the highest point",
    "q-video1-apex1": "Choose twice, with the video and a new observation at the highest point",
    "q-video0-apex1": "Choose twice, with a new observation at the highest point and no edge-lift video",
}

def matched_scorer(data,rows):
    ids=torch.tensor([SOURCE.index(tuple(r['cloth'])) for r in rows])
    actual_x=torch.tensor([r["start"] for r in rows],dtype=torch.float32)
    act=torch.tensor([r['first']*3+r['last'] for r in rows])
    reward=torch.tensor([r['iou'] for r in rows],dtype=torch.float32)
    torch.manual_seed(2470)
    model=Policy('scorer')
    opt=torch.optim.Adam(model.parameters(),lr=.002)
    begin=time.perf_counter()
    for _ in range(160):
        scores=model.initial(model.encode(data.v[:len(SOURCE)])[ids],actual_x)
        loss=F.mse_loss(scores[torch.arange(len(rows)),act],reward)
        opt.zero_grad();loss.backward();opt.step()
    elapsed=time.perf_counter()-begin
    return dict(rows=data.evaluate(model.eval()),fit_seconds=elapsed,
                unique_queries=len({(tuple(r['cloth']),r['first'],r['last']) for r in rows}))

def mean(rows):
    return statistics.mean(r['iou'] for r in rows)

def main():
    torch.set_num_threads(1)
    data=Trials()
    p=json.loads((OUT/'pilot.json').read_text())
    source_rows=json.loads((OUT/'online-rollouts.json').read_text())
    assert len(source_rows)==128 and set(tuple(r['cloth']) for r in source_rows)==set(SOURCE)
    extra={k:matched_scorer(data,source_rows[:k]) for k in (32,64,128)}
    atomic_json(OUT/'matched-scorer.json',extra)
    table=['# Four-cloth development pilot','',
           'We folded four development cloths and measured overlap after release. Overlap is the area covered by both halves divided by the area covered by either half. Higher is better. Each movement was executed in simulation. The models learning from existing measurements used the same 144 training folds, and their results average three independent training runs.','',
           '| Controller | Mean overlap after settling |','|---|---:|']
    for name,rows in p['fixed'].items():
        table.append(f'| {DISPLAY[name]} | {mean(rows):.4f} |')
    for name,fits in p['offline'].items():
        table.append(f'| {DISPLAY[name]} | {statistics.mean(mean(s["rows"]) for s in fits):.4f} |')
    table+=['','| Source folds | Unique cloth/action combinations | Online actor | Scorer on the same folds |',
               '|---:|---:|---:|---:|']
    for n,fit in extra.items():
        table.append(f'| {n} | {fit["unique_queries"]} | {mean(p["online"]["curve"][str(n)]):.4f} | {mean(fit["rows"]):.4f} |')
    table+=['','One model learned from the overlap measured after each new practice fold. A second model learned to score whole paths using the same observations and outcomes. We trained the first model once. It could look at the cloth again at the highest point, but the second model had to choose its entire path at the start. The table above also compares models trained on previously recorded folds, with and without that additional observation.',
             '',f'Collecting the branch table took {p["bank"]["wall_seconds"]/60:.1f} wall-clock minutes for both source and validation with 32 CPU cores reserved. The 128 online folds and policy updates took {p["online"]["wall_seconds"]/60:.1f} minutes with 16 CPU cores reserved. Decision times in the JSON start from cached DINOv2 features and precomputed geometry descriptors. A full deployment comparison also needs sensing, probe/reset time and comparable hardware.']
    replay=json.loads((OUT/"validation-replay.json").read_text())["rows"]
    errors=[abs(r["live_iou"]-r["bank_iou"]) for r in replay]
    table+=["",f"Replaying all 36 validation paths on the online training node gave mean absolute IoU difference {statistics.mean(errors):.4f} (maximum {max(errors):.4f}). All policy comparisons above use the original common validation bank. The first learning allocation stopped before its first optimizer update when a source replay differed. It consumed 16 attempted source folds; they are outside the 128-update-data budget and count toward total experiment cost."]
    (OUT/'REVIEW.md').write_text('\n'.join(table)+'\n')
    print('\n'.join(table),flush=True)

if __name__=='__main__':
    main()
