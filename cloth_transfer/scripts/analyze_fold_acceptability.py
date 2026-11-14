"""Offline outward-low acceptance sensitivity; never submits jobs or changes labels."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cloth_transfer.analysis.acceptability import fold_diagnostics, failures, transfer, LIMITS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign-root',type=Path,default=Path('cloth_transfer/runs/campaigns'))
    parser.add_argument('--output',type=Path,default=Path('cloth_transfer/runs/acceptability-review'))
    args=parser.parse_args();rows=[];sources=[]
    for campaign in ('layfold-speed-v1','layfold-timing-v1'):
        screen=args.campaign_root/campaign/'roots'/('cloth-t-'+campaign+'-0')/'screen'
        sources.append(dict(campaign=campaign,summary_sha256=hashlib.sha256((screen/'summary.json').read_bytes()).hexdigest()))
        for row in json.loads((screen/'summary.json').read_text()):
            if not row['variant'].startswith('retreat_low_fixed_t'): continue
            if not row['valid']: raise ValueError('Invalid record cannot be dropped')
            ep=screen/row['episode'];manifest=json.loads((ep/'manifest.json').read_text())
            g=np.load(ep/'geometry.npz');metrics=fold_diagnostics(g['canonical'],g['final'])
            if not np.isclose(metrics['pair_mean']*metrics['width'],row['metrics']['pair_error'],atol=1e-7):
                raise ValueError('Particle pairing does not reproduce recorded metric')
            metrics.update(footprint_iou=row['metrics']['footprint_iou'],target_coverage=row['metrics']['target_coverage'],
                           final_rms_speed=row['metrics']['final_rms_speed'])
            if not all(np.isfinite(v) for v in metrics.values()):
                raise ValueError('Nonfinite diagnostic')
            trace=manifest['metric_trace'][-7:]
            metrics['late_quality_range']=max(t['quality'] for t in trace)-min(t['quality'] for t in trace)
            rows.append(dict(campaign=campaign,material=row['material'],duration=manifest['task_config']['duration'],
                             repeat=row['repeat'],metrics=metrics,final_frame=str(ep/manifest['frames'][-1]['path']),
                             geometry_sha256=hashlib.sha256((ep/'geometry.npz').read_bytes()).hexdigest()))
    profiles={name:{k:v[i] for k,v in LIMITS.items()} for i,name in enumerate(('strict','moderate','lenient'))}
    scopes={'same_job':[r for r in rows if r['campaign']=='layfold-timing-v1'],'all_durations':rows}
    report=dict(note='Post-hoc sensitivity, not validated acceptance labels. Geometry diagnostics only. Same-job results primary; pooled GPUs differ.',
                sources=sources,profiles=profiles,rows=rows,scopes={})
    text=['# Fold acceptance sensitivity (existing data only)','',report['note'],'',
          'All distance tolerances are fractions of full canonical cloth width, not folded width. Every gate must pass. No labels or thresholds have been frozen for fresh data.','',
          '| Profile | Pair mean | Open-edge p95 | Stationary mean | Worst corner | Raised extent p95–p5 | Min IoU |',
          '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for n,t in profiles.items():text.append('| '+n+' | '+' | '.join(f'{v:.2f}' for v in t.values())+' |')
    for name,rr in scopes.items():
        result={};text+=['',f'## {name}','','Cells show passed repeats / 2.','',
                                      '| Profile / material | '+' | '.join(str(d)+'s' for d in sorted({r['duration'] for r in rr}))+' |',
                                      '| --- | '+' | '.join('---:' for _ in {r['duration'] for r in rr})+' |']
        for n,t in profiles.items():
            result[n]=dict(transfer=[transfer(rr,t,c) for c in (0,1)],
                           failures=[dict(material=r['material'],duration=r['duration'],repeat=r['repeat'],gates=failures(r['metrics'],t)) for r in rr])
            for m in sorted({r['material'] for r in rr}):
                counts=[sum(not failures(r['metrics'],t) for r in rr if r['material']==m and r['duration']==d) for d in sorted({r['duration'] for r in rr})]
                text.append('| '+n+' / '+m+' | '+' | '.join(str(c)+'/2' for c in counts)+' |')
        sensitivity=[]
        for values in itertools.product(*LIMITS.values()):
            t=dict(zip(LIMITS,values));tr=[transfer(rr,t,c) for c in (0,1)]
            savings=[r['all_material_saving'] for r in tr]
            sensitivity.append(dict(limits=t,shared_all_both=all(r['shared_pass_count']==4 for r in tr),
                adaptive_all_both=all(r['selected_pass_count']==4 for r in tr),
                savings=savings,positive_safe_saving=all(x is not None and x>1e-9 for x in savings)))
        result['alignment_only'] = {n:[transfer(rr,{k:v for k,v in t.items() if k!='raised_extent'},c)
                                          for c in (0,1)] for n,t in profiles.items()}
        result['sensitivity']=sensitivity
        counts={k:sum(r[k] for r in sensitivity) for k in ('shared_all_both','adaptive_all_both','positive_safe_saving')}
        result['sensitivity_counts']=counts
        text+=['',f'Across {len(sensitivity)} tolerance combinations: '+json.dumps(counts)+'. These counts depend on this arbitrary sensitivity grid, not probabilities.','']
        for n in profiles:
            text.append(n+': '+json.dumps(result[n]['transfer']))
        report['scopes'][name]=result
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'analysis.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    (args.output/'tables.md').write_text('\n'.join(text)+'\n')
    print('\n'.join(text))

if __name__=='__main__':main()
