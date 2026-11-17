"""Local CPU campaign runner: immutable plans, reservations, locks, no retries.

No Slurm submission and no access to existing cloth/liquid reservations.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from parcel_handoff.cli import ROOT, digest, episode, write

LIMITS = {'feasibility': 6, 'screen': 135, 'shared_challenge': 18,
          'development': 54, 'confirmation': 135}


def run(plan_path, output):
    plan_path=Path(plan_path); plan=json.loads(plan_path.read_text())
    stage=plan['stage']; cases=plan['cases']; cfg=plan['config']
    if stage not in LIMITS or not 1 <= len(cases) <= LIMITS[stage]:
        raise ValueError('Unrecognized stage or stage cap exceeded')
    if len({c['id'] for c in cases}) != len(cases): raise ValueError('Duplicate episode IDs')
    if any('/' in c['id'] or c['id'].startswith('.') for c in cases): raise ValueError('Unsafe ID')
    base=Path(output);base.mkdir(parents=True,exist_ok=True)
    registry_path=ROOT/'parcel_handoff/runs/campaign-registry.json'
    registry_path.parent.mkdir(parents=True,exist_ok=True)
    lock=registry_path.parent/'.campaign.lock'; fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        registry=json.loads(registry_path.read_text()) if registry_path.exists() else {}
        if registry.get('_closed'):raise ValueError('Pilot closed at scientific stop gate; no further submissions')
        registered=registry.get(stage)
        intent=dict(plan_hash=digest(plan),output=str(base.resolve()),attempts=len(cases))
        if registered is not None and registered!=intent:raise ValueError('Stage already reserved; resume its recorded plan/output')
        registry[stage]=intent;write(registry_path,registry)
        source={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (ROOT/'parcel_handoff').rglob('*.py') if 'tests' not in p.parts}
        source_hash=digest(source);lp=base/'ledger.json'
        ledger=json.loads(lp.read_text()) if lp.exists() else dict(stage=stage,plan=plan,plan_hash=digest(plan),
            source_hash=source_hash,source=source,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            max_attempts=len(cases),episodes=[],retries=0)
        if ledger['source_hash']!=source_hash or ledger['plan_hash']!=digest(plan):raise ValueError('Resume source/plan mismatch')
        for case in cases:
            previous=[e for e in ledger['episodes'] if e['id']==case['id']]
            if previous:
                entry=previous[0]
                if entry['state']!='complete':raise ValueError('Unresolved or failed attempt: no automatic retry')
                if hashlib.sha256((base/case['id']/'manifest.json').read_bytes()).hexdigest()!=entry['manifest_sha256']:
                    raise ValueError('Changed manifest')
                continue
            if len(ledger['episodes'])>=ledger['max_attempts']:raise ValueError('Budget exhausted')
            entry=dict(id=case['id'],state='reserved',case=case);ledger['episodes'].append(entry);write(lp,ledger)
            dest=base/case['id'];(dest/'rgb').mkdir(parents=True)
            try:
                resolved=dict(cfg,**case.get('config_override',{}))
                result=episode(resolved,case,dest)
                entry.update(state='complete',result=result,manifest_sha256=hashlib.sha256((dest/'manifest.json').read_bytes()).hexdigest())
                print(json.dumps(result),flush=True)
            except Exception as exc:entry.update(state='failed',error=repr(exc));raise
            finally:write(lp,ledger)
    finally:os.close(fd);lock.unlink()


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    run(a.plan,a.output)

if __name__=='__main__':main()
