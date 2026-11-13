"""Approved learning-v1: eight probes (10m), then learning (20m), no retries."""
import argparse
import json
import re
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cloth_transfer import orchestration as ops
CAMPAIGN='learning-v1'


def reserve(ledger, stage):
    entries=ledger['batches']
    repaired = bool(ledger.get('repair_approval'))
    order = ('probes','learning','learning') if repaired else ('probes','learning')
    if len(entries)>=len(order) or stage!=order[len(entries)]:
        raise ValueError('Exactly one probe job then one learning job; no retries')
    if stage=='learning' and (entries[0]['state']!='COLLECTED' or not entries[0].get('reviewed')):
        raise ValueError('Collect and visually review probes before learning')
    if ledger['budget']!={'jobs':3 if repaired else 2,'minutes':[10,20,20] if repaired else [10,20],'episodes':8,'memory_gib':32,'gpus_per_job':1}:
        raise ValueError('Budget differs from approval')
    plan_path='cloth_transfer/configs/'+('learning_probes.json' if stage=='probes' else 'learning_comparison.json')
    plan=json.loads((ROOT.parent/plan_path).read_text())
    entry=dict(token='cloth-l-learning-v1-'+str(len(entries)),kind='learning_comparison',stage=stage,
               commit=ledger['approved_code'],plan=plan,plan_path=plan_path,plan_hash=ops.digest(plan),
               episodes=8 if stage=='probes' else 0,reserved_gpu_minutes=10 if stage=='probes' else 20,
               memory_gib=32,state='SUBMISSION_UNKNOWN',created_at=ops.timestamp())
    if stage=='learning':
        entry['probe_job']=entries[0]['job_id']
    if repaired and len(entries)==2:
        entry['retry_of']=ledger['repair_approval']['failed_job']
    entries.append(entry)
    return entry


def approve_repair(ledger, approved_by, evidence, revision):
    entries=ledger['batches']
    if ledger.get('repair_approval') or not approved_by or not evidence or len(entries)!=2:
        raise ValueError('One explicit repair approval after the original two attempts only')
    if entries[1].get('job_id')!='9017010' or entries[1]['state']!='REVIEW_REQUIRED' or entries[1].get('slurm_state')!='FAILED':
        raise ValueError('Approval is specific to failed learning job 9017010')
    if entries[0]['state']!='COLLECTED' or not entries[0].get('reviewed'):
        raise ValueError('Preserve reviewed source probes')
    ledger['repair_approval']=dict(approved_by=approved_by,evidence=evidence,at=ops.timestamp(),
                                  failed_job='9017010',old_commit=ledger['approved_code'],new_commit=revision,
                                  original_budget=dict(ledger['budget']),additional_minutes=20)
    ledger['approved_code']=revision
    ledger['budget']=dict(jobs=3,minutes=[10,20,20],episodes=8,memory_gib=32,gpus_per_job=1)


def collect(remote, directory, entry):
    destination=directory/entry['token']
    if not destination.exists():
        stage=directory/(entry['token']+'.partial')
        stage.mkdir(exist_ok=True)
        archive=stage/'download.tar.gz'
        remote.download(entry['job_id'],archive,prefix='learning')
        ops.safe_extract(archive,stage)
        (stage/('learning-'+entry['job_id'])).rename(destination)
    entry['slurm_state']=entry['state']
    try:
        if entry['slurm_state']!='COMPLETED':
            raise ValueError('Allocation did not complete; no automatic retry')
        if entry['stage']=='probes':
            errors=ops.audit_artifacts(destination,entry)
            if errors:
                raise ValueError('; '.join(errors))
        else:
            if (destination/'checkout.txt').read_text().strip()!=entry['commit'] or (destination/'working-tree.patch').read_text().strip():
                raise ValueError('Source provenance mismatch')
            summary=json.loads((destination/'comparison.json').read_text())
            if not summary['completed'] or {(r['method'],r['seed']) for r in summary['runs']}!={(m,s) for m in ('image_only','pooled_video','probe_gru') for s in (0,1)}:
                raise ValueError('Learning payload incomplete')
            import hashlib
            def digest_file(path):
                return hashlib.sha256(path.read_bytes()).hexdigest()
            if summary['lock']!=json.loads((ROOT/'containers/learning.lock.json').read_text()) or summary['cache_index_sha256']!=digest_file(destination/'cache/fold-index.json') or summary['dataset_sha256']!=digest_file(destination/'dataset.json'):
                raise ValueError('Learning provenance mismatch')
            for result in summary['runs']:
                if result['status']=='trained':
                    checkpoint=destination/(result['method']+'-'+str(result['seed']))/'predictor.pt'
                    if digest_file(checkpoint)!=result['checkpoint_sha256']:
                        raise ValueError('Checkpoint hash mismatch')
                elif result['status']!='skipped_collapsed_encoder' or result['method']!='probe_gru':
                    raise ValueError('Unexpected training outcome')
        entry.update(state='COLLECTED',artifacts=destination.name)
    except (ValueError,OSError,KeyError) as error:
        entry.update(state='REVIEW_REQUIRED',error=str(error))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('init','submit','resume','status','review','approve-repair'))
    parser.add_argument('--stage',choices=('probes','learning'))
    parser.add_argument('--approved-by')
    parser.add_argument('--evidence')
    args=parser.parse_args()
    directory=ROOT/'runs/campaigns'/CAMPAIGN
    path=directory/'ledger.json'
    with ops.exclusive(ROOT/'runs/campaigns/.lock'):
        if args.operation=='init':
            if path.exists() or not args.approved_by or ops.git('status','--porcelain'):
                raise ValueError('Fresh ledger, human approval and clean commit required')
            ledger=dict(id=CAMPAIGN,host='oscar-login009',approved_by=args.approved_by,
                        approved_code=ops.git('rev-parse','HEAD'),batches=[],
                        budget=dict(jobs=2,minutes=[10,20],episodes=8,memory_gib=32,gpus_per_job=1))
            directory.mkdir(parents=True,exist_ok=True)
            ops.atomic_json(path,ledger)
            return
        ledger=json.loads(path.read_text())
        remote=ops.Remote(ledger['host'])
        try:
            if args.operation=='approve-repair':
                if ops.git('status','--porcelain'):
                    raise ValueError('Commit reviewed repair first')
                revision=ops.git('rev-parse','HEAD')
                for filename in ('learning_comparison.json','learning_probes.json'):
                    name='cloth_transfer/configs/'+filename
                    if ops.git('show',ledger['approved_code']+':'+name)!=ops.git('show',revision+':'+name):
                        raise ValueError('Repair may not alter the experiment plan')
                approve_repair(ledger,args.approved_by,args.evidence,revision)
            elif args.operation=='submit':
                if ops.git('rev-parse','HEAD')!=ledger['approved_code']:
                    raise ValueError('Frozen executable commit changed')
                ops.preflight(ledger,remote)
                if args.stage=='learning':
                    remote.run('''
module load python/3.11.11-5e66
test -x "$HOME/envs/cloth-transfer-learn-py311/bin/python"
test -f "$HOME/scratch/cloth-transfer/learning-v1/dinov2_vits14.pth"
cd "$HOME/scratch/cloth-transfer/learning-v1/dinov2"
XFORMERS_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 "$HOME/envs/cloth-transfer-learn-py311/bin/python" -c 'from dinov2.models.vision_transformer import DinoVisionTransformer; print(DinoVisionTransformer.__name__)'
''')
                entry=reserve(ledger,args.stage)
                ops.atomic_json(path,ledger)
                response=remote.run(ops.submission_script(ledger,entry))
                job=response.splitlines()[-1] if response else ''
                if not re.fullmatch(r'\d+',job):
                    raise ValueError('Ambiguous submission: resume, never resubmit')
                entry.update(job_id=job,state='SUBMITTED')
                print('Submitted '+args.stage+' job '+job,flush=True)
            elif args.operation=='review':
                entry=ledger['batches'][-1]
                if entry['state']!='COLLECTED' or not args.evidence:
                    raise ValueError('Collected artifacts and rendered review evidence required')
                entry['reviewed']=dict(at=ops.timestamp(),evidence=args.evidence)
            else:
                while True:
                    for entry in ledger['batches']:
                        if entry['state'] in ('COLLECTED','REVIEW_REQUIRED'):
                            continue
                        ops.poll(remote,entry)
                        if args.operation=='resume' and entry['state'] in ops.TERMINAL:
                            collect(remote,directory,entry)
                    ops.atomic_json(path,ledger)
                    print([(e.get('job_id'),e['state']) for e in ledger['batches']],flush=True)
                    if args.operation=='status' or all(e['state'] in ('COLLECTED','REVIEW_REQUIRED','SUBMISSION_UNKNOWN') for e in ledger['batches']):
                        break
                    time.sleep(60)
        finally:
            ops.atomic_json(path,ledger)

if __name__=='__main__':
    main()
