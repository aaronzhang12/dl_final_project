"""Bounded liquid pilot coordinator; preserves cloth locks and intent reconciliation."""
import argparse,json,re,shlex,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'cloth_transfer/src'))
from cloth_transfer import orchestration as op
BASE=ROOT/'liquid_pouring/runs';LEDGER=BASE/'ledger.json'
def clean():
 lines=op.git('status','--porcelain').splitlines()
 if any(line!='?? PROJECT_DIRECTION_UPDATE.md' for line in lines):raise ValueError('Commit reviewed code first; only preexisting advisor note may be untracked')
def audit(entry,dest):
 lock=json.loads((ROOT/'cloth_transfer/containers/softgym.lock.json').read_text())
 assert (dest/'checkout.txt').read_text().strip()==entry['commit']
 assert not (dest/'working-tree.patch').read_text().strip()
 assert (dest/'container.sha256').read_text().split()[0]==lock['verified_sif_sha256']
 assert json.loads((dest/'screen/plan.json').read_text())==entry['plan']
 rows=json.loads((dest/'screen/summary.json').read_text());assert len(rows)==entry['episodes']
 binary=None;starts={}
 for row,case in zip(rows,entry['plan']['cases']):
  assert all(row[k]==v for k,v in case.items());assert row['exit_code']==0
  record=json.loads((dest/'screen'/row['episode']/'manifest.json').read_text());assert record['valid'] and record['reset_error']<=1e-6
  assert record['source']['commit']==lock['commit']
  current=record['source']['pyflex_binary_sha256'];assert binary in (None,current);binary=current
  key=(case['viscosity'],case['repeat']);assert starts.get(key,record['start_sha256'])==record['start_sha256'];starts[key]=record['start_sha256']
  assert all(sum(t['counts'])==1152 for t in record['trace'])
  assert all((dest/'screen'/row['episode']/f['path']).is_file() for f in record['frames']+record.get('diagnostic_frames',[]))
  if entry['plan'].get('start_hashes'):
   assert record['start_sha256']==entry['plan']['start_hashes']['start-v{}-r0.npz'.format(case['viscosity'])]
   assert len(record['diagnostic_frames'])==len(record['frames'])
def main():
 p=argparse.ArgumentParser();p.add_argument('operation',choices=['init','submit','status','collect','review','stop','approve-continuation']);p.add_argument('--plan');p.add_argument('--evidence');p.add_argument('--retry-of');a=p.parse_args()
 with op.exclusive(ROOT/'cloth_transfer/runs/campaigns/.lock'):
  BASE.mkdir(exist_ok=True)
  if a.operation=='init':
   clean()
   if LEDGER.exists():raise ValueError('Ledger exists; resume')
   op.atomic_json(LEDGER,dict(id='liquid-pilot-v1',host='oscar',approved_by='Aaron: 2026-11-15 liquid pilot and autonomous diagnosed retries',budget=dict(jobs=8,episodes=96,minutes_per_job=20,memory_gib=32,gpus=1,cpus=4,retries=2),batches=[]));return
  ledger=json.loads(LEDGER.read_text());remote=op.Remote(ledger['host'])
  try:
   if a.operation=='submit':
    if ledger.get('continuation_closed') or (ledger.get('closed') and not ledger.get('continuation')):raise ValueError('Pilot closed at feasibility gate; new science requires a separately authorized plan')
    clean();planpath=Path(a.plan);relative=planpath.as_posix()
    if not re.fullmatch(r'liquid_pouring/configs/[a-z0-9_-]+\.json',relative):raise ValueError('Plan must be versioned')
    plan=json.loads((ROOT/relative).read_text());entries=ledger['batches'];n=len(plan['cases'])
    if ledger.get('continuation'):
     approved=ledger['continuation']
     if relative!=approved['plan_path'] or op.digest(plan)!=approved['plan_hash'] or len(entries)>=approved['first_entry']+2:raise ValueError('Continuation limited to one frozen six-episode batch plus one diagnosed retry')
    if not 1<=n<=36 or len(entries)>=8 or sum(e['episodes'] for e in entries)+n>96:raise ValueError('Budget exceeded')
    if entries and entries[-1]['state'] not in ('COLLECTED','REVIEW_REQUIRED'):raise ValueError('Resume existing submission')
    if a.retry_of:
     if not a.evidence or entries[-1]['token']!=a.retry_of or entries[-1]['state']!='REVIEW_REQUIRED' or sum(bool(e.get('retry_of')) for e in entries)>=2:raise ValueError('Diagnosed bounded failure required')
     if entries[-1]['plan_hash']!=op.digest(plan):raise ValueError('Retry must preserve scientific plan')
    else:
     if entries and not entries[-1].get('reviewed'):raise ValueError('Visual review required')
     if entries and entries[-1]['state']=='REVIEW_REQUIRED' and not plan['stage'].startswith('smoke'):raise ValueError('Must resolve smoke before scoring')
     if any(e['plan_hash']==op.digest(plan) for e in entries):raise ValueError('Duplicate plan; resume')
    if not a.evidence:raise ValueError('Rationale required')
    remote.run('test -z "$(git -C "$HOME/projects/dl_final_project" status --porcelain)"\ncommand -v sbatch\ncommand -v apptainer\ntest -x "$HOME/envs/cloth-transfer-sim/bin/python"')
    entry=dict(token='cloth-liquid-v1-{}'.format(len(entries)),kind='liquid',commit=op.git('rev-parse','HEAD'),plan_path=relative,plan=plan,plan_hash=op.digest(plan),episodes=n,reserved_gpu_minutes=20,memory_gib=32,created_at=op.timestamp(),state='SUBMISSION_UNKNOWN',rationale=a.evidence,retry_of=a.retry_of)
    entries.append(entry);op.atomic_json(LEDGER,ledger)
    # Reuse the reviewed remote lock, immutable worktree and intent transaction.
    script=op.submission_script(ledger,entry).replace('00:10:00','00:20:00').replace('$CLOTH_PROJECT_ROOT/scripts/oscar_material_screen.sbatch','$CLOTH_PROJECT_ROOT/../liquid_pouring/scripts/oscar.sbatch')
    output=remote.run(script);job=output.splitlines()[-1]
    if not job.isdigit():raise ValueError('Ambiguous submission; reconcile')
    entry.update(job_id=job,state='SUBMITTED');print(job)
   elif a.operation=='status':
    entry=ledger['batches'][-1]
    previous=entry.get('last_poll_epoch',0)
    if time.time()-previous<60:print(entry);return
    if entry['state'] not in op.FINISHED:op.poll(remote,entry)
    entry['last_poll_epoch']=time.time();print(json.dumps(entry,indent=2))
   elif a.operation=='collect':
    entry=ledger['batches'][-1]
    if entry['state'] not in op.TERMINAL:raise ValueError('Confirm terminal state first')
    dest=BASE/('liquid-'+entry['job_id']);archive=BASE/(entry['token']+'.tar.gz')
    if not dest.exists():
     import subprocess
     with archive.open('wb') as f:
      result=subprocess.run(remote.command(),input=('set -e; tar -C "$HOME/scratch/cloth-transfer/runs" -czf - liquid-'+entry['job_id']).encode(),stdout=f,stderr=subprocess.PIPE,timeout=300)
     if result.returncode:raise RuntimeError(result.stderr.decode())
     op.safe_extract(archive,BASE)
    entry['slurm_state']=entry['state']
    try:
     assert entry['state']=='COMPLETED';audit(entry,dest);entry['state']='COLLECTED'
    except Exception as e:entry.update(state='REVIEW_REQUIRED',error=repr(e))
    print(entry['state'],dest)
   elif a.operation=='approve-continuation':
    clean()
    if not a.evidence or ledger.get('continuation') or not ledger.get('closed') or len(ledger['batches'])!=4:raise ValueError('Only the newly authorized duration check may reopen this pilot')
    relative='liquid_pouring/configs/hold_duration.json';plan=json.loads((ROOT/relative).read_text())
    expected=[dict(viscosity=v,repeat=0,kind='pour',hold=h) for v in (2,6,10) for h in (2,8)]
    if plan['cases']!=expected or plan['angle']!=80 or plan['ramp']!=1.5 or plan['settle']!=3 or plan['start_source_job']!='9146370':raise ValueError('Unexpected continuation science')
    ledger['continuation']=dict(approved_by='Aaron: okay let us keep going',evidence=a.evidence,at=op.timestamp(),first_entry=len(ledger['batches']),plan_path=relative,plan_hash=op.digest(plan),prior_close=ledger['closed'])
   elif a.operation=='stop':
    if not a.evidence or ledger['batches'][-1]['state'] not in ('COLLECTED','REVIEW_REQUIRED'):raise ValueError('Collect and review before closing')
    ledger['closed']=dict(at=op.timestamp(),decision='fix_feasibility',evidence=a.evidence)
    if ledger.get('continuation'):ledger['continuation_closed']=True
   elif a.operation=='review':
    entry=ledger['batches'][-1]
    if entry['state'] not in ('COLLECTED','REVIEW_REQUIRED') or not a.evidence:raise ValueError('Collected artifacts and actual render evidence required')
    if entry['state']=='REVIEW_REQUIRED' and not entry['plan']['stage'].startswith('smoke'):raise ValueError('Scored failures require diagnosed retry')
    entry.update(reviewed=True,review_evidence=a.evidence)
  finally:op.atomic_json(LEDGER,ledger)
if __name__=='__main__':main()
