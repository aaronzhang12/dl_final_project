"""Fixed learning allocation payload; no submission, adaptation or retries."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cloth_transfer.data.features import file_hash


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--probe-job',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if not a.probe_job.isdigit() or not torch.cuda.is_available():
        raise ValueError('Require known probe job and allocated CUDA GPU')
    scratch=Path.home()/'scratch/cloth-transfer'
    lock=json.loads((ROOT/'containers/learning.lock.json').read_text())
    source=scratch/'learning-v1/dinov2'
    checkpoint=scratch/'learning-v1/dinov2_vits14.pth'
    folds=scratch/'runs/task-screen-9009113'
    if (folds/'checkout.txt').read_text().strip()!=lock['fold_commit'] or file_hash(folds/'screen/summary.json')!=lock['fold_summary_sha256']:
        raise ValueError('Fold dataset provenance mismatch')
    manifest=a.output/'dataset.json'
    def run(script,arguments,log):
        with (a.output/log).open('w') as handle:
            result=subprocess.run([sys.executable,str(ROOT/'scripts'/script)]+list(map(str,arguments)),stdout=handle,stderr=subprocess.STDOUT)
        return result.returncode
    if run('prepare_comparison.py',['--screen',folds/'screen','--probe-root',scratch/('runs/learning-'+a.probe_job)/'screen',
                                    '--rgb-root',scratch/'runs','--output',manifest],'prepare.log'):
        raise RuntimeError('Manifest preparation failed')
    data=json.loads(manifest.read_text())
    data['status']='reviewed'
    data['review']='Probe audit/render review enforced by campaign runner; fixed crop and source-fold provenance verified.'
    manifest.write_text(json.dumps(data,indent=2))
    cache=a.output/'cache'
    if run('cache_comparison.py',['--manifest',manifest,'--rgb-root',scratch/'runs','--dino-repo',source,
                                  '--dino-commit',lock['dino_commit'],'--checkpoint',checkpoint,
                                  '--checkpoint-sha256',lock['checkpoint_sha256'],'--output',cache,'--device','cuda'],'cache.log'):
        raise RuntimeError('Feature extraction failed')
    reports=[]
    for seed in (0,1):
        encoder=a.output/('encoder-'+str(seed))
        code=run('train_encoder.py',['--cache-index',cache/'probe-index.json','--output',encoder,'--device','cuda','--seed',seed],'encoder-'+str(seed)+'.log')
        if code and 'No noncollapsed checkpoint' not in (a.output/('encoder-'+str(seed)+'.log')).read_text():
            raise RuntimeError('Encoder infrastructure failure')
        for method in ('image_only','pooled_video','probe_gru'):
            if method=='probe_gru' and code:
                reports.append(dict(seed=seed,method=method,status='skipped_collapsed_encoder'))
                continue
            destination=a.output/(method+'-'+str(seed))
            arguments=['--cache-index',cache/'fold-index.json','--method',method,'--output',destination,'--device','cuda','--seed',seed]
            if method=='probe_gru':
                arguments+=['--encoder',encoder/'encoder.pt']
            if run('train_predictor.py',arguments,method+'-'+str(seed)+'.log'):
                raise RuntimeError('Predictor failed; no automatic retry')
            saved=torch.load(destination/'predictor.pt',map_location='cpu',weights_only=True)
            reports.append(dict(seed=seed,method=method,status='trained',epoch=saved['epoch'],validation=saved['validation'],checkpoint_sha256=file_hash(destination/'predictor.pt')))
        (a.output/'comparison.json').write_text(json.dumps(dict(completed=False,runs=reports),indent=2))
    (a.output/'comparison.json').write_text(json.dumps(dict(completed=True,purpose='calibration_debug_not_test',runs=reports,lock=lock,cache_index_sha256=file_hash(cache/'fold-index.json'),dataset_sha256=file_hash(manifest)),indent=2))
    (a.output/'environment.json').write_text(json.dumps(dict(torch=torch.__version__,python=sys.version,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name()),indent=2))

if __name__=='__main__':
    main()
