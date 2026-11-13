"""Build a reviewable RGB manifest from existing layfold results and matched probes."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from cloth_transfer.data.features import file_hash, cache_key
from cloth_transfer.data.learning import action_vector


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--screen', type=Path, required=True)
    p.add_argument('--probe-root', type=Path, required=True, help='Contains MATERIAL/lift and MATERIAL/pull')
    p.add_argument('--rgb-root', type=Path, required=True, help='Common ancestor of screen and probe-root')
    p.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1]/'configs/learning_comparison.json')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('Output exists')
    config = json.loads(a.config.read_text())
    rows = json.loads((a.screen/'summary.json').read_text())
    contexts, folds, protocols = [], [], {}
    def rgb(path, time, crop=None):
        result = dict(path=str(path.resolve().relative_to(a.rgb_root.resolve())),sha256=file_hash(path),time=time)
        if crop is not None:
            result['crop']=crop
        return result
    for split in ('train','validation'):
        for material in config[split+'_materials']:
            for repeat in (0,1):
                subset = [r for r in rows if r['material']==material and r['repeat']==repeat and r['variant'] in config['candidates']]
                if len(subset)!=len(config['candidates']) or {r['variant'] for r in subset}!=set(config['candidates']) or not all(r['valid'] for r in subset):
                    raise ValueError('Incomplete/invalid frozen grid')
                reference = next(r for r in subset if r['variant']==config['context_image_variant'])
                episode = a.screen/reference['episode']
                record = json.loads((episode/'manifest.json').read_text())
                frame = max((f for f in record['frames'] if f['time']<=record['task_start_time']),key=lambda f:f['time'])
                context = dict(material_id=material,context_id=str(repeat),split=split,
                               stiffness=record['task_config']['stiffness'], task_start_time=record['task_start_time'],
                               appearance_seed=100+repeat,image=rgb(episode/frame['path'],frame['time'],config['image_crop']),probes={})
                for n,probe in enumerate(('lift','pull')):
                    directory = a.probe_root/material/probe
                    manifest = json.loads((directory/'manifest.json').read_text())
                    stiffness = [manifest['settings'][k] for k in ('stretch_stiffness','bend_stiffness','shear_stiffness')]
                    if not manifest['valid'] or stiffness!=context['stiffness'] or manifest['probe']!=probe or manifest.get('model_input_policy')!='ordered_rgb_only_no_commands_or_metadata':
                        raise ValueError('Mismatched probe identity/input policy')
                    frames=manifest['frames']
                    if json.loads((directory/'model_frames.json').read_text())!={'rgb_frames':[f['path'] for f in frames]}:
                        raise ValueError('Model RGB allowlist mismatch')
                    protocol=cache_key([{k:v for k,v in c.items() if k not in ('step','time','action')} for c in manifest['commands']])
                    if protocols.setdefault(probe,protocol)!=protocol:
                        raise ValueError('Probe commands differ across materials')
                    context['probes'][probe]=dict(stiffness=stiffness,protocol_sha256=protocol,appearance_seed=200+repeat*2+n,
                        frames=[rgb(directory/f['path'],f['time']) for f in frames])
                contexts.append(context)
                for row in subset:
                    rec=json.loads((a.screen/row['episode']/'manifest.json').read_text())
                    case=rec['task_config']
                    if (case['hang_height']!=config['hang_height'] or case['stiffness']!=context['stiffness'] or
                            case['fold_duration']!=1.5 or case['arc']!=.08 or case['settle_seconds']!=1.5):
                        raise ValueError('Nonmatching setup/protocol')
                    folds.append(dict(episode_id=row['episode'],material_id=material,context_id=str(repeat),
                                      candidate_id=row['variant'],action=action_vector(case),quality=row['metrics']['quality']))
    result=dict(schema_version=1,status='draft_requires_review',purpose=config['purpose'],
                probe_protocol_sha256=protocols,contexts=contexts,folds=folds)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print('Draft written. Inspect source records/crops, then explicitly mark reviewed before caching.')


if __name__=='__main__':
    main()
