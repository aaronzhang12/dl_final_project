import json
from pathlib import Path
from statistics import mean

import argparse

parser = argparse.ArgumentParser(description='Descriptive repeated task-screen comparisons; no held-out claims.')
parser.add_argument('--directory', type=Path, required=True)
ROOT = parser.parse_args().directory
ledger = json.loads((ROOT / 'ledger.json').read_text())
rows = []
for entry in ledger['batches']:
    if entry['batch'].startswith('smoke'):
        continue
    path = ROOT / 'roots' / entry['token'] / 'screen/summary.json'
    if path.exists():
        rows.extend(json.loads(path.read_text()))

analysis = {}
for task in sorted({row['task'] for row in rows}):
    selected = [row for row in rows if row['task'] == task]
    failures = [row for row in selected if not row['valid']]
    materials = sorted({row['material'] for row in selected})
    variants = sorted({row['variant'] for row in selected})
    repeats = sorted({row['repeat'] for row in selected})
    cells = {(row['material'], row['variant'], row['repeat']): row for row in selected}
    result = {'count': len(selected), 'failures': failures, 'warnings': [row for row in selected if row.get('warnings')]}
    analysis[task] = result
    if failures or len(selected) != 32 or len(cells) != 32:
        print(task, 'INCOMPLETE', len(selected), len(failures), 'failures')
        continue
    means = {material: {variant: {key: mean(cells[material, variant, repeat]['metrics'][key] for repeat in repeats)
                                for key in cells[material, variant, repeats[0]]['metrics']}
                       for variant in variants} for material in materials}
    global_best = max(variants, key=lambda variant: mean(means[material][variant]['quality'] for material in materials))
    result.update(means=means, best_shared=global_best, per_material={})
    for material in materials:
        best = max(variants, key=lambda variant: means[material][variant]['quality'])
        winners = [max(variants, key=lambda variant: cells[material, variant, repeat]['metrics']['quality']) for repeat in repeats]
        variation = max(abs(cells[material, variant, 0]['metrics']['quality'] - cells[material, variant, 1]['metrics']['quality'])
                        for variant in (best, global_best))
        result['per_material'][material] = {'best': best, 'repeat_winners': winners,
            'gain': means[material][best]['quality'] - means[material][global_best]['quality'],
            'repeat_difference': variation}
    result['cross_repeat'] = []
    for source, target in ((0, 1), (1, 0)):
        shared = max(variants, key=lambda variant: mean(cells[material, variant, source]['metrics']['quality'] for material in materials))
        gains = {}
        for material in materials:
            best = max(variants, key=lambda variant: cells[material, variant, source]['metrics']['quality'])
            gains[material] = cells[material, best, target]['metrics']['quality'] - cells[material, shared, target]['metrics']['quality']
        result['cross_repeat'].append({'source_repeat': source, 'target_repeat': target, 'shared': shared, 'gains': gains})
    print('\n',task,'shared=',global_best,'warnings=',len(result['warnings']))
    for material, values in result['per_material'].items():
        print(material, values)
    for variant in variants:
        print(variant, ', '.join(material+': Q={quality:.4f} corner={corner_error:.4f} IoU={footprint_iou:.3f}'.format(**means[material][variant]) for material in materials))
(ROOT / 'findings.json').write_text(json.dumps(analysis, indent=2))
