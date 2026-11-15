"""Build an analysis-only view; retain failed and replacement runs unchanged."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    ledger = json.loads((campaign / 'ledger.json').read_text())
    old, new = ledger['batches'][1:]
    if new['batch'] != 'placement_completion' or new['state'] != 'COLLECTED':
        raise ValueError('Collect and audit the completion first')
    old_root = campaign / 'roots' / old['token'] / 'screen'
    new_root = campaign / 'roots' / new['token'] / 'screen'
    old_rows = json.loads((old_root / 'summary.json').read_text())
    new_rows = json.loads((new_root / 'summary.json').read_text())
    if len(old_rows) != 35 or len(new_rows) != 14 or old_rows[-1]['valid']:
        raise ValueError('Unexpected source results')
    combined = [(r, old_root, old['job_id']) for r in old_rows[:34]]
    combined += [(r, new_root, new['job_id']) for r in new_rows]
    if len(combined) != len(old['plan']['cases']):
        raise ValueError('Incomplete matrix')
    for (r, root, job), case in zip(combined, old['plan']['cases']):
        if not r['valid'] or any(r[k] != case[k] for k in ('material','variant','repeat','task')):
            raise ValueError('Missing or mismatched case')
    output = campaign / 'combined-screen'
    output.mkdir(exist_ok=False)
    for r, root, job in combined:
        (output / r['episode']).symlink_to(root / r['episode'], target_is_directory=True)
    rows = [dict(r, source_job=job) for r, root, job in combined]
    (output / 'summary.json').write_text(json.dumps(rows, indent=2))
    (output / 'provenance.json').write_text(json.dumps(dict(
        note='Analysis-only merged view, not a single successful Slurm job.',
        original_failed_job=old['job_id'], completion_job=new['job_id'],
        original_commit=old['commit'], completion_commit=new['commit'],
        original_failed_episode=old_rows[-1]), indent=2))
    print(output)


if __name__ == '__main__':
    main()
