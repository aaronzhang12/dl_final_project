"""Compare shared and material-specific path/duration choices across repeats."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cloth_transfer.analysis.timing_screen import analyze_timing_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen', type=Path, required=True)
    parser.add_argument('--endpoints', type=Path)
    args = parser.parse_args()
    rows, cases, sources = [], [], []
    for root in [args.screen] + ([args.endpoints] if args.endpoints else []):
        plan = json.loads((root / 'plan.json').read_text())
        source_rows = json.loads((root / 'summary.json').read_text())
        allowed = {2.0, 3.0} if root == args.endpoints else {2.2, 2.5, 2.8}
        selected = [c for c in plan['cases'] if c['duration'] in allowed]
        keys = {(c['material'], c['variant'], c['repeat']) for c in selected}
        cases.extend(selected)
        rows.extend(r for r in source_rows if (r['material'], r['variant'], r['repeat']) in keys)
        sources.append(dict(path=str(root), summary_sha256=hashlib.sha256((root/'summary.json').read_bytes()).hexdigest(),
                            plan_sha256=hashlib.sha256((root/'plan.json').read_bytes()).hexdigest()))
    report = analyze_timing_grid(rows, dict(cases=cases))
    report['sources'] = sources
    report['cross_campaign'] = args.endpoints is not None
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
