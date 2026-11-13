"""Analyze a collected speed screen separately at each motion deadline."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cloth_transfer.analysis.speed_screen import analyze_speed_screen

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(analyze_speed_screen(json.loads((args.screen/'summary.json').read_text()),
                                         json.loads((args.screen/'plan.json').read_text())),indent=2))
