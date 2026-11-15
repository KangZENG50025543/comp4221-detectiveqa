"""Opt-in frozen API runner; stdout contains aggregate metadata only."""
import argparse
import json
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from answer_api import run_api

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--phase', choices=['smoke','development'], default='smoke')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.execute and not os.environ.get('DEEPSEEK_API_KEY'):
        print(json.dumps({'status':'stopped','reason':'missing_deepseek_api_key'}))
        return 1
    try:
        result = run_api(ROOT,args.run_name,args.phase,args.execute)
    except (ValueError, OSError, KeyError, TypeError):
        print(json.dumps({'status':'stopped','reason':'Validation, budget, lock, credential, or attempt failure; inspect local audit files.'}))
        return 1
    print(json.dumps({'status':'completed' if args.execute else 'validated_dry_run',**result}))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
