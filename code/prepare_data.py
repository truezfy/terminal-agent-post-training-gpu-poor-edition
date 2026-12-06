"""Build verl prompt parquet from the existing TermBench task files."""
import argparse
import os
from pathlib import Path

import pandas as pd
from termbench.env import build_prompt
from termbench.sandbox import Sandbox
from termbench.tasks import load_tasks


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task-root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for mode, splits in [('train', ['train', 'hard_train']), ('dev', ['test', 'hard_test'])]:
        rows = []
        for split in splits:
            for task in load_tasks(args.task_root / (split + '.jsonl')):
                with Sandbox() as sb:
                    result = sb.run(task.setup, timeout=30, check_policy=False)
                    if result.exit_code:
                        raise RuntimeError(f'setup failed: {task.id}: {result.stderr}')
                    listing = sb.snapshot()
                rows.append({'data_source': 'termbench', 'prompt': build_prompt(task.instruction, listing),
                             'extra_info': {'task_id': task.id, 'split': split},
                             'reward_model': {'style': 'rule', 'ground_truth': ''}})
        pd.DataFrame(rows).to_parquet(args.out / (mode + '.parquet'), index=False)
        print(mode, len(rows), flush=True)


if __name__ == '__main__':
    main()
