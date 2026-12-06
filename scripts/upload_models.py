"""Publish the seven exported checkpoints to subfolders in one HF model repo.

Log in using `hf auth login` or provide HF_TOKEN outside this script. The
source directory is read-only; output paths like export_complete are excluded.
"""
import argparse
import tempfile
from pathlib import Path
from huggingface_hub import HfApi

METHODS = ['sft_verl_2gpu_v1', 'grpo_2gpu_v1', 'dr_grpo_2gpu_v1',
           'dapo_2gpu_v1', 'opd_2gpu_v1', 'self_distill_2gpu_v1',
           'opd_then_dapo_2gpu_v1']
ALLOW = ['*.safetensors','config.json','generation_config.json','tokenizer*.json',
         'chat_template.jinja','*processor_config.json','vocab.json','merges.txt']

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models-root', required=True, type=Path)
    p.add_argument('--repo-id', required=True, help='namespace/repo-name')
    p.add_argument('--private', action='store_true')
    args = p.parse_args()
    for name in METHODS:
        path = args.models_root / name
        if not (path / 'config.json').is_file() or not list(path.glob('*.safetensors')):
            raise SystemExit(f'Missing config or weights for {name}: {path}')
    api = HfApi()
    user = api.whoami()
    print('Authenticated as:', user['name'], flush=True)
    api.create_repo(repo_id=args.repo_id, repo_type='model', private=args.private, exist_ok=True)
    card = Path(__file__).resolve().parents[1] / 'docs' / 'MODEL_CARD.md'
    api.upload_file(path_or_fileobj=str(card), path_in_repo='README.md',
                    repo_id=args.repo_id, repo_type='model')
    for name in METHODS:
        print('Uploading', name, flush=True)
        api.upload_folder(repo_id=args.repo_id, repo_type='model',
                          folder_path=str((args.models_root / name).resolve()),
                          path_in_repo=name, allow_patterns=ALLOW)
    print('Published:', 'https://huggingface.co/' + args.repo_id, flush=True)

if __name__ == '__main__':
    main()
