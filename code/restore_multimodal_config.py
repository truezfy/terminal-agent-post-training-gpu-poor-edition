"""Restore original Qwen model wrapper around the merged text weights for vLLM."""
import argparse
import json
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file

p = argparse.ArgumentParser()
p.add_argument('--original', type=Path, required=True)
p.add_argument('--merged', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
if a.output.exists() and any(a.output.iterdir()):
    raise SystemExit(f'refusing to overwrite {a.output}')
a.output.mkdir(parents=True, exist_ok=True)
index = json.loads((a.original/'model.safetensors.index.json').read_text())['weight_map']
weights = {}
for shard in set(index.values()):
    weights.update(load_file(a.original/shard, device='cpu'))
merged = load_file(a.merged/'model.safetensors', device='cpu')
assert set(merged).issubset(weights), sorted(set(merged)-set(weights))[:5]
for key, value in merged.items():
    assert value.shape == weights[key].shape, key
    weights[key] = value
save_file(weights, a.output/'model.safetensors', metadata={'format': 'pt'})
for name in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja',
             'preprocessor_config.json', 'video_preprocessor_config.json', 'merges.txt', 'vocab.json']:
    if (a.original/name).exists():
        shutil.copy2(a.original/name, a.output/name)
print(f'preserved {len(merged)} merged text tensors; total {len(weights)} tensors', flush=True)
