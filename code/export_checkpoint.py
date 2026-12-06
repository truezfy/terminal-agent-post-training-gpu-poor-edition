"""Export verl sharded adapter and merge it into the declared initialization."""
import argparse
import subprocess
import sys
import shutil
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--checkpoint',required=True,type=Path)
p.add_argument('--base',required=True)
p.add_argument('--output',required=True,type=Path)
a=p.parse_args()
final_output=a.output.resolve()
if final_output.exists():
    raise SystemExit(f'refusing to overwrite {final_output}')
final_output.parent.mkdir(parents=True,exist_ok=True)
a.output=final_output.with_name(final_output.name+'.partial')
export=final_output.with_name(final_output.name+'_export')
if a.output.exists() or export.exists():
    raise SystemExit('partial output or export already exists; inspect it before retrying')
subprocess.run([sys.executable,'-m','verl.model_merger','merge','--backend','fsdp',
    '--local_dir',str(a.checkpoint),'--target_dir',str(export)],check=True)
# Load the complete wrapper so the merged model remains vLLM-compatible.
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText,AutoTokenizer
model=AutoModelForImageTextToText.from_pretrained(a.base,dtype=torch.bfloat16,device_map='cpu')
model=PeftModel.from_pretrained(model,export/'lora_adapter').merge_and_unload()
a.output.mkdir(parents=True,exist_ok=False)
model.save_pretrained(a.output)
AutoTokenizer.from_pretrained(a.base).save_pretrained(a.output)
for name in ('preprocessor_config.json','video_preprocessor_config.json','processor_config.json'):
    if (Path(a.base)/name).exists():
        shutil.copy2(Path(a.base)/name,a.output/name)
(a.output/'export_complete').write_text('complete\n')
a.output.rename(final_output)
print('Merged checkpoint:',final_output,flush=True)
