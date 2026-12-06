"""Use the same whole-conversation assistant mask as the original SFT run."""
import json
import os
from pathlib import Path
import torch
from torch.utils.data import Dataset


class MaskedTrajectoryDataset(Dataset):
    def __init__(self, parquet_files, tokenizer, config, processor=None, max_samples=-1):
        files = [parquet_files] if isinstance(parquet_files, str) else parquet_files
        self.rows = []
        template = Path(os.environ['TERMBENCH_SFT_TEMPLATE']).read_text(encoding='utf-8')
        for path in files:
            for line in Path(path).read_text().splitlines():
                row = json.loads(line)
                enc = tokenizer.apply_chat_template(row['messages'], tools=row['tools'],
                    chat_template=template, enable_thinking=False, tokenize=True,
                    return_dict=True, return_assistant_tokens_mask=True,
                    add_generation_prompt=False)
                ids = torch.tensor(enc['input_ids'], dtype=torch.long)
                mask = torch.tensor(enc['assistant_masks'], dtype=torch.long)
                assert 0 < mask.sum() < len(ids)
                assert len(ids) <= config.max_length, (len(ids), config.max_length)
                self.rows.append(dict(input_ids=ids, position_ids=torch.arange(len(ids)),
                                      loss_mask=mask))
        if max_samples > 0:
            self.rows = self.rows[:max_samples]
        print('Masked SFT rows:', len(self.rows), flush=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]
