"""Full-vocabulary reverse KL on verl on-policy terminal rollouts.

Training, sharding, optimization and checkpoints remain in verl. A frozen HF
teacher is replicated per actor rank; only the actor forward loss is extended.
"""
import os
import types
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer
from verl.workers.engine_workers import ActorRolloutRefWorker
from verl.single_controller.base.decorator import register, Dispatch
from verl.utils import tensordict_utils as tu
from verl.workers.utils.padding import no_padding_2_padding


def reverse_kl(student, teacher):
    log_s = F.log_softmax(student.float(), dim=-1)
    log_t = F.log_softmax(teacher.float(), dim=-1)
    return (log_s.exp() * (log_s-log_t)).sum(-1)


class DistillActorWorker(ActorRolloutRefWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        super().init_model()
        if 'actor' not in self.role:
            return
        mode = os.environ['TERMBENCH_METHOD']
        teacher_path = os.environ['TERMBENCH_TEACHER']
        tokenizer = AutoTokenizer.from_pretrained(teacher_path)
        student_tok = AutoTokenizer.from_pretrained(self.config.model.path)
        assert tokenizer.get_vocab() == student_tok.get_vocab(), 'teacher/student vocab mismatch'
        teacher = AutoModelForCausalLM.from_pretrained(teacher_path,
            dtype=torch.bfloat16, attn_implementation='sdpa').to(torch.cuda.current_device())
        teacher.requires_grad_(False).eval()
        checks = {}
        if mode == 'self_distill':
            from termbench.tasks import load_tasks
            from pathlib import Path
            for split in ('train','hard_train'):
                checks.update({t.id:t.check for t in load_tasks(Path(os.environ['TERMBENCH_TASK_ROOT'])/(split+'.jsonl'))})
        engine = self.actor.engine
        original = engine.forward_step

        def distill_step(engine, micro_batch, loss_function, forward_only):
            if forward_only:
                return original(micro_batch, loss_function, forward_only)
            micro_batch = micro_batch.to(torch.cuda.current_device())
            inputs, _ = engine.prepare_model_inputs(micro_batch)
            assert inputs['input_ids'].shape[0] == 1, 'distillation requires micro batch 1'
            ids = inputs['input_ids']
            prefix = None
            if mode == 'self_distill':
                task_ids = tu.get(micro_batch, 'termbench_task_id')
                tid = str(task_ids[0])
                text = 'Training reference, visible only to teacher. Use this task verification rule to guide correct behavior: ' + checks[tid] + '\n'
                prefix = tokenizer(text, add_special_tokens=False, return_tensors='pt').input_ids.to(ids.device)
            teacher_ids = ids if prefix is None else torch.cat([prefix,ids],dim=1)
            with torch.no_grad():
                teacher_logits = teacher(input_ids=teacher_ids, use_cache=False).logits[:, -ids.shape[1]:]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = engine.module(**inputs, use_cache=False).logits
            chunks = []
            for start in range(0, ids.shape[1], 32):
                chunks.append(checkpoint(reverse_kl, logits[:,start:start+32],
                    teacher_logits[:,start:start+32], use_reentrant=False))
            divergences = torch.cat(chunks,dim=1).squeeze(0)
            nested = torch.nested.nested_tensor_from_jagged(divergences, micro_batch['input_ids'].offsets())
            response_kl = no_padding_2_padding(nested,micro_batch)
            mask = micro_batch['response_mask'].to_padded_tensor(0) if micro_batch['response_mask'].is_nested else micro_batch['response_mask']
            loss = (response_kl*mask).sum()/micro_batch['batch_num_tokens']*micro_batch['dp_size']
            assert torch.isfinite(loss)
            assert all(p.grad is None for p in teacher.parameters())
            return loss, dict(model_output={},loss=loss.detach().item(),
                             metrics={'reverse_kl_micro':loss.detach().item()})

        engine.forward_step = types.MethodType(distill_step,engine)
        # Teacher is intentionally outside FSDP and optimizer parameter groups.
        self._frozen_teacher = teacher
        print('Full-vocabulary reverse KL enabled; frozen teacher:',teacher_path,flush=True)
