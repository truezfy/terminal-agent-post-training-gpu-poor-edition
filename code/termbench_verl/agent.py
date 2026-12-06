"""Stateful TermBench rollout using verl's ToolAgentLoop and native token masks."""
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

from termbench.env import TermEnv, tool_schema
from termbench.tasks import load_tasks


class TermBenchAgentLoop(ToolAgentLoop):
    """One instance and one sandbox per trajectory, never one per tool call."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        schema = OpenAIFunctionToolSchema.model_validate(tool_schema()[0])
        self.tools = {'bash': SimpleNamespace(name='bash', tool_schema=schema)}
        self.tool_schemas = [schema.model_dump(exclude_unset=True, exclude_none=True)]
        self.env = None

    async def run(self, sampling_params, priority=0, **kwargs):
        info = kwargs.get('extra_info') or {}
        task_id = str(info.get('task_id', ''))
        split = str(info.get('split', ''))
        if split not in ('train', 'hard_train', 'test', 'hard_test'):
            raise ValueError(f'invalid task split: {split!r}')
        task_file = Path(os.environ['TERMBENCH_TASK_ROOT']) / (split + '.jsonl')
        tasks = {t.id: t for t in load_tasks(task_file)}
        if task_id not in tasks:
            raise ValueError(f'unknown task id: {task_id!r}')
        t = tasks[task_id]
        self.env = TermEnv()
        try:
            await asyncio.to_thread(self.env.reset, setup=t.setup, check=t.check,
                                    instruction=t.instruction, task_id=t.id)
            result = await super().run(sampling_params, priority=priority, **kwargs)
            checked = await asyncio.to_thread(self.env._evaluate)
            result.reward_score = float(checked['passed'])
            if os.environ.get('TERMBENCH_METHOD') == 'dapo':
                policy_length = sum(result.response_mask)
                penalty = -min(1.0, max(0.0, (policy_length-768)/256))
                result.reward_score += penalty
                result.extra_fields['termbench_overlong_penalty'] = penalty
            result.extra_fields['termbench_passed'] = checked['passed']
            result.extra_fields['termbench_task_id'] = task_id
            result.extra_fields['termbench_calls'] = len(self.env.calls)
            return result
        finally:
            await asyncio.to_thread(self.env._close)
            self.env = None

    async def _call_tool(self, tool_call, tools_kwargs, agent_data):
        if tool_call.name != 'bash':
            return ToolResponse(text='Unknown tool'), None, {}
        try:
            args = json.loads(tool_call.arguments)
            if not isinstance(args, dict) or not isinstance(args.get('command'), str):
                raise ValueError('command must be a string')
        except (ValueError, TypeError) as exc:
            return ToolResponse(text=f'Invalid bash arguments: {exc}'), None, {}
        observation = await asyncio.to_thread(self.env.bash, args['command'])
        return ToolResponse(text=observation), None, {}
