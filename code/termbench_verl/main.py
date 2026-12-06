"""Recipe entry point: native verl runner with the upstream DAPO trainer."""
import os
from pathlib import Path
import hydra
import ray
import verl.trainer
from verl.trainer.main_ppo import run_ppo
import verl.trainer.main_ppo_v0 as legacy

@ray.remote
class RecipeRunner(legacy.BaseTaskRunner):
    def add_actor_rollout_worker(self, config):
        if os.environ.get('TERMBENCH_METHOD') in ('opd','self_distill'):
            from termbench_verl.distill_worker import DistillActorWorker
            from verl.single_controller.ray import RayWorkerGroup
            from verl.trainer.ppo.ray_trainer import Role
            self.role_worker_mapping[Role.ActorRollout] = ray.remote(DistillActorWorker)
            self.mapping[Role.ActorRollout] = 'global_pool'
            return DistillActorWorker, RayWorkerGroup
        return super().add_actor_rollout_worker(config)

    def run(self, config):
        if os.environ.get('TERMBENCH_METHOD') == 'dapo':
            from termbench_verl.dapo_trainer import RayDAPOTrainer
            legacy.RayPPOTrainer = RayDAPOTrainer
        return legacy.TaskRunner.__ray_metadata__.modified_class.run(self, config)


@hydra.main(config_path=str(Path(verl.trainer.__file__).resolve().parent / 'config'),
            config_name='ppo_trainer', version_base=None)
def main(config):
    run_ppo(config, task_runner_class=RecipeRunner)


if __name__ == '__main__':
    main()
