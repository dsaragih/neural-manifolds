import hydra
from omegaconf import DictConfig
from core.system.meta_detectron import detect_shift



@hydra.main(config_path="configs", config_name="base_detectron", version_base='1.2')
def finetune_task(config: DictConfig):
    if config.tune.name == 'bp_simple':
        # finetune(config)
        train = config.mode == 'train'
        detect_shift(config, eval_only=not train)
    else:
        raise ValueError("tune name not supported")
    return {}

# python task_finetune.py system=ae_mmfm_t_d2n_ae system.num_timesteps=30 task=stl10_mmfm_cnn3 tune.name=bp_unenc tune.tune.detach_at=0.5
# python task_finetune.py system=ae_mmfm_t_d2n_ae system.num_timesteps=80 task=stl10_mmfm_cnn3 tune=match_simple_cnn3 tune.tune.detach_at=0.2

if __name__ == "__main__":
    finetune_task()