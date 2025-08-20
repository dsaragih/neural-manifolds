import hydra
from omegaconf import DictConfig
from core.system.adjoint_matching import finetune



@hydra.main(config_path="configs", config_name="base_tune", version_base='1.2')
def finetune_task(config: DictConfig):
    if config.tune.name == 'bp_simple':
        # finetune(config)
        train = config.mode == 'train'
        finetune(config, eval_only=not train)
    else:
        raise ValueError("tune name not supported")
    return {}

if __name__ == "__main__":
    finetune_task()