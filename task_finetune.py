import hydra
from omegaconf import DictConfig
from core.system import adjoint_matching, adjoint_matching_nfn

NAME_TO_FT = {
    'bp_simple': adjoint_matching.finetune,
    'am_nfn': adjoint_matching_nfn.finetune
}


@hydra.main(config_path="configs", config_name="base_tune", version_base='1.2')
def finetune_task(config: DictConfig):
    if config.tune.name in NAME_TO_FT:
        train = config.mode == 'train'
        NAME_TO_FT[config.tune.name](config, eval_only=not train)
    else:
        raise ValueError("tune name not supported")
    return {}

if __name__ == "__main__":
    finetune_task()