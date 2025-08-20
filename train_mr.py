import hydra
from omegaconf import DictConfig
from core.runner.runner import *


@hydra.main(
    config_path="configs", config_name="base_model_retrieval", version_base="1.2"
)
def test_func(config: DictConfig):
    OmegaConf.resolve(config)
    if config.mode == "train":
        result = train_generation(config)
    elif config.mode == "test":
        result = test_generation(config)


if __name__ == "__main__":
    test_func()
