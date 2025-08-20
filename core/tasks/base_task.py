import abc
import hydra
import timm
import torch

class BaseTask():
    def __init__(self, config, **kwargs):
        self.cfg = config # ONLY MADE FOR MFM
        self.task_data = self.init_task_data()

    def init_task_data(self):
        pass

    def build_model(self):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # get from param_data or init from cfg
        if self.cfg.create_from_timm:
            return timm.create_model(
                self.cfg.timm.name,
                pretrained = self.cfg.timm.pretrained,
                num_classes = self.cfg.timm.num_classes,
                in_chans = self.cfg.timm.in_chans
            ).to(device)
        return hydra.utils.instantiate(self.cfg.model).to(device)

    def build_optimizer(self, net):
        # get from param_data or init from cfg
        # print(self.cfg.optimizer)
        # print(net)
        return hydra.utils.instantiate(self.cfg.optimizer, net.parameters())

    def get_task_data(self):
        return self.task_data

    def get_param_data(self):
        return self.param_data

    @property
    def param_data(self):
        return self.set_param_data()

    @abc.abstractmethod
    def set_param_data(self):
        raise NotImplementedError

    @abc.abstractmethod
    def test_g_model(self, **kwargs):
        # test generation model
        pass

    @abc.abstractmethod
    def train_for_data(self):
        raise NotImplementedError