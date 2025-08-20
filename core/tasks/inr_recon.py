from .base_task import BaseTask
from core.data.inr_database import INRData
from core.data.nfn_data import WeightSpaceFeatures, state_dict_to_tensors
from core.module.modules.siren_utils import get_batch_siren, unprocess_img_arr, get_siren_net, get_spatial_batch_siren
import torch


def params_to_func_params(params: WeightSpaceFeatures):
    """Convert our WeightSpaceFeatures object to a tuple of parameters for the functional model."""
    out_params = []
    for weight, bias in params:
        assert weight.shape[1] == bias.shape[1] == 1
        out_params.append(weight.squeeze(1))
        out_params.append(bias.squeeze(1))
    return tuple(out_params)

def custom_init(m):
    if isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            torch.nn.init.constant_(m.bias, 0)

class INR_Reconstruction(BaseTask):
    def __init__(self, config, **kwargs):
        super(INR_Reconstruction, self).__init__(config.task, **kwargs)
        self.train_loader = self.task_data.train_dataloader()
        self.val_loader = self.task_data.val_dataloader()
        self.test_loader = self.task_data.test_dataloader()
        self.batch_siren = get_batch_siren(self.task_data.val_dataset.dataset.data_type)[0]

    def init_task_data(self):
        return INRData(self.cfg.data)

    def set_param_data(self):
        # Task and param dataloader combined.
        return self.task_data

    def set_batch_siren(self, spatial=False):
        if spatial:
            self.batch_siren = get_spatial_batch_siren(self.task_data.val_dataset.dataset.data_type)[0]
        else:
            self.batch_siren = get_batch_siren(self.task_data.val_dataset.dataset.data_type)[0]
    
    def get_initial_params(self, bs):
        """Get initial parameters for the model."""
        weights_list, biases_list = [], []
        for _ in range(bs):
            siren = get_siren_net(self.task_data.val_dataset.dataset.data_type)
            #### OPTIONAL: custom init
            # siren.apply(custom_init)
            ####
            weights, biases = state_dict_to_tensors(siren.state_dict())
            # weights, biases = self.task_data.train_dataset.dataset[0]
            wsfeat = WeightSpaceFeatures(weights, biases).map(lambda x: x + torch.randn_like(x) * 0.001)
            weights_list.append(wsfeat.weights)
            biases_list.append(wsfeat.biases)
        # Stack each parameter across the batch dimension
        stacked_weights = [torch.stack([weights[i] for weights in weights_list], dim=0) for i in range(len(weights_list[0]))]
        stacked_biases = [torch.stack([biases[i] for biases in biases_list], dim=0) for i in range(len(biases_list[0]))]
        return stacked_weights, stacked_biases

    def get_recon_loss(self, params, img):
        func_params = params_to_func_params(params)
        outs = self.batch_siren(func_params)
        recon_loss = ((outs - img) ** 2).mean()
        return recon_loss
    
    def sample(self, params, new_params):
        orig_outs = self.batch_siren(params_to_func_params(params))
        orig_outs = unprocess_img_arr(orig_outs.cpu().numpy())
        new_outs = self.batch_siren(params_to_func_params(new_params))
        new_outs = unprocess_img_arr(new_outs.cpu().numpy())
        return orig_outs, new_outs
    
    def sample_diffble(self, params):
        return self.batch_siren(params_to_func_params(params))