import torch
from copy import deepcopy

class EMA(torch.nn.Module):
    def __init__(self, model, decay=0.999):
        super().__init__()
        self.model = model
        self.ema = deepcopy(model)
        self.decay = decay
        self.use_ema = False
        self.ema.eval()
        for param in self.ema.parameters():
            param.requires_grad_(False)

    def update(self):
        with torch.no_grad():
            msd = self.model.state_dict()
            esd = self.ema.state_dict()
            for k in msd.keys():
                if msd[k].dtype.is_floating_point:
                    esd[k].data.mul_(self.decay).add_(msd[k].data, alpha=1 - self.decay)
                else:
                    esd[k].data.copy_(msd[k].data)
            self.ema.load_state_dict(esd)

    def forward(self, *args, use_ema=False, **kwargs):
        if use_ema or self.use_ema:
            return self.ema(*args, **kwargs)
        else:
            return self.model(*args, **kwargs)

    def parameters(self, recurse: bool = True):
        return self.model.parameters(recurse=recurse)

    def ema_parameters(self):
        return self.ema.parameters()

    def set_use_ema(self, use_ema):
        self.use_ema = use_ema

    # def state_dict(self, destination=None, prefix='', keep_vars=False):
    #     return self.model.state_dict(destination, prefix, keep_vars)
    
    # def ema_state_dict(self, destination=None, prefix='', keep_vars=False):
    #     return self.ema.state_dict(destination, prefix, keep_vars)

    def load_state_dict(self, state_dict, strict=True, model='both'):
        if model == 'both':
            self.model.load_state_dict(state_dict, strict)
            # self.ema.load_state_dict(state_dict, strict)
            self.ema = deepcopy(self.model)
        elif model == 'ema':
            self.ema.load_state_dict(state_dict, strict)
        elif model == 'model':
            self.model.load_state_dict(state_dict, strict)
        else:
            raise ValueError("model must be 'both', 'ema', or 'model'")