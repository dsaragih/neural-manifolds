from .base import *
from .ddpm import *
from .ae_ddpm import AE_DDPM
from .ae_cfm import AE_CFM
from .ae_mmfm import AE_MMFM
from .ae_mmfm_model_ret import AE_MMFM_MR
from .ae_mmfm_test import AE_MMFM_t
from .jkonet import JKOnetStarTimePotential
from .jkonet_model_ret import JKOnetModelRet
from .cfm_model_ret import CFM_MR
from .stylize_siren_system import StylizeSirenSystem
from .em_recon import EM
from .efm_recon import EFM
from .ae_em_recon import AE_EM
from .em_class import EM_CFTask
from .efm_class import EFM_CFTask

systems = {
    "ddpm": DDPM,
    "ae_ddpm": AE_DDPM,
    "ae_cfm": AE_CFM,
    "ae_mmfm": AE_MMFM,
    "ae_mmfm_mr": AE_MMFM_MR,
    "ae_mmfm_t": AE_MMFM_t,
    "jkonet": JKOnetStarTimePotential,
    "ae_jko_mr": JKOnetModelRet,
    "cfm_mr": CFM_MR,
    "stylize_siren": StylizeSirenSystem,
    "em_recon": EM,
    "efm_recon": EFM,
    "ae_em_recon": AE_EM,
    "em_class": EM_CFTask,
    "efm_class": EFM_CFTask
}
