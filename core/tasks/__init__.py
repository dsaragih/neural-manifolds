from .classification import CFTask
from .classification_mr import CFMRTask
from .inr_recon import INR_Reconstruction

tasks = {
    "classification": CFTask,
    "classification_mr": CFMRTask,
    "inr_recon": INR_Reconstruction,
}
