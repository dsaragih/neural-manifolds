# Flows and Diffusions on the Neural Manifold

### [Paper](https://arxiv.org/abs/2507.10623) 

![Motivation of p-diff](figs/pipeline.png)

This repository contains the code and implementation details for the research paper titled "Flows and Diffusions on the Neural Manifold." The paper explores novel paradigms in deep learning, specifically focusing on neural network weight generation using flows and diffusion models.

**WIP:** Implementation for *Solving Inverse Problems on Weight Space via Equivariant Diffusions*


## Authors

- [Daniel Saragih](https://www.linkedin.com/in/daniel-s-851b1521a/)<sup>1</sup>, [Deyu Cao](https://scholar.google.ca/citations?user=d56eNWgAAAAJ&hl=en)<sup>1, 2</sup>, [Tejas Balaji](https://www.linkedin.com/in/tejas-balaji/)<sup>1</sup>
- <sup>1</sup> University of Toronto, <sup>2</sup> University of Tokyo


## Overview


> **Abstract:** Diffusion and flow-based generative models have achieved remarkable success in domains such as image synthesis, video generation, and natural language modeling. In this work, we extend these advances to weight space learning by leveraging recent techniques to incorporate structural priors derived from optimization dynamics. Central to our approach is modeling the trajectory induced by gradient descent as a trajectory inference problem. We unify several trajectory inference techniques under the framework of gradient flow matching, providing a theoretical framework for treating optimization paths as inductive bias. We further explore architectural and algorithmic choices, including reward fine-tuning by adjoint matching, the use of autoencoders for latent weight representation, conditioning on task-specific context data, and adopting informative source distributions such as Kaiming uniform. Experiments demonstrate that our method matches or surpasses baselines in generating in-distribution weights, improves initialization for downstream training, and supports fine-tuning to enhance performance. Finally, we illustrate a practical application in safety-critical systems: detecting harmful covariate shifts, where our method outperforms the closest comparable baseline. 

## Installation

1. Clone the repository:

```
git clone https://github.com/dsaragih/neural-manifolds.git
```

2. Install necessary packages by:

```
pip install -r requirements.txt
```

### Running CNN3 generation
We use  [Hydra](https://hydra.cc/docs/intro/) package for our configuration. You can modify the configuration by modifying the config file as well as command line. 

A clean run is done in two steps: one to obtain the relevant parameters for the task, and the second to train and test the generative model of the parameters.

**Note**: Before running the code, ensure that the `dir_prefix` in [base.yaml](configs/base.yaml) is set correctly.

For CIFAR10 CNN3 parameter generation, you can run the script:

```
python task_training.py task=cifar10
sh direct_mmfm.sh
```
_See the respective `.sh` files for more examples of how to run the code for different tasks._

### Running INR generation

The parameters can be obtained from the [drive](https://drive.google.com/drive/folders/15CdOTPWHqDcS4SwbIdm100rXkTYZPcC5) courtesy of the [NFN repository](https://github.com/AllanYangZhou/nfn/tree/main/experiments). 

The data path can be set in [inr_recon.yaml](configs/task/inr_recon.yaml).

To start generating, run the script:

```
sh em_recon.sh
# or sh efm_recon.sh
```
Both options use a MonomialNFN + HyperNetwork architecture that uses residual connections. The difference is that a scalar potential is learned for the first option, while the second option learns the drift directly.

## Citation
If you found our work useful, please consider citing us.

```
@misc{saragih2025flowsdiffusionsneuralmanifold,
      title={Flows and Diffusions on the Neural Manifold}, 
      author={Daniel Saragih and Deyu Cao and Tejas Balaji},
      year={2025},
      eprint={2507.10623},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2507.10623}, 
}
```
