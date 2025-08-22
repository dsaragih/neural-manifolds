#!/bin/bash

export HYDRA_FULL_ERROR=1
GAUSSIAN_ARGS="+task.param.init_type=gaussian_vector"
MNIST_ARGS="system.model.arch.model.in_dim=10565"

AUG_ARGS="task.save_root=param_data_no_pool/cnn3 +task.param.augment_batches=1 +task.param.augment_inplace=false system.train.trainer.reload_dataloaders_every_n_epochs=5 system.train.cfm_epochs=700"
PS_AUG="+task.param.augment_type=permscale"
GAUSS_AUG="+task.param.augment_type=gaussian"
MNIST_AUG_ARGS="system.model.arch.model.in_dim=11210"

OUTPUT_DIR=./run_outputs/unencoded-cfm/permscaleaug-outputs-cifar10
mkdir -p "$OUTPUT_DIR"
python train.py system=ae_mmfm_t_d2n_ae task=cifar10_mmfm_cnn3 system.train.optimizer.lr=2e-4 +system.model.arch.model.old=true task.num_metric_savepoints=1 task.num_metric_savepoints_per_epoch=200 output_dir=$OUTPUT_DIR $AUG_ARGS $PS_AUG

OUTPUT_DIR=./run_outputs/unencoded-cfm/permscaleaug-outputs-mnist
mkdir -p "$OUTPUT_DIR"
python train.py system=ae_mmfm_t_d2n_ae task=mnist_mmfm_cnn3 system.train.optimizer.lr=2e-4 +system.model.arch.model.old=true task.num_metric_savepoints=1 task.num_metric_savepoints_per_epoch=200 output_dir=$OUTPUT_DIR $AUG_ARGS $PS_AUG $MNIST_AUG_ARGS

# OUTPUT_DIR=./run_outputs/unencoded-cfm/gaussaug-outputs-cifar10
# mkdir -p "$OUTPUT_DIR"
# python train.py system=ae_mmfm_t_d2n_ae task=cifar10_mmfm_cnn3 system.train.optimizer.lr=2e-4 +system.model.arch.model.old=true task.num_metric_savepoints=1 task.num_metric_savepoints_per_epoch=200 output_dir=$OUTPUT_DIR $AUG_ARGS $GAUSS_AUG

# OUTPUT_DIR=./run_outputs/unencoded-cfm/gaussaug-outputs-mnist
# mkdir -p "$OUTPUT_DIR"
# python train.py system=ae_mmfm_t_d2n_ae task=mnist_mmfm_cnn3 system.train.optimizer.lr=2e-4 +system.model.arch.model.old=true task.num_metric_savepoints=1 task.num_metric_savepoints_per_epoch=200 output_dir=$OUTPUT_DIR $AUG_ARGS $GAUSS_AUG $MNIST_AUG_ARGS

# nohup bash -c "./direct_mmfm.sh && ./jko_runs.sh && ./mmfm_runs.sh" > gaussian_runs.log 2>&1 &