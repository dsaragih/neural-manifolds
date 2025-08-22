#!/bin/bash

export HYDRA_FULL_ERROR=1

# OUTPUT_DIR=./ddpm/outputs-mnist-lr1e-4
# mkdir -p "$OUTPUT_DIR"
# python train.py system=ae_ddpm task=mnist_mmfm_cnn3 task.num_metric_savepoints=1 task.num_metric_savepoints_per_epoch=200 system.train.optimizer.lr=1e-4 system.train.trainer.max_epochs=500 output_dir=$OUTPUT_DIR +system.train.trainer.enable_checkpointing=false system.model.arch.model.in_dim=10565
OUTPUT_DIR=./run_outputs/ddpm/outputs-cifar10-lr1e-4
mkdir -p "$OUTPUT_DIR"
python train.py system=ae_ddpm task=cifar10_mmfm_cnn3 task.num_metric_savepoints=1 task.num_metric_savepoints_per_epoch=200 system.train.optimizer.lr=1e-4 system.train.trainer.max_epochs=500 output_dir=$OUTPUT_DIR +system.train.trainer.enable_checkpointing=false


# nohup bash -c "sleep 30m && ./ddpm_runs.sh" > ddpm_lr.log 2>&1 &

# nohup bash -c "./jko_runs.sh && ./mmfm_runs.sh" > gaussian_runs.log 2>&1 &