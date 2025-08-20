#!/bin/bash

export HYDRA_FULL_ERROR=1
OUTPUT_DIR="./efm_cf_runs/cifar10-powerden1.0-eps-hnps-nohid"
mkdir -p "$OUTPUT_DIR"

lr=4e-4

python stylize_siren.py \
    system=efm_class \
    task=cifar10_mmfm_cnn3 \
    +task.param.batch_size=32 \
    task.save_root=param_data_no_pool/cnn3 \
    task.data_format=wsfeat \
    task.save_intermediate_weights=false \
    system.epsilon_max=0.0 \
    system.n_gibbs=0 \
    system.lambda_cd=0.0 \
    system.sample_dt=0.01 \
    system.sample_time=1.0 \
    system.parameterization=eps \
    system.time_density.alpha=1.0 \
    +system.train.trainer.limit_val_batches=1 \
    system.train.trainer.check_val_every_n_epoch=50 \
    system.train.optimizer.lr=$lr \
    system.train.trainer.max_steps=2500 \
    output_dir=$OUTPUT_DIR \
    # load_system_checkpoint=/root/workspace/neural-manifolds/efm_cf_runs/cifar10-powerden1.0-x1-perceiver/checkpoints/last.ckpt
