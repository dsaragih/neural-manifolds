#!/bin/bash

export HYDRA_FULL_ERROR=1
OUTPUT_DIR="./run_outputs/efm_cf_runs/efm-eps"
mkdir -p "$OUTPUT_DIR"

DISABLE_CKPT_ARGS="+system.train.trainer.enable_checkpointing=false system.train.trainer.callbacks=''"

for dataset in cifar10; do
    python stylize_siren.py \
        system=efm_class \
        task=${dataset}_mmfm_cnn3 \
        +task.param.batch_size=32 \
        task.save_root=param_data_no_pool/cnn3 \
        task.data_format=wsfeat \
        task.save_intermediate_weights=false \
        system.epsilon_max=0.0 \
        system.n_gibbs=0 \
        system.lambda_cd=0.0 \
        system.sample_dt=0.005 \
        system.sample_time=1.0 \
        system.parameterization=eps \
        +system.train.trainer.limit_val_batches=1 \
        system.train.trainer.check_val_every_n_epoch=50 \
        system.train.trainer.max_steps=5000 \
        output_dir=$OUTPUT_DIR-TEST-${dataset} \
        $DISABLE_CKPT_ARGS
        # load_system_checkpoint=$OUTPUT_DIR-${dataset}/checkpoints/best.ckpt
done
    # load_system_checkpoint=$OUTPUT_DIR/checkpoints/last-v1.ckpt
    # load_system_checkpoint=/root/workspace/neural-manifolds/efm_cf_runs/cifar10-powerden1.0-x1-perceiver/checkpoints/last.ckpt
