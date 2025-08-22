#!/bin/bash

export HYDRA_FULL_ERROR=1
OUTPUT_DIR="./run_outputs/efm_runs/full_batch-hnps-perceiver-powerden2.0-x1-aug"
mkdir -p "$OUTPUT_DIR"

lr=2e-4
n_embd=512
n_layer=8
n_head=8
edge_mult=1.0

python stylize_siren.py \
    system=efm_recon \
    mode=test \
    system.epsilon_max=0.0 \
    system.n_gibbs=0 \
    system.lambda_cd=0.0 \
    task.data.style=identity \
    task.data.batch_size=32 \
    system.sample_dt=0.005 \
    system.sample_time=1.0 \
    +system.edge_mult=$edge_mult \
    system.parameterization=x1 \
    system.time_density.alpha=2.0 \
    +system.train.trainer.limit_val_batches=1 \
    +system.train.trainer.limit_test_batches=1 \
    system.train.trainer.check_val_every_n_epoch=1 \
    system.train.optimizer.lr=$lr \
    system.train.lr_scheduler.num_warmup_steps=10000 \
    system.train.trainer.max_steps=200000 \
    system.train.fid_eval=false \
    output_dir=$OUTPUT_DIR \
    load_system_checkpoint=$OUTPUT_DIR/checkpoints/last.ckpt
    # output_dir=$OUTPUT_DIR-lr_${lr}_embd_${n_embd}_layer_${n_layer}_head_${n_head}_edge_${edge_mult} \
    # system.model.arch.model.n_embd=$n_embd \
    # system.model.arch.model.n_layer=$n_layer \
    # system.model.arch.model.n_head=$n_head 
