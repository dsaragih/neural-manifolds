#!/bin/bash

export HYDRA_FULL_ERROR=1
OUTPUT_DIR="./run_outputs/em_encoded_runs/full_batch-imgloss"
mkdir -p "$OUTPUT_DIR"
python stylize_siren.py \
    system=ae_em_recon \
    system.epsilon_max=0.0 \
    system.n_gibbs=0 \
    system.lambda_cd=0.0 \
    task.data.style=identity \
    task.data.batch_size=32 \
    system.sample_dt=0.01 \
    system.sample_time=1.0 \
    +system.train.trainer.limit_val_batches=1 \
    +system.train.trainer.limit_train_batches=10 \
    system.train.trainer.check_val_every_n_epoch=50 \
    output_dir=$OUTPUT_DIR \
    system.train.optimizer.lr=5e-4 \
    system.train.trainer.max_steps=5000 \
    system.train.fid_eval=false \
    # system.model.arch.model.head_cls.output_scale=1000.0 