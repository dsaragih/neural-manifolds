#!/bin/bash

# init scale, lr, gff scale, n blocks
export HYDRA_FULL_ERROR=1
# disables checkpointing
DISABLE_CKPT_ARGS="+system.train.trainer.enable_checkpointing=false system.train.trainer.callbacks=''"
OUTPUT_DIR="./run_outputs/em_runs/med-batch-equivresnet"
mkdir -p "$OUTPUT_DIR"
python stylize_siren.py \
    system=em_recon \
    system.epsilon_max=0.0 \
    system.n_gibbs=0 \
    system.lambda_cd=0.0 \
    task.data.style=identity \
    task.data.batch_size=32 \
    system.sample_dt=0.01 \
    system.sample_time=1.0 \
    +system.train.trainer.limit_val_batches=1 \
    +system.train.trainer.limit_train_batches=100 \
    system.train.trainer.check_val_every_n_epoch=10 \
    output_dir=$OUTPUT_DIR \
    system.train.optimizer.lr=1e-3 \
    system.train.trainer.max_steps=50000 \
    system.train.fid_eval=false \
    $DISABLE_CKPT_ARGS
    # system.model.arch.model.head_cls.init_scale=10.0
    # system.model.arch.model.head_cls.output_scale=10.0 



# CD training.
# Max steps +2000 of the first stage.
# Val and save interval now every 100 steps.
# OUTPUT_DIR="./em_runs/CD-full_batch-posenc-largescale"
# mkdir -p "$OUTPUT_DIR"
# python stylize_siren.py \
#     system=em_recon \
#     task.data.style=identity \
#     task.data.batch_size=32 \
#     system.sample_dt=0.05 \
#     system.sample_time=3.0 \
#     +system.train.trainer.limit_val_batches=1 \
#     system.train.trainer.check_val_every_n_epoch=5 \
#     system.train.trainer.val_check_interval=100 \
#     output_dir=$OUTPUT_DIR \
#     system.train.optimizer.lr=5e-4 \
#     system.train.trainer.max_steps=52000 \
#     system.model.arch.model.head_cls.output_scale=1000.0 \
#     load_system_checkpoint=/root/workspace/neural-manifolds/em_runs/full_batch-posenc-largescale/checkpoints/best.ckpt