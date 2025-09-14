#!/bin/bash

export HYDRA_FULL_ERROR=1
OUTPUT_DIR="./run_outputs/em_cf_runs/cifar10-resnet-cosine"
# disables checkpointing
DISABLE_CKPT_ARGS="+system.train.trainer.enable_checkpointing=false system.train.trainer.callbacks=''"
RUN_DIR="${OUTPUT_DIR}"
mkdir -p "$RUN_DIR"

for lr in 2e-3; do
    for output_scale in 1.0 4.0 10.0; do
        for num_layers in 4 5; do
            python stylize_siren.py \
                system=em_class \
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
                +system.train.trainer.limit_val_batches=1 \
                system.train.trainer.check_val_every_n_epoch=50 \
                output_dir="$RUN_DIR-lr_${lr}_outputscale_${output_scale}_nl_${num_layers}" \
                system.train.trainer.max_steps=4000 \
                system.train.optimizer.lr=$lr \
                system.model.arch.model.head_cls.output_scale=$output_scale \
                system.model.arch.model.num_layers=$num_layers \
                $DISABLE_CKPT_ARGS
        done
    done
done

# CD training.
# Max steps +2000 of the first stage.
# Val and save interval now every 100 steps.
# OUTPUT_DIR="./em_cf_runs/CD-full_batch-posenc-largescale"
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