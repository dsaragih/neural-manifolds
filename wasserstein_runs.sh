#!/bin/bash

CFM_SYSTEM="ae_mmfm_t_d2n_ae"
MMFM_SYSTEM="ae_mmfm_d2n_ae"
AE_DDPM_SYSTEM="ae_ddpm"

declare -A CFM_CKPTS
CFM_CKPTS["cifar10"]="/root/workspace/neural-manifolds/unencoded-cfm/align-outputs-cifar10/ae_mmfm_t/generative.pth"
CFM_CKPTS["mnist"]="/root/workspace/neural-manifolds/unencoded-cfm/align-outputs-mnist/ae_mmfm_t/generative.pth"

declare -A AE_DDPM_CKPTS
AE_DDPM_CKPTS["cifar10"]="/root/workspace/neural-manifolds/ae_ddpm/align-outputs-cifar10/ae_ddpm/checkpoints/best.ckpt"
AE_DDPM_CKPTS["mnist"]="/root/workspace/neural-manifolds/ae_ddpm/align-outputs-mnist/ae_ddpm/checkpoints/best.ckpt"

declare -A MMFM_CKPTS
MMFM_CKPTS["cifar10"]="/root/workspace/neural-manifolds/mmfm-test-outputs/align-training-cifar10-save3/ae_mmfm/generative.pth"
MMFM_CKPTS["mnist"]="/root/workspace/neural-manifolds/mmfm-test-outputs/align-training-mnist-save3/ae_mmfm/generative.pth"


MNIST_ARGS="system.model.arch.model.in_dim=10565"
AE_DDPM_MNIST_ARGS="system.ae_model.in_dim=10565"
GAUSSIAN_ARGS="+task.param.init_type=gaussian_vector"
ALIGN_ARGS="task.align=true"

for dataset in cifar10 mnist; do
    for seed in {0..4}; do
        OUTPUT_DIR="./wasserstein-tests/${dataset}-align/seed_${seed}"
        CKPT_PATH="${AE_DDPM_CKPTS[$dataset]}"
        EXTRA_ARGS=""
        if [ "$dataset" == "mnist" ]; then
            EXTRA_ARGS="$AE_DDPM_MNIST_ARGS"
        fi
        # python train.py mode=test output_dir=$OUTPUT_DIR seed=$seed system=$MMFM_SYSTEM task=${dataset}_mmfm_cnn3 task.num_metric_savepoints=5  task.num_metric_savepoints_per_epoch=50 +task.param.split_ratio=[0.05,0.05,0.9] task.param.test_batch_size=32 system.use_pretrained_model=true system.pretrained_model_path=$CKPT_PATH +system.model.arch.model.old=true $EXTRA_ARGS $ALIGN_ARGS
        python train.py mode=test output_dir=$OUTPUT_DIR seed=$seed system=$AE_DDPM_SYSTEM task=${dataset}_mmfm_cnn3 task.num_metric_savepoints=5 task.num_metric_savepoints_per_epoch=50 +task.param.split_ratio=[0.05,0.05,0.9] task.param.test_batch_size=32 load_system_checkpoint=$CKPT_PATH system.use_ae=true $EXTRA_ARGS $ALIGN_ARGS
    done
done