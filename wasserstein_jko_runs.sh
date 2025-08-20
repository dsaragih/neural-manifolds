#!/bin/bash

MMFM_SYSTEM="ae_jko"

declare -A JKO_CKPTS
JKO_CKPTS["cifar10"]="/root/workspace/neural-manifolds/jko-test-outputs/align-training-cifar10-save4/jkonet/potential_model.pth"
JKO_CKPTS["mnist"]="/root/workspace/neural-manifolds/jko-test-outputs/align-training-mnist-save4/jkonet/potential_model.pth"


MNIST_ARGS="system.model.arch.model.in_dim=10565"
ALIGN_ARGS="task.align=true"

for dataset in cifar10 mnist; do
    for seed in {0..4}; do
        OUTPUT_DIR="./wasserstein-tests/${dataset}-align/seed_${seed}"
        CKPT_PATH="${JKO_CKPTS[$dataset]}"
        EXTRA_ARGS=""
        if [ "$dataset" == "mnist" ]; then
            EXTRA_ARGS="$MNIST_ARGS"
        fi
        python train.py mode=test system=$MMFM_SYSTEM task=${dataset}_jkonet_cnn3 task.num_metric_savepoints=5 task.num_metric_savepoints_per_epoch=50 +task.param.split_ratio=[0.05,0.05,0.9] task.param.test_batch_size=32 system.use_pretrained_potential=true system.pretrained_potential_path=$CKPT_PATH output_dir=$OUTPUT_DIR seed=$seed $EXTRA_ARGS $ALIGN_ARGS
    done
done