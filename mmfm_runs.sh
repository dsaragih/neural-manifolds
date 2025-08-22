#!/bin/bash

export HYDRA_FULL_ERROR=1
GAUSSIAN_ARGS="+task.param.init_type=gaussian_vector"

for SAVEPOINTS in 3; do
    for DATASET in cifar10 mnist; do
        OUTPUT_DIR=./run_outputs/mmfm-test-outputs/align-training-$DATASET-save$SAVEPOINTS
        mkdir -p "$OUTPUT_DIR"
        EXTRA_ARGS=""
        if [ "$DATASET" = "mnist" ]; then
            EXTRA_ARGS="system.model.arch.model.in_dim=10565"
        elif [ "$DATASET" = "cifar100" ]; then
            EXTRA_ARGS="system.model.arch.model.in_dim=12743"
        fi
        python train.py task=${DATASET}_mmfm_cnn3 task.num_metric_savepoints=$SAVEPOINTS +system.model.arch.model.old=true system.train.optimizer.lr=5e-4 task.num_metric_savepoints_per_epoch=70 output_dir=$OUTPUT_DIR $EXTRA_ARGS task.align=true
    done
done