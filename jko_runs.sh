#!/bin/bash

export HYDRA_FULL_ERROR=1

SAVEPOINTS=4
MNIST_ARGS="system.model.arch.model.in_dim=10565 system.ae_model.in_dim=10565"
GAUSSIAN_ARGS="+task.param.init_type=gaussian_vector"

OUTPUT_DIR=./jko-test-outputs/align-training-cifar10-save$SAVEPOINTS
mkdir -p "$OUTPUT_DIR"
python train.py task=cifar10_jkonet_cnn3 system=ae_jko task.num_metric_savepoints=$SAVEPOINTS task.num_metric_savepoints_per_epoch=50 task.param.num_rand_sample=1 task.param.k=32 system.train.optimizer.lr=5e-4 output_dir=$OUTPUT_DIR task.align=true

OUTPUT_DIR=./jko-test-outputs/align-training-mnist-save$SAVEPOINTS
mkdir -p "$OUTPUT_DIR"
python train.py task=mnist_jkonet_cnn3 system=ae_jko task.num_metric_savepoints=$SAVEPOINTS task.num_metric_savepoints_per_epoch=50 task.param.num_rand_sample=1 task.param.k=32 system.train.optimizer.lr=1e-3 output_dir=$OUTPUT_DIR task.align=true $MNIST_ARGS