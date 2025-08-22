#!/bin/bash

export HYDRA_FULL_ERROR=1
AUG_ARGS="task.save_root=param_data_no_pool/cnn3 system.model.arch.model.in_dim=11498"
MNIST_AUG_ARGS="task.save_root=param_data_no_pool/cnn3 system.model.arch.model.in_dim=11210"
CKPT_PATH=/root/workspace/neural-manifolds/run_outputs/unencoded-cfm/permscaleaug-outputs-cifar10/ae_mmfm_t/generative.pth
MNIST_CKPT_PATH=/root/workspace/neural-manifolds/run_outputs/unencoded-cfm/permscaleaug-outputs-mnist/ae_mmfm_t/generative.pth

for DATASET in cifar10 mnist; do
    if [ "$DATASET" == "cifar10" ]; then
        ARGS="$AUG_ARGS"
        CKPT=$CKPT_PATH
    else
        ARGS="$MNIST_AUG_ARGS"
        CKPT=$MNIST_CKPT_PATH  # Change this if you have a separate MNIST checkpoint
    fi

    for CORR_LEVEL in 0 1 2; do
        OUTPUT_DIR=./run_outputs/tune-outputs-am/${DATASET}/corr${CORR_LEVEL}_psaugd_ucfm_${DATASET}_to_${DATASET}
        mkdir -p "$OUTPUT_DIR"
        python task_finetune.py +system.model.arch.model.old=true tune.meta_learner.dataset=$DATASET tune.meta_learner.system=ae_mmfm_t tune.meta_learner.generative_model_path=$CKPT task=${DATASET}_mmfm_cnn3 +task.data.corruption_level=$CORR_LEVEL output_dir=$OUTPUT_DIR $ARGS 
        FINISHED_CKPT_PATH=$OUTPUT_DIR/cfm_model_finetune_best.pth
        TEST_OUTPUT_DIR=./run_outputs/tune-outputs-am/${DATASET}/test-corr${CORR_LEVEL}_psaugd_ucfm_${DATASET}_to_${DATASET}
        mkdir -p "$TEST_OUTPUT_DIR"
        python task_finetune.py mode=test +system.model.arch.model.old=true tune.meta_learner.dataset=$DATASET tune.meta_learner.system=ae_mmfm_t tune.meta_learner.generative_model_path=$CKPT +tune.meta_learner.finetuned_model_path=$FINISHED_CKPT_PATH task=${DATASET}_mmfm_cnn3 +task.data.corruption_level=$CORR_LEVEL system.train.trainer.precision=32 output_dir=$TEST_OUTPUT_DIR $ARGS
    done
done