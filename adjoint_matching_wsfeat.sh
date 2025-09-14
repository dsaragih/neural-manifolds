#!/bin/bash

export HYDRA_FULL_ERROR=1

CKPT_PATH=/root/workspace/neural-manifolds/run_outputs/efm_cf_runs/efm-eps-cifar10/checkpoints/best.ckpt
DATASET=cifar10
TASK_ARGS="+task.param.batch_size=32 task.save_root=param_data_no_pool/cnn3 task.data_format=wsfeat task.save_intermediate_weights=false"

OUTPUT_DIR_BASE=./run_outputs/tune-outputs-am/wsfeat-${DATASET}

for CORRUPTION_LEVEL in 0 1 2; do
    OUTPUT_DIR="${OUTPUT_DIR_BASE}-corruption_${CORRUPTION_LEVEL}"
    # mkdir -p "$OUTPUT_DIR"
    # python task_finetune.py system=efm_class tune=am_nfn $TASK_ARGS \
    #     tune.meta_learner.dataset=$DATASET \
    #     tune.meta_learner.system=ae_mmfm_t \
    #     tune.meta_learner.generative_model_path=$CKPT_PATH \
    #     task=${DATASET}_mmfm_cnn3 \
    #     +task.data.corruption_level=$CORRUPTION_LEVEL \
    #     output_dir=$OUTPUT_DIR \
    #     tune.tune.num_epochs=100

    FINISHED_CKPT_PATH=$OUTPUT_DIR/cfm_model_finetune_best.pth
    TEST_OUTPUT_DIR="${OUTPUT_DIR_BASE}-corruption_${CORRUPTION_LEVEL}-TEST"
    mkdir -p "$TEST_OUTPUT_DIR"
    python task_finetune.py mode=test system=efm_class tune=am_nfn $TASK_ARGS \
        tune.meta_learner.dataset=$DATASET tune.meta_learner.system=ae_mmfm_t \
        tune.meta_learner.generative_model_path=$CKPT_PATH \
        +tune.meta_learner.finetuned_model_path=$FINISHED_CKPT_PATH \
        task=${DATASET}_mmfm_cnn3 \
        +task.data.corruption_level=$CORRUPTION_LEVEL \
        +system.train.trainer.precision=32 output_dir=$TEST_OUTPUT_DIR
done