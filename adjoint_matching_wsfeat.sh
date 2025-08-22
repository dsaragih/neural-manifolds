#!/bin/bash

export HYDRA_FULL_ERROR=1

CKPT_PATH=/root/workspace/neural-manifolds/run_outputs/efm_cf_runs/efm-eps-cifar10/checkpoints/best.ckpt
DATASET=cifar10
TASK_ARGS="+task.param.batch_size=32 task.save_root=param_data_no_pool/cnn3 task.data_format=wsfeat task.save_intermediate_weights=false"

OUTPUT_DIR=./run_outputs/tune-outputs-am/wsfeat-${DATASET}
mkdir -p "$OUTPUT_DIR"
python task_finetune.py system=efm_class tune=am_nfn $TASK_ARGS tune.meta_learner.dataset=$DATASET tune.meta_learner.system=ae_mmfm_t tune.meta_learner.generative_model_path=$CKPT_PATH task=${DATASET}_mmfm_cnn3 +task.data.corruption_level=0 output_dir=$OUTPUT_DIR tune.adjoint_matching.m=4