#!/bin/bash

export HYDRA_FULL_ERROR=1

# Try with the new cache file (set savepoints=100)
python train_mr.py version=cond_unenc_cfm system=cfm_model_retrieval task.param.cfg.batch_size=32 task.param.cfg.num_metric_savepoints=1 task.param.cfg.num_metric_savepoints_per_epoch=100 task.param.cfg.num_random_sample=0 system.train.cfm_training_start_epoch=0 system.train.trainer.max_epochs=1000 system.use_ae=false system.train.combine_only=true system.model.arch.model.in_dim=11968 task.param.cfg.cache_file=default_cfm_model_retrieval task.param.cfg.w_augmentations=none

# nohup bash -c "sleep 300m && ./model_ret_cfm.sh && ./adjoint_matching_large.sh" > cfm_model_ret_am.log 2>&1 &