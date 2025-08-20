#!/bin/bash

export HYDRA_FULL_ERROR=1


###### CFM
# python train_mr.py version=default_gauss_cfm system=ae_mmfm_conditional_model_retrieval task.param.cfg.batch_size=32 task.param.cfg.num_metric_savepoints=1 task.param.cfg.num_metric_savepoints_per_epoch=100 task.param.cfg.num_random_sample=0 system.train.cfm_training_start_epoch=0 system.train.trainer.max_epochs=1000 system.use_ae=false system.conditioning_key=concat system.interpolation=none task.param.cfg.cache_file=cfm_model_retrieval system.train.trainer.enable_checkpointing=false output_dir=./test-model-retrieval +system.model.arch.model.old=true

####### JKO Model Ret #######
# python train_mr.py version=default_gauss_jko system=ae_jko_conditional_model_retrieval task.param.cfg.batch_size=32 task.param.cfg.num_metric_savepoints=4 task.param.cfg.num_metric_savepoints_per_epoch=50 task.param.cfg.num_random_sample=0 system.train.ae_epochs=0 system.train.trainer.max_epochs=1000 system.use_ae=false system.train.use_mean=false system.conditioning_key=concat task.param.cfg.cache_file=jko_model_retrieval +system.train.trainer.enable_checkpointing=false output_dir=./test-model-retrieval

####### JKO Model Ret Mini #######
# python train_mr.py version=default_mini_jko system=ae_jko_conditional_model_retrieval task.param.cfg.batch_size=32 task.param.cfg.num_metric_savepoints=4 task.param.cfg.num_metric_savepoints_per_epoch=50 task.param.cfg.num_random_sample=0 system.train.ae_epochs=0 system.train.trainer.max_epochs=1000 system.use_ae=false system.train.use_mean=false system.conditioning_key=concat task.param.cfg.data_dir=param_data_mmfm_mini task.param.cfg.cache_file=default_jko_model_retrieval_mini +system.train.trainer.enable_checkpointing=false

###### Linear interp. MMFM
python train_mr.py version=default_gauss_mmfm system=ae_mmfm_conditional_model_retrieval task.param.cfg.batch_size=32 task.param.cfg.num_metric_savepoints=3 task.param.cfg.num_metric_savepoints_per_epoch=70 task.param.cfg.num_random_sample=0 system.train.cfm_training_start_epoch=0 system.train.trainer.max_epochs=1000 system.use_ae=false system.conditioning_key=concat system.interpolation=linear task.param.cfg.cache_file=mmfm_model_retrieval system.train.trainer.enable_checkpointing=false output_dir=./test-model-retrieval

# Run in background with sleep timer.
# nohup bash -c "sleep 160m && ./model_ret.sh" > model_ret_gauss.log 2>&1 &