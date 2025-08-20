#!/bin/bash

# We use num_timesteps=3 since we use linspace(0, 1, n)=[0, 0.5, 1.0]
CFM_SYSTEM="ae_mmfm_t_d2n_ae"
AE_DDPM_SYSTEM="ae_ddpm"

declare -A CFM_CKPTS
# CFM_CKPTS["cifar10"]="/root/workspace/neural-manifolds/unencoded-cfm/outputs-cifar10/ae_mmfm_t/generative.pth"
# CFM_CKPTS["mnist"]="/root/workspace/neural-manifolds/unencoded-cfm/outputs-mnist/ae_mmfm_t/generative.pth"
CFM_CKPTS["cifar10"]="/root/workspace/neural-manifolds/unencoded-cfm/permscaleaug-outputs-cifar10/ae_mmfm_t/generative.pth"
CFM_CKPTS["mnist"]="/root/workspace/neural-manifolds/unencoded-cfm/permscaleaug-outputs-mnist/ae_mmfm_t/generative.pth"
# CFM_CKPTS["stl10"]="/root/workspace/flow-to-learn/unencoded-cfm/outputs-stl10/ae_mmfm_t/generative.pth"

declare -A AE_DDPM_CKPTS
AE_DDPM_CKPTS["cifar10"]="/root/workspace/neural-manifolds/ae_ddpm/align-outputs-cifar10/ae_ddpm/checkpoints/best.ckpt"
AE_DDPM_CKPTS["mnist"]="/root/workspace/neural-manifolds/ae_ddpm/align-outputs-mnist/ae_ddpm/checkpoints/best.ckpt"

MNIST_ARGS="system.model.arch.model.in_dim=10565"
AE_DDPM_MNIST_ARGS="system.ae_model.in_dim=10565"
AUG_ARGS="task.save_root=param_data_no_pool/cnn3 +task.param.augment_batches=1 +task.param.augment_inplace=true system.train.trainer.reload_dataloaders_every_n_epochs=25 system.model.arch.model.in_dim=11498 system.train.cfm_epochs=500"
MNIST_AUG_ARGS="task.save_root=param_data_no_pool/cnn3 +task.param.augment_batches=1 +task.param.augment_inplace=true system.train.trainer.reload_dataloaders_every_n_epochs=25 system.model.arch.model.in_dim=11210 system.train.cfm_epochs=500"
GAUSSIAN_ARGS="+task.param.init_type=gaussian_vector"
ALIGN_ARGS="task.align=true"

for dataset in cifar10 mnist; do
    for seed in 0; do
        OUTPUT_DIR="./one-step-tests/${dataset}-permscaleaug/seed_${seed}"
        CKPT_PATH="${CFM_CKPTS[$dataset]}"
        EXTRA_ARGS=""
        if [ "$dataset" == "mnist" ]; then
            EXTRA_ARGS="$MNIST_AUG_ARGS"
        else 
            EXTRA_ARGS="$AUG_ARGS"
        fi
        python train.py mode=test system=$CFM_SYSTEM task=${dataset}_mmfm_cnn3 task.num_metric_savepoints=5 +system.model.arch.model.old=true task.num_metric_savepoints_per_epoch=50 system.num_timesteps=2 system.train.num_traj_eval=1 +task.param.split_ratio=[0.05,0.05,0.9] task.param.test_batch_size=10 system.use_pretrained_model=true system.pretrained_model_path=$CKPT_PATH output_dir=$OUTPUT_DIR seed=$seed $EXTRA_ARGS
        # python train.py mode=test system=$AE_DDPM_SYSTEM task=${dataset}_mmfm_cnn3 task.num_metric_savepoints=5 task.num_metric_savepoints_per_epoch=50 +task.param.split_ratio=[0.05,0.05,0.9] task.param.test_batch_size=10 +system.train.num_traj_eval=1 load_system_checkpoint=$CKPT_PATH output_dir=$OUTPUT_DIR seed=$seed $EXTRA_ARGS system.use_ae=true
    done
done