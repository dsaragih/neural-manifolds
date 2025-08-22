export HYDRA_FULL_ERROR=1

MNIST_ARGS="system.ae_model.in_dim=10565"

OUTPUT_DIR=./run_outputs/ae_ddpm/align-outputs-cifar10
mkdir -p "$OUTPUT_DIR"
python train.py system=ae_ddpm task=cifar10_mmfm_cnn3 task.num_metric_savepoints=4 task.num_metric_savepoints_per_epoch=50 system.train.optimizer.lr=1e-3 system.train.split_epoch=400 system.use_ae=true output_dir=$OUTPUT_DIR task.align=true

OUTPUT_DIR=./run_outputs/ae_ddpm/align-outputs-mnist
mkdir -p "$OUTPUT_DIR"
python train.py system=ae_ddpm task=mnist_mmfm_cnn3 task.num_metric_savepoints=4 task.num_metric_savepoints_per_epoch=50 system.train.optimizer.lr=1e-3 system.train.split_epoch=400 system.use_ae=true output_dir=$OUTPUT_DIR $MNIST_ARGS