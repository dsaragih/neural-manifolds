import hydra.utils
from tqdm import tqdm
import os
import sys

sys.path.append("/root/workspace/flow-to-learn")
from core.tasks.base_task import BaseTask
from core.data.vision_dataset_mr import VisionData
from core.data.parameters import PData
from core.utils.utils import *
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import datetime
from core.utils import *
import glob
import omegaconf
import json

from models.model_defs import NNmodule


class CFMRTask(BaseTask):
    def __init__(self, config, **kwargs):
        super(CFMRTask, self).__init__(config.task, **kwargs)
        self.train_loader_dict = {
            name: dataset.train_dataloader()
            for name, dataset in self.task_data.items()
        }
        self.eval_loader_dict = {
            name: dataset.val_dataloader()
            for name, dataset in self.task_data.items()
        }
        self.test_loader_dict = {
            name: dataset.test_dataloader()
            for name, dataset in self.task_data.items()
        }

    def init_task_data(self) -> dict[str, VisionData]:
        dataset_dict = {}
        kwargs = {
            "corruption": getattr(self.cfg.param.cfg, "corruption", False),
        }
        for dataset_config in self.cfg.datasets:
            # TODO: Corrupted VisionData for finetuning experiment.
            dataset_dict[dataset_config.dataset] = VisionData(dataset_config, **kwargs)

        return dataset_dict

    def set_model_configs(self):
        # Get model configurations
        self.dataset_to_model = {}
        self.dataset_to_train_layers = {}
        for model_config in self.cfg.models:
            dataset_name = model_config.dataset
            train_layers = model_config.train_layers
            model_instance = hydra.utils.instantiate(model_config.model)

            if train_layers == "all":
                train_layers = [
                    name for name, module in model_instance.named_parameters()
                ]

            self.dataset_to_model[dataset_name] = model_instance
            self.dataset_to_train_layers[dataset_name] = train_layers

    # override the abstract method in base_task.py
    def set_param_data(self):
        param_data = hydra.utils.instantiate(self.cfg.param)

        # Get model configurations
        self.set_model_configs()

        return param_data

    def fine_tune_model(
        self, input: torch.Tensor, dataset_name: str, ft_epochs: int, exclude_clf_head: bool = False
    ) -> tuple[list[float], list[float], list[float], list[float]]:
        net = self.dataset_to_model[dataset_name]
        train_layer = self.dataset_to_train_layers[dataset_name]
        if exclude_clf_head:
            print(f"Excluding classifier heads from training layers for {dataset_name}")
            # Exclude the classifier heads from the training layers
            # Presume they are the last two layers: weight, bias
            train_layer = train_layer[:-2] if len(train_layer) > 2 else train_layer
        param = input
        target_num = 0
        for name, module in net.named_parameters():
            if name in train_layer:
                target_num += torch.numel(module)
        params_num = torch.squeeze(param).shape[0]  # + 30720
        if params_num > target_num:
            param = param[:target_num]
        elif params_num < target_num:
            raise ValueError("The number of parameters is less than the target number")
        param = torch.squeeze(param)
        model = partial_reverse_tomodel(param, net, train_layer).to(param.device)

        model.train()

        # fine-tune the model
        train_losses, train_accs, val_losses, val_accs = self.train_model(
            model=model,
            trainloader=self.train_loader_dict[dataset_name],
            valloader=self.test_loader_dict[dataset_name],
            num_epochs=ft_epochs,
        )

        return train_losses, train_accs, val_losses, val_accs

    def test_g_model(
        self,
        input,
        dataset_name: str,
        use_train_data: bool = False,
        **kwargs,
    ):
        net = self.dataset_to_model[dataset_name]
        train_layer = self.dataset_to_train_layers[dataset_name]
        param = input
        target_num = 0
        for name, module in net.named_parameters():
            if name in train_layer:
                target_num += torch.numel(module)
        params_num = torch.squeeze(param).shape[0]  # + 30720

        # print("\n\nTHE PROBLEM PLACE")
        # print(target_num, params_num)
        # print("THE PROBLEM PLACE\n\n")
        if params_num > target_num:
            param = param[:target_num]
        elif params_num < target_num:
            raise ValueError("The number of parameters is less than the target number")
        param = torch.squeeze(param)
        model = partial_reverse_tomodel(param, net, train_layer).to(param.device)

        model.eval()
        test_loss = 0
        correct = 0
        total = 0

        output_list = []

        if use_train_data:
            test_loader = self.train_loader_dict[dataset_name]
        else:
            test_loader = self.test_loader_dict[dataset_name]

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.cuda(), target.cuda()
                output = model(data)
                target = target.to(torch.int64)
                test_loss += F.cross_entropy(
                    output, target, size_average=False
                ).item()  # sum up batch loss

                total += data.shape[0]
                pred = torch.max(output, 1)[1]
                output_list += pred.cpu().numpy().tolist()
                correct += pred.eq(target.view_as(pred)).sum().item()

        test_loss /= total
        acc = 100.0 * correct / total
        del model
        return acc, test_loss, output_list

    def val_g_model(self, input, dataset_name: str, **kwargs):
        net = self.model
        train_layer = self.train_layer
        param = input
        target_num = 0
        for name, module in net.named_parameters():
            if name in train_layer:
                target_num += torch.numel(module)
        params_num = torch.squeeze(param).shape[0]  # + 30720
        assert target_num == params_num
        param = torch.squeeze(param)
        model = partial_reverse_tomodel(param, net, train_layer).to(param.device)

        model.eval()
        test_loss = 0
        correct = 0
        total = 0

        output_list = []

        eval_loader = self.eval_loader_dict[dataset_name]

        with torch.no_grad():
            for data, target in eval_loader:
                data, target = data.cuda(), target.cuda()
                output = model(data)
                target = target.to(torch.int64)
                test_loss += F.cross_entropy(
                    output, target, size_average=False
                ).item()  # sum up batch loss

                total += data.shape[0]
                pred = torch.max(output, 1)[1]
                output_list += pred.cpu().numpy().tolist()
                correct += pred.eq(target.view_as(pred)).sum().item()

        test_loss /= total
        acc = 100.0 * correct / total
        del model
        return acc, test_loss, output_list

    def train_model(
        self,
        model: NNmodule,
        trainloader: torch.utils.data.DataLoader,
        valloader: torch.utils.data.DataLoader,
        num_epochs: int,
        idx_out: int = -1,
    ) -> tuple[list[float], list[float], list[float], list[float]]:
        """
        Trains the given NNmodule instance for a specified number of epochs and
        returns intermediate training and validation losses/accuracies.

        Args:
            model (NNmodule): The NNmodule instance to be trained.
            trainloader (torch.utils.data.DataLoader): Dataloader for training data.
            valloader (torch.utils.data.DataLoader): Dataloader for validation/test data.
            num_epochs (int): The number of epochs to train.
            idx_out (int, optional): Interval for printing intermediate training logs. Defaults to -1 (No logs).

        Returns:
            (list, list, list, list):
                - train_losses: A list containing training losses for each epoch.
                - train_accs: A list containing training accuracies for each epoch.
                - val_losses: A list containing validation/test losses for each epoch.
                - val_accs: A list containing validation/test accuracies for each epoch.
        """
        train_losses = []
        train_accs = []
        val_losses = []
        val_accs = []

        model.verbosity = 1

        train_losses_init, train_acc_init = model.test_epoch(trainloader, -1)
        val_loss_init, val_acc_init = model.test_epoch(valloader, -1)

        train_losses.append(train_losses_init)
        train_accs.append(train_acc_init)
        val_losses.append(val_loss_init)
        val_accs.append(val_acc_init)

        for epoch in tqdm(range(num_epochs), desc="Fine-tuning model"):
            # --- Training Phase ---
            train_loss, train_acc = model.train_epoch(
                trainloader, epoch, idx_out=idx_out
            )

            # --- Validation (Test) Phase ---
            val_loss, val_acc = model.test_epoch(valloader, epoch)

            # Record the results
            train_losses.append(train_loss)
            train_accs.append(train_acc)
            val_losses.append(val_loss)
            val_accs.append(val_acc)

            # Print log messages if verbosity is set
            if model.verbosity > 0:
                print(
                    f"Epoch [{epoch+1}/{num_epochs}] "
                    f"- train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}, "
                    f"val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}"
                )

        return train_losses, train_accs, val_losses, val_accs

    # override the abstract method in base_task.py, you obtain the model data for generation
    def train_for_data(self):
        net = self.build_model()
        optimizer = self.build_optimizer(net)
        criterion = nn.CrossEntropyLoss()
        scheduler = hydra.utils.instantiate(self.cfg.lr_scheduler, optimizer)
        epoch = self.cfg.epoch
        save_num = self.cfg.save_num_model
        all_epoch = epoch + save_num

        best_acc = 0
        train_loader = self.train_loader
        eval_loader = self.eval_loader
        train_layer = self.cfg.train_layer

        if train_layer == "all":
            train_layer = [name for name, module in net.named_parameters()]

        data_path = getattr(self.cfg, "save_root", "param_data")

        tmp_path = os.path.join(
            data_path,
            "tmp_{}".format(datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")),
        )
        # tmp_path = os.path.join(data_path, 'tmp')
        final_path = os.path.join(data_path, self.cfg.data.dataset)

        os.makedirs(tmp_path, exist_ok=True)
        os.makedirs(final_path, exist_ok=True)

        save_model_accs = []
        parameters = []

        net = net.cuda()
        for i in range(0, all_epoch):
            self.train(net, criterion, optimizer, train_loader, i)
            acc = self.test(net, criterion, eval_loader)
            best_acc = max(acc, best_acc)

            if i == (epoch - 1):
                print("saving the model")
                torch.save(net, os.path.join(tmp_path, "whole_model.pth"))
                fix_partial_model(train_layer, net)
                parameters = []
            if i >= epoch:
                parameters.append(state_part(train_layer, net))
                save_model_accs.append(acc)
                if len(parameters) == 10 or i == all_epoch - 1:
                    torch.save(
                        parameters, os.path.join(tmp_path, "p_data_{}.pt".format(i))
                    )
                    parameters = []

            scheduler.step()
        print("training over")

        pdata = []
        for file in glob.glob(os.path.join(tmp_path, "p_data_*.pt")):
            buffers = torch.load(file)
            for buffer in buffers:
                param = []
                for key in buffer.keys():
                    if key in train_layer:
                        param.append(buffer[key].data.reshape(-1))
                param = torch.cat(param, 0)
                pdata.append(param)
        batch = torch.stack(pdata)
        mean = torch.mean(batch, dim=0)
        std = torch.std(batch, dim=0)

        # check the memory of p_data
        useage_gb = get_storage_usage(tmp_path)
        print(f"path {tmp_path} storage usage: {useage_gb:.2f} GB")

        state_dic = {
            "pdata": batch.cpu().detach(),
            "mean": mean.cpu(),
            "std": std.cpu(),
            "model": torch.load(os.path.join(tmp_path, "whole_model.pth")),
            "train_layer": train_layer,
            "performance": save_model_accs,
            "cfg": config_to_dict(self.cfg),
        }

        torch.save(state_dic, os.path.join(final_path, "data.pt"))
        json_state = {"cfg": config_to_dict(self.cfg), "performance": save_model_accs}
        json.dump(json_state, open(os.path.join(final_path, "config.json"), "w"))

        # copy the code file(the file) in state_save_dir
        shutil.copy(
            os.path.abspath(__file__),
            os.path.join(final_path, os.path.basename(__file__)),
        )

        # delete the tmp_path
        shutil.rmtree(tmp_path)
        print("data process over")
        return {"save_path": final_path}

    def train(self, net, criterion, optimizer, trainloader, epoch):
        print("\nEpoch: %d" % epoch)
        net.train()
        train_loss = 0
        correct = 0
        total = 0
        for batch_idx, (inputs, targets) in enumerate(trainloader):
            inputs, targets = inputs.cuda(), targets.cuda()
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            progress_bar(
                batch_idx,
                len(trainloader),
                "Loss: %.3f | Acc: %.3f%% (%d/%d)"
                % (
                    train_loss / (batch_idx + 1),
                    100.0 * correct / total,
                    correct,
                    total,
                ),
            )

    def test(self, net, criterion, testloader):
        global best_acc
        net.eval()
        test_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(testloader):
                inputs, targets = inputs.cuda(), targets.cuda()
                outputs = net(inputs)
                loss = criterion(outputs, targets)

                test_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

                progress_bar(
                    batch_idx,
                    len(testloader),
                    "Loss: %.3f | Acc: %.3f%% (%d/%d)"
                    % (
                        test_loss / (batch_idx + 1),
                        100.0 * correct / total,
                        correct,
                        total,
                    ),
                )
            return 100.0 * correct / total

@hydra.main(config_path="../../configs", config_name="base_model_retrieval", version_base='1.2')
def test_func(config):
    config.task.param.cfg.corruption = False
    task = CFMRTask(config)
    task.set_model_configs()
    print(f"Datasets to fine-tune: {list(task.train_loader_dict.keys())}")
    trials = 4
    ft_epochs = 30
    dataset_to_results = {}
    for name, dl in task.train_loader_dict.items():
        net = task.dataset_to_model[name]
        ft_train_losses = np.zeros((trials, ft_epochs + 1))  # +1 for initial model
        ft_train_accs = np.zeros((trials, ft_epochs + 1))
        ft_val_losses = np.zeros((trials, ft_epochs + 1))
        ft_val_accs = np.zeros((trials, ft_epochs + 1))
        for i in range(trials):
            net.model.initialize_weights(init_type="kaiming_uniform")
            net = net.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
            net.train()
            print(f"Trial {i+1} for dataset {name}")
            train_losses, train_accs, val_losses, val_accs = task.train_model(
                model=net,
                trainloader=dl,
                valloader=task.test_loader_dict[name],
                num_epochs=ft_epochs,
            )
            ft_train_losses[i] = np.array(train_losses)
            ft_train_accs[i] = np.array(train_accs)
            ft_val_losses[i] = np.array(val_losses)
            ft_val_accs[i] = np.array(val_accs)
            dataset_to_results[name] = {
                "ft_train_losses_mean": np.mean(ft_train_losses, axis=0).tolist(),
                "ft_train_accs_mean": np.mean(ft_train_accs, axis=0).tolist(),
                "ft_val_losses_mean": np.mean(ft_val_losses, axis=0).tolist(),
                "ft_val_accs_mean": np.mean(ft_val_accs, axis=0).tolist(),
                "ft_train_losses_std": np.std(ft_train_losses, axis=0).tolist(),
                "ft_train_accs_std": np.std(ft_train_accs, axis=0).tolist(),
                "ft_val_losses_std": np.std(ft_val_losses, axis=0).tolist(),
                "ft_val_accs_std": np.std(ft_val_accs, axis=0).tolist(),
            }

    result_dir = os.path.join(config.output_dir, "results", config.version)
    # Save results to a json file
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    save_path = os.path.join(result_dir, f"randominit-fine_tune_results.json")
    with open(save_path, "w") as f:
        json.dump(dataset_to_results, f)
    print(f"Test results saved to {save_path}")
        
if __name__ == "__main__":
    test_func()
    # python classification_mr.py task.param.cfg.image_datasets=[mnist,fashionmnist,cifar10,stl,svhn,usps,kmnist]