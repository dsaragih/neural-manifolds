import pdb

import hydra.utils

from .base_task import BaseTask
from core.data.vision_dataset import VisionData
from core.data.parameters import PData, PDataMMFM
from core.data.parameters_jko import PDataJKO
from core.data.nfn_datasets import SmallCNNData
from core.utils.utils import *
import torch.nn as nn
import datetime
import random
from core.utils import *
import glob
import omegaconf
import json
from torch.optim.lr_scheduler import CosineAnnealingLR
import time
import numpy as np
import copy


class CFTask(BaseTask):
    def __init__(self, config, **kwargs):
        super(CFTask, self).__init__(config.task, **kwargs)
        self.train_loader = self.task_data.train_dataloader()
        self.eval_loader = self.task_data.val_dataloader()
        self.test_loader = self.task_data.test_dataloader()

        self.save_intermediate_weights = self.cfg.save_intermediate_weights
        self.quick_save = self.cfg.quick_save
        if self.save_intermediate_weights:
            self.geodesic_interpolation_epochs = getattr(
                config.system.train, "geodesic_interpolation_epochs", None
            )
            self.ae_epochs = getattr(config.system.train, "ae_epochs", getattr(config.system.train, "split_epoch", None))
            self.num_metric_savepoints = self.cfg.num_metric_savepoints
            self.num_metric_savepoints_per_epoch = (
                self.cfg.num_metric_savepoints_per_epoch
            )
            if "data_manifold_metric" in config.system.keys():
                self.gamma = getattr(config.system, "data_manifold_metric.gamma", None)
            else:
                self.gamma = getattr(config.system, "gamma", 1e-3)
        self.epoch = self.cfg.epoch
        self.use_pretrained_ae = getattr(config.system, "use_pretrained_ae", False)

    def init_task_data(self):
        return VisionData(self.cfg.data)

    # override the abstract method in base_task.py
    def set_param_data(self):
        if self.save_intermediate_weights:
            if self.cfg.data_format == "mmfm":
                param_data = PDataMMFM(
                    self.cfg, self.ae_epochs, self.gamma, self.use_pretrained_ae
                )
            elif self.cfg.data_format == "jko":
                param_data = PDataJKO(
                    self.cfg, self.ae_epochs, self.gamma, self.use_pretrained_ae
                )
        else:
            if self.cfg.data_format == "wsfeat":
                param_data = SmallCNNData(self.cfg.param)
            else:
                param_data = PData(self.cfg.param)
        self.model = param_data.get_model()
        self.train_layer = param_data.get_train_layer()

        return param_data

    def test_g_model(self, input):
        net = self.model
        # print("net", net)
        train_layer = self.train_layer
        param = input
        target_num = 0
        for name, module in net.named_parameters():
            if name in train_layer:
                target_num += torch.numel(module)
        params_num = torch.squeeze(param).shape[0]  # + 30720
        # print("\n\nTHE PROBLEM PLACE")
        # print(target_num, params_num)
        # print("THE PROBLEM PLACE\n\n")
        assert (
            target_num == params_num
        ), f"target_num: {target_num}, params_num: {params_num}"
        param = torch.squeeze(param)
        model = partial_reverse_tomodel(param, net, train_layer).to(param.device)

        model.eval()
        test_loss = 0
        correct = 0
        total = 0

        output_list = []

        with torch.no_grad():
            for data, target in self.test_loader:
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
        # end_time_eval = time.time()
        # print("Eval end")
        # print("eval time:{}\n".format(end_time_eval - start_time_eval))
        # print(output_list[:10], test_loss)
        test_loss /= total
        acc = 100.0 * correct / total
        del model
        return acc, test_loss, output_list

    def val_g_model(self, input):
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

        with torch.no_grad():
            for data, target in self.train_loader:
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

    # override the abstract method in base_task.py, you obtain the model data for generation
    def train_for_data(self):
        net = self.build_model()
        print("Net:", net)
        # Number of parameters
        total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        print(f"Total trainable parameters: {total_params}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

        # scheduler = CosineAnnealingLR(optimizer, T_max = all_epoch)

        if train_layer == "all":
            train_layer = [name for name, module in net.named_parameters()]

        data_path = getattr(self.cfg, "save_root", "param_data")
        print(data_path)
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
        mfm_pdata = []
        mfm_grads = []
        mfm_accuracies = []
        mfm_losses = []

        net = net.to(device)
        print(f"Training for {all_epoch} epochs")
        for i in range(0, all_epoch):
            # print(f"CHECK: {i % (self.epoch // self.num_metric_savepoints)}, epoch: {i}, self.epoch: {self.epoch}, num_metric_savepoints: {self.num_metric_savepoints}")
            # if i < epoch:
            ret = self.train(
                net,
                criterion,
                optimizer,
                train_loader,
                i,
                train_layer,
            )
            # print("MFM PDATA SHAPE:", temp_mfm_pdata)
            if (
                i < epoch
                and self.save_intermediate_weights
                and (i + 1) % (epoch // self.num_metric_savepoints) == 0
            ):
                # if i < epoch and self.save_intermediate_weights:
                if ret is not None:
                    temp_mfm_pdata, temp_mfm_accuracies, temp_mfm_losses, temp_mfm_grads = (
                        ret
                    )
                    mfm_pdata.append(temp_mfm_pdata)
                    mfm_accuracies.append(temp_mfm_accuracies)
                    mfm_losses.append(temp_mfm_losses)
                    mfm_grads.append(temp_mfm_grads)
                    print(f"Saved intermediate weights at epoch {i}")
            acc = self.test(net, criterion, eval_loader)
            best_acc = max(acc, best_acc)

            if i == (epoch - 1):
                print("saving the model")
                torch.save(net, os.path.join(tmp_path, "whole_model.pth"))
                if self.save_intermediate_weights:
                    print("Saving mfm data")
                    state_dic = {
                        "pdata": torch.stack(mfm_pdata),
                        "accuracies": torch.stack(mfm_accuracies),
                        "losses": torch.stack(mfm_losses),
                        "grads": torch.stack(mfm_grads),
                    }
                    data_path = getattr(self.cfg, "save_root", "param_data")
                    final_path = os.path.join(data_path, self.cfg.data.dataset)
                    torch.save(state_dic, os.path.join(final_path, "mfm_data.pt"))
                # if hasattr(self.cfg, 'finetune_optimizer'):
                #     optimizer = hydra.utils.instantiate(self.cfg.finetune_optimizer, net.parameters())
                #     scheduler = CosineAnnealingLR(optimizer, T_max = len(train_loader), eta_min=self.cfg.lr_scheduler.save_learning_rate)
                fix_partial_model(train_layer, net)
                parameters = []
                mfm_pdata = []
                mfm_grads = []
                mfm_accuracies = []
                mfm_losses = []

            if i >= epoch:
                if self.quick_save:
                    if ret is not None:
                        temp_mfm_pdata, temp_mfm_accuracies, _, _ = ret
                        temp_mfm_pdata = temp_mfm_pdata.reshape(
                            -1, temp_mfm_pdata.shape[-1]
                        )
                        mfm_pdata.append(temp_mfm_pdata)
                        # Decompose and append to save_model_accs
                        save_model_accs.extend(
                            [*temp_mfm_accuracies.reshape(-1).cpu().numpy()]
                        )
                        if len(mfm_pdata) * temp_mfm_pdata.shape[0] >= all_epoch - epoch:
                            # Done!
                            break
                else:
                    parameters.append(state_part(train_layer, net))
                    save_model_accs.append(acc)
                    if len(parameters) == 10 or i == all_epoch - 1:
                        torch.save(
                            parameters, os.path.join(tmp_path, "p_data_{}.pt".format(i))
                        )
                        parameters = []

            scheduler.step()
        print("training over")

        if self.quick_save:
            batch = torch.cat(mfm_pdata, dim=0)
        else:
            pdata = []
            # tmp_path = "/root/workspace/flow-to-learn/param_data_mmfm-test/cnn3/tmp_2025-06-05_22-59-02"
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
            "model": torch.load(
                os.path.join(tmp_path, "whole_model.pth"), weights_only=False
            ),
            "train_layer": train_layer,
            "performance": save_model_accs,
            "cfg": config_to_dict(self.cfg),
        }

        torch.save(state_dic, os.path.join(final_path, "data.pt"))
        json_state = {
            "cfg": config_to_dict(self.cfg),
            "performance": [float(x) for x in save_model_accs],
        }
        json.dump(json_state, open(os.path.join(final_path, "config.json"), "w"))

        # copy the code file(the file) in state_save_dir
        shutil.copy(
            os.path.abspath(__file__),
            os.path.join(final_path, os.path.basename(__file__)),
        )

        # delete the tmp_path
        shutil.rmtree(tmp_path)
        # if self.cfg.model_save_dir path does not exist, create it
        if not os.path.exists(self.cfg.model_save_dir):
            os.makedirs(self.cfg.model_save_dir)

        torch.save(
            net.state_dict(),
            os.path.abspath(os.path.join(self.cfg.model_save_dir, "task_model.pth")),
        )
        print("data process over")
        return {"save_path": final_path}

    def train(self, net, criterion, optimizer, trainloader, epoch, train_layer):
        print("\nEpoch: %d" % epoch)
        net.train()
        train_loss = 0
        correct = 0
        total = 0
        mfm_pdata = []
        mfm_accuracies = []
        mfm_losses = []
        mfm_grads = []
        savepoints = np.random.choice(
            len(trainloader), self.num_metric_savepoints_per_epoch, replace=False
        )

        for batch_idx, (inputs, targets) in enumerate(trainloader):
            # if epoch < self.epoch and self.save_intermediate_weights and (epoch + 1) % (self.epoch // self.num_metric_savepoints) == 0 and len(trainloader) - batch_idx <= self.num_metric_savepoints_per_epoch:
            # if epoch < self.epoch and self.save_intermediate_weights and (epoch + 1) % (self.epoch // self.num_metric_savepoints) == 0:
            # if epoch < self.epoch and self.save_intermediate_weights and batch_idx in savepoints:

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

            if (
                (epoch < self.epoch or self.quick_save)
                and self.save_intermediate_weights
                and batch_idx in savepoints
            ):
                mfm_accuracies.append(torch.tensor([correct / total]))
                mfm_losses.append(torch.tensor([loss.item()]))

                temp_pdata = []
                temp_grad = []
                for name, parameter in net.named_parameters():
                    if name in train_layer:
                        temp_grad.append(parameter.grad.reshape(-1).data)
                        temp_pdata.append(parameter.reshape(-1).data)
                temp_pdata = torch.cat(temp_pdata, 0)
                temp_grad = torch.cat(temp_grad, 0)
                mfm_pdata.append(temp_pdata)
                mfm_grads.append(temp_grad)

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

        if (
            self.save_intermediate_weights
            and (
                (epoch < self.epoch and (epoch + 1) % (self.epoch // self.num_metric_savepoints) == 0)
                or self.quick_save
            )
        ):
            # if epoch < self.epoch and self.save_intermediate_weights:
            mfm_pdata = torch.stack(mfm_pdata)
            mfm_accuracies = torch.stack(mfm_accuracies)
            mfm_losses = torch.stack(mfm_losses)
            mfm_grads = torch.stack(mfm_grads)
            return mfm_pdata, mfm_accuracies, mfm_losses, mfm_grads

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
