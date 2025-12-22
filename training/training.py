import os
from typing import List

import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from torchmetrics import MetricCollection
from torchmetrics.classification import BinaryAccuracy, BinaryAUROC, BinaryConfusionMatrix
from torchmetrics.aggregation import SumMetric
from tqdm.auto import tqdm
from omegaconf import DictConfig

from models.CWBrainNet import CWBrainNet
from dataset.dataloader import continuous_mixup_data
from utils.lr_scheduler import Checkpoint, LRScheduler
from utils.logger import Logger


class Train:
    def __init__(
            self, cfg: DictConfig, iteration: int, fold: int,
            model: nn.Module, dataloaders: List[DataLoader], logger: Logger
    ) -> None:
        self.cfg = cfg
        self.iteration = iteration
        self.fold = fold
        self.model = model
        self.dataloaders = dataloaders
        self.logger = logger
        self.iter_path = os.path.join(cfg.path, f'Iter_{self.iteration + 1}')
        self.model_path = os.path.join(self.iter_path, f'iter{self.iteration + 1}_fold{self.fold + 1}_model.pt')
        self.current_step = 0

        os.makedirs(self.iter_path, exist_ok=True)
        self.logger.init_fold_logging(iteration=iteration, fold=fold)

    def train_per_epoch(self, dataloader, optimizer, lr_scheduler):
        self.model.train()
        train_loss_fn = SumMetric().cuda()
        train_acc_fn = BinaryAccuracy().cuda()

        for batch_x in tqdm(dataloader, leave=True,
                            bar_format="{l_bar}{bar:70}{r_bar}{bar:-70b}"):
            self.current_step += 1
            lr_scheduler.update(optimizer=optimizer, step=self.current_step)
            for key, value in batch_x.items():
                batch_x[key] = value.cuda()

            if self.cfg.training.mixup_data:
                batch_x['inputs'], batch_x['labels'] = continuous_mixup_data(batch_x['inputs'], y=batch_x['labels'])

            results = self.model(batch_x)
            optimizer.zero_grad()
            results['loss'].backward()
            optimizer.step()

            train_loss_fn.update(results['loss'].item())
            train_acc_fn.update(results['probs'], batch_x['labels'].argmax(dim=-1))

        train_results = {'loss': train_loss_fn.compute().item() / len(dataloader),
                         'acc': train_acc_fn.compute().item()}

        train_loss_fn.reset()
        train_acc_fn.reset()
        return train_results

    def evaluate(self, dataloader):
        self.model.eval()
        valid_loss_fn = SumMetric().cuda()
        valid_metrics = MetricCollection({
            'auc': BinaryAUROC(),
            'acc': BinaryAccuracy(),
            'mat': BinaryConfusionMatrix()
        }).cuda()

        with torch.no_grad():
            for batch_x in dataloader:
                for key, value in batch_x.items():
                    batch_x[key] = value.cuda()

                results = self.model(batch_x)

                valid_loss_fn.update(results['loss'].item())
                valid_metrics.update(results['probs'], batch_x['labels'].argmax(dim=-1))

        valid_result = valid_metrics.compute()
        TN, FP, FN, TP = valid_result['mat'].flatten().tolist()
        valid_results = {'loss': valid_loss_fn.compute().item() / len(dataloader),
                         'auc': valid_result['auc'].item(),
                         'acc': valid_result['acc'].item(),
                         'sen': TP / (TP + FN) if (TP + FN) != 0 else 0,
                         'spc': TN / (TN + FP) if (TN + FP) != 0 else 0}
        valid_metrics.reset()
        valid_loss_fn.reset()
        return valid_results

    def test(self, dataloader):
        checkpoint = torch.load(self.model_path)
        self.model.load_state_dict(checkpoint['model'])

        final_results = self.evaluate(dataloader)
        self.logger.log_fold(iteration=self.iteration, fold=self.fold,
                             final_results=final_results)
        return final_results

    def train(self):
        self.current_step = 0
        optimizer = optim.Adam(self.model.parameters(), lr=self.cfg.optimizer.lr,
                               weight_decay=self.cfg.optimizer.weight_decay)
        lr_schedulers = LRScheduler(cfg=self.cfg, optimizer_cfg=self.cfg.optimizer)
        check_epoch = Checkpoint(patience=self.cfg.training.patience)

        for epoch in range(self.cfg.training.train_epochs):
            print(f"Iter{self.iteration+1} / Fold{self.fold+1} | Epoch[{epoch + 1}/{self.cfg.training.train_epochs}] ========================")

            train_results = self.train_per_epoch(self.dataloaders[0], optimizer, lr_schedulers)
            valid_results = self.evaluate(self.dataloaders[1])
            test_results = self.evaluate(self.dataloaders[2])

            self.logger.log_epoch(epoch, train_results, valid_results, test_results)
            check_epoch(valid_results['auc'], epoch, optimizer, lr_schedulers, self.model, self.model_path)

            if check_epoch.early_stop:
                print("Early stopping")
                break

        final_results = self.test(self.dataloaders[2])
        return final_results


def build_model(cfg: DictConfig) -> nn.Module:
    model = CWBrainNet(cfg).cuda()

    total_params = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        param = parameter.numel()
        total_params += param
    print(f"Total Trainable Params: {total_params:,}")

    return model
