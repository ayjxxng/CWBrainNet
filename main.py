import gc
import pickle

import numpy as np
import torch
import hydra
from omegaconf import DictConfig

from dataset.dataloader import init_dataloader
from utils.utils import init_setting, seed_setting
from training.training import build_model, Train
from utils.logger import Logger


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    init_setting(cfg)

    dataset = dict(np.load(cfg.dataset.data_path, allow_pickle=True))
    with open(cfg.dataset.idx_path, "rb") as f:
        fold_idx = pickle.load(f)

    logger = Logger(cfg)
    logger.init_logging()

    iter_nums = list(cfg.iter_num) if cfg.iter_num else range(cfg.n_iter)
    for iteration in iter_nums:
        seed_setting(cfg)
        print(f"<<<<<<<<<<<<< Iter [{iteration + 1}/{cfg.n_iter}] >>>>>>>>>>>>>")
        logger.init_iter_logging(iteration)

        iter_results = []
        fold_nums = list(cfg.fold_num) if cfg.fold_num else range(cfg.n_fold)
        for fold in fold_nums:
            seed_setting(cfg)
            print(f"------- Fold [{fold + 1}/{cfg.n_fold}] Iter [{iteration + 1}/{cfg.n_iter}] -------")

            dataloaders = init_dataloader(cfg, iteration, fold, fold_idx, dataset)
            model = build_model(cfg)

            train_model = Train(cfg, iteration, fold, model, dataloaders, logger)
            final_results = train_model.train()
            iter_results.append(final_results)

            gc.collect()
            torch.cuda.empty_cache()

        logger.log_iter(iteration, iter_results)
        gc.collect()
        torch.cuda.empty_cache()

    logger.log_avg()
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
