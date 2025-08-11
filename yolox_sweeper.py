from typing import Optional
import json
import yaml
from pathlib import Path
import random
from dataclasses import dataclass
import logging
from datetime import datetime

import torch
import torch.distributed as dist
import numpy as np

from yolox.core import Trainer
from yolox.exp import Exp
from yolox.utils import adjust_status, is_parallel

import hydra

log = logging.getLogger(__name__)


@dataclass
class Args:
    # YOLOX arguments
    fp16: bool = True
    "Enable mixed precision training"
    occupy: bool = False
    "If True, all needed VRAM is occupied at beginning"
    cache: bool = False
    "If true all images are loaded into RAM"
    batch_size: int = 0
    "Here for compatibility. Set automatically"
    logger: str = "tensorboard"
    "Which logger should be used for yolox runs (only tensorboard supported)"
    resume: bool = False
    ckpt: Optional[str] = None


class SmacExp(Exp):
    def __init__(self, hp_config: dict, data_config: dict, seed: int, epochs: int):
        super().__init__()
        self.timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.exp_name = f"yolox_run"

        # setting hyperparameters of experiment based on config
        self.batch_size = 0
        for hyperparameter, value in dict(hp_config).items():
            if hasattr(self, hyperparameter):
                self.__setattr__(hyperparameter, value)
            else:
                raise ValueError(f"Unsupported Hyperparameter: {hyperparameter}")

        self.max_epoch = epochs
        self.input_size = (self.input_size * 32, self.input_size * 32)
        self.test_size = self.input_size  # not in smac_v1 run
        self.width /= 8

        self.train_ann = f"train_batch_400_absent_{data_config['seed']}.json"
        self.val_ann = f"val_batch_400_absent_{data_config['seed']}.json"
        self.test_ann = f"test_batch_400_absent_{data_config['seed']}.json"

        self.seed = seed

        self.num_classes = data_config["num_classes"]
        self.data_dir = data_config["data_dir"]
        self.print_interval = 500
        self.eval_interval = 10
        self.save_history_ckpt = False
        self.output_dir = "."

        self.data_num_workers = data_config["num_workers"]

        with open(f"{self.data_dir}/annotations/{self.test_ann}") as f:
            categories = json.load(f)["categories"]
            self.classes = []
            for cat in categories:
                self.classes.append(cat["name"])

    def get_trainer(self, args):
        trainer = SmacTrainer(self, args)
        return trainer

    def get_data_loader(
        self, batch_size, is_distributed, no_aug=False, cache_img=False
    ):
        from yolox.data import (
            COCODataset,
            TrainTransform,
            YoloBatchSampler,
            DataLoader,
            InfiniteSampler,
            MosaicDetection,
            worker_init_reset_seed,
        )
        from yolox.utils import wait_for_the_master

        with wait_for_the_master():
            dataset = COCODataset(
                data_dir=self.data_dir,
                json_file=self.train_ann,
                name="frames",
                img_size=self.input_size,
                preproc=TrainTransform(
                    max_labels=50, flip_prob=self.flip_prob, hsv_prob=self.hsv_prob
                ),
                cache=cache_img,
            )

        dataset = MosaicDetection(
            dataset,
            mosaic=not no_aug,
            img_size=self.input_size,
            preproc=TrainTransform(
                max_labels=120, flip_prob=self.flip_prob, hsv_prob=self.hsv_prob
            ),
            degrees=self.degrees,
            translate=self.translate,
            mosaic_scale=self.mosaic_scale,
            mixup_scale=self.mixup_scale,
            shear=self.shear,
            enable_mixup=self.enable_mixup,
            mosaic_prob=self.mosaic_prob,
            mixup_prob=self.mixup_prob,
        )

        self.dataset = dataset

        if is_distributed:
            batch_size = batch_size // dist.get_world_size()

        sampler = InfiniteSampler(len(self.dataset), seed=self.seed if self.seed else 0)

        batch_sampler = YoloBatchSampler(
            sampler=sampler,
            batch_size=batch_size,
            drop_last=False,
            mosaic=not no_aug,
        )

        dataloader_kwargs = {"num_workers": self.data_num_workers, "pin_memory": True}
        dataloader_kwargs["batch_sampler"] = batch_sampler

        # Make sure each process has different random seed, especially for 'fork' method.
        # Check https://github.com/pytorch/pytorch/issues/63311 for more details.
        dataloader_kwargs["worker_init_fn"] = worker_init_reset_seed

        train_loader = DataLoader(self.dataset, **dataloader_kwargs)
        return train_loader

    def get_eval_loader(self, batch_size, is_distributed, testdev=False, legacy=False):
        from yolox.data import COCODataset, ValTransform

        valdataset = COCODataset(
            data_dir=self.data_dir,
            json_file=self.val_ann if not testdev else self.test_ann,
            name="frames" if not testdev else "frames",
            img_size=self.test_size,
            preproc=ValTransform(legacy=legacy),
        )

        if is_distributed:
            batch_size = batch_size // dist.get_world_size()
            sampler = torch.utils.data.distributed.DistributedSampler(
                valdataset, shuffle=False
            )
        else:
            sampler = torch.utils.data.SequentialSampler(valdataset)

        dataloader_kwargs = {
            "num_workers": self.data_num_workers,
            "pin_memory": True,
            "sampler": sampler,
        }
        dataloader_kwargs["batch_size"] = batch_size
        val_loader = torch.utils.data.DataLoader(valdataset, **dataloader_kwargs)

        return val_loader


class SmacTrainer(Trainer):
    def __init__(self, exp: SmacExp, args):
        super().__init__(exp, args)


def get_hp(hydra_cfg) -> dict:
    return {hp: hydra_cfg[hp] for hp in hydra_cfg["hyperparameters"]}


config_path = "config/hpo"
config_name = "smac_sweeper"


@hydra.main(config_path=config_path, config_name=config_name, version_base="1.1")
def train(hydra_config: dict) -> float:
    args = Args()  # to match yolox api
    log.info(f"{hydra_config=}")

    try:
        random.seed(hydra_config["seed"])
        torch.manual_seed(hydra_config["seed"])

        exp = SmacExp(
            get_hp(hydra_config),
            hydra_config["data"],
            hydra_config["seed"],
            epochs=round(hydra_config["max_epoch"]),
        )
        args.batch_size = exp.batch_size
        args.experiment_name = exp.exp_name

        trainer = exp.get_trainer(args)
        trainer.train()

        if trainer.use_model_ema:
            evalmodel = trainer.ema_model.ema
        else:
            evalmodel = trainer.model
            if is_parallel(evalmodel):
                evalmodel = evalmodel.module

        with adjust_status(evalmodel, training=False):
            ap50_95, ap50, summary = exp.eval(
                evalmodel, trainer.evaluator, trainer.is_distributed
            )

        log.info(f"Summary of trial: {summary}")

        return 1 - ap50  # the smaller the better
    except Exception as e:
        log.error(
            f"An error occurred during setup, training or evaluation of a model. Continue with next experiment... \n\n {e} \n\n"
        )
        return np.inf


if __name__ == "__main__":
    log.info("Lets start optimizing...")
    train()
