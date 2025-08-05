from typing import Optional
import json
import random
import warnings
from dataclasses import dataclass
import tyro
from loguru import logger
from datetime import datetime
from copy import deepcopy
from pathlib import Path

import torch
import torch.distributed as dist
import torch.backends.cudnn as cudnn

from dask_jobqueue import SLURMCluster


from yolox.core import Trainer
from yolox.exp import Exp
from yolox.utils import configure_module, adjust_status, is_parallel

from smac import MultiFidelityFacade, RunHistory, Scenario
from smac.intensifier.hyperband_utils import get_n_trials_for_hyperband_multifidelity

from config.hpo import multi_fidelity_smac


timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")


@dataclass
class Args:
    experiment_name: str = "smac_yolox_run"
    min_budget: int = 1
    "Minimum budget/epochs per trial in multi fidelity optimization"
    max_budget: int = 30
    "Maximum budget/epochs per trial in multi fidelity optimization"
    total_budget: int = 320
    "Overall budget for complete smac run"
    eta: int = 3
    "Number of stages for hyperband"
    seed: int = 42
    "Experiment Seed"
    result_dir: Path = Path("results/smac") / timestamp
    "Directory in which all results are stored"

    distributed: bool = False
    "Whether to use distributed workers on multiple GPUs or not"
    num_workers: int = 4
    "Number of dask workers/ jobs to start on cluster"
    slurm_account: str = "nhwp25179"
    "Slurm account name of executing user"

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


# here because args need to be global
args = tyro.cli(Args)


class SmacExp(Exp):
    def __init__(
        self, config: multi_fidelity_smac.Configuration, seed: int, epochs: int
    ):
        super().__init__()
        self.timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.exp_name = f"{args.experiment_name}_{self.timestamp}"  # TODO set name depending on config and run number

        # setting hyperparameters of experiment based on config
        self.batch_size = 0
        for hyperparameter, value in dict(config).items():
            if hasattr(self, hyperparameter):
                self.__setattr__(hyperparameter, value)
            else:
                raise ValueError(f"Unsupported Hyperparameter: {hyperparameter}")

        self.max_epoch = epochs
        self.input_size = (self.input_size * 32, self.input_size * 32)
        self.width /= 8

        dataset_seed = 42
        self.train_ann = f"train_batch_400_{dataset_seed}.json"
        self.val_ann = f"val_batch_400_{dataset_seed}.json"
        self.test_ann = f"test_batch_400_{dataset_seed}.json"

        self.seed = seed

        self.num_classes = 4
        self.data_dir = "data/gazelle_calf_coco"
        self.print_interval = 500
        self.eval_interval = 10
        self.save_history_ckpt = False
        self.output_dir = str(args.result_dir / "yolox_outputs")

        self.data_num_workers = 2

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


def check_cuda():
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    logger.info(f"CUDA device count: {torch.cuda.device_count()}")
    logger.info(
        f"Device name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}"
    )


# @logger.catch
def train(
    config: multi_fidelity_smac.Configuration,
    seed: int,
    budget: int = 30,
    args: Args = args,
) -> float:
    check_cuda()
    random.seed(seed)
    torch.manual_seed(seed)

    args = deepcopy(args)
    logger.info(f"{config=}")
    exp = SmacExp(config, seed, epochs=round(budget))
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

    logger.info(f"Summary of trial: {summary}")

    return 1 - ap50  # the smaller the better


# @logger.catch
def run_smac(args: Args):
    min_budget = args.min_budget
    max_budget = args.max_budget
    eta = args.eta

    n_trials = get_n_trials_for_hyperband_multifidelity(
        total_budget=args.total_budget,
        min_budget=min_budget,
        max_budget=max_budget,
        eta=eta,
        print_summary=True,
    )

    config_space = multi_fidelity_smac.get_config_space(args.seed)
    config_space.to_json(args.result_dir / "config_space.json", indent=2)

    scenario = Scenario(
        config_space,
        deterministic=True,
        n_trials=n_trials,
        min_budget=min_budget,
        max_budget=max_budget,
        use_default_config=True,
        seed=args.seed,
    )

    if args.distributed:
        (args.result_dir / "slurm_logs").mkdir()
        cluster = SLURMCluster(
            account=args.slurm_account,
            walltime="06:00:00",  # 6 hours
            cores=1,
            memory="24G",
            # processes=1,
            nanny=False,
            log_directory=args.result_dir / "dask_logs",
            job_script_prologue=[
                "set +e",
                "module load Miniconda3",
                # "module load cuda/12.6",
                "conda activate ml_yolox_smac",
                "echo CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES",
                "nvidia-smi",
                "echo 'Launching dask-worker...'",
            ],
            job_extra_directives=[
                "--partition=ai",
                "--gres=gpu:1",
                "--exclude=ai-n002",
                f"--output={str(args.result_dir / 'slurm_logs')}/%x-%j.out",
            ],
        )
        cluster.scale(jobs=args.num_workers)

        logger.info(cluster.job_script())

        client = cluster.get_client()
    else:
        client = None

    smac = MultiFidelityFacade(
        scenario,
        train,
        overwrite=True,
        intensifier=MultiFidelityFacade.get_intensifier(scenario=scenario, eta=eta),
        dask_client=client,
    )

    incumbent = smac.optimize()

    logger.info(f"{incumbent=}")
    logger.info(f"{smac.runhistory=}")
    smac.runhistory.save(args.result_dir / "runhistory.json")
    torch.save(incumbent, args.result_dir / "incumbent")


if __name__ == "__main__":
    cudnn.deterministic = True
    """
    warnings.warn(
        "You have chosen to seed training. This will turn on the CUDNN deterministic setting, "
        "which can slow down your training considerably! You may see unexpected behavior "
        "when restarting from checkpoints."
    )
    """
    # set environment variables for distributed training
    cudnn.benchmark = True

    configure_module()
    args.result_dir.mkdir()
    run_smac(args)
