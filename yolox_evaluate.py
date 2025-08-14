import random
import warnings
from loguru import logger
from dataclasses import dataclass
from typing import Literal
from pathlib import Path
import tyro

import torch
import torch.backends.cudnn as cudnn

from yolox.core import launch
from yolox.exp import Exp, get_exp
from yolox.utils import (
    configure_module,
    configure_nccl,
    configure_omp,
    get_num_devices,
    get_model_info,
    adjust_status,
)


@dataclass
class Args:
    """YOLOX COCO evaluation script"""

    exp_file: Path
    """Path to experiment file"""
    checkpoint: Path
    """Path to model checkpoint file"""
    dataset: Literal["val", "test"] = "val"
    """Dataset to test on"""
    fp16: bool = False
    """Half precision"""
    batch_size: int = 16
    """Evaluation batch size"""
    device: Literal["cuda"] = "cuda"
    """Only cuda GPU supported"""


def evaluate(exp: Exp, args: Args):
    if exp.seed is not None:
        random.seed(exp.seed)
        torch.manual_seed(exp.seed)
        cudnn.deterministic = True
        warnings.warn(
            "You have chosen to seed training. This will turn on the CUDNN deterministic setting, "
            "which can slow down your training considerably! You may see unexpected behavior "
            "when restarting from checkpoints."
        )

    # set environment variables for distributed training
    configure_nccl()
    configure_omp()
    cudnn.benchmark = True

    testdev = False
    if args.dataset == "test":
        testdev = True

    model = exp.get_model()
    logger.info("Loading checkpoint...")
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    # load the model state dict
    model.load_state_dict(ckpt["model"])
    logger.info("Checkpoint loaded")
    model.to(args.device)

    evaluator = exp.get_evaluator(
        args.batch_size, is_distributed=False, testdev=testdev
    )

    with adjust_status(model, training=False):
        ap50_95, ap50, summary = exp.eval(
            model, evaluator, is_distributed=False, half=args.fp16
        )

    logger.info(
        f"Evaluation on {args.dataset} set:\nAP50: {ap50}\nAP50-95: {ap50_95}\nSummary:\n {summary}"
    )


if __name__ == "__main__":
    configure_module()
    args = tyro.cli(Args)
    exp = get_exp(args.exp_file)

    num_gpu = get_num_devices()

    launch(
        evaluate,
        num_gpu,
        1,
        0,
        backend="nccl",
        dist_url="auto",
        args=(exp, args),
    )
