from ConfigSpace import ConfigurationSpace, Integer, Float, Categorical, Configuration


def get_config_space(seed: int):
    return ConfigurationSpace(
        name="yolox_multi_fidelity",
        seed=seed,
        space={
            # defaults from yolox-m
            # data
            # "filter_occluded": Categorical("filter_occluded", [True, False], default=False),
            # "filter_truncated": Categorical("filter_truncated", [True, False], default=False),
            # network architecture
            "depth": Float("depth", (0.1, 1.0), default=0.67),
            "width": Integer(
                "width", (1, 8), default=6, meta={"factor": 1 / 8}
            ),  # divided by 8 to prevent shape mismatch errors
            "input_size": Integer(
                "input_size", (8, 32), default=20, meta={"factor": 32}
            ),  # multiplied by 32 to prevent shape mismatch errors (256 - 1024)
            "act": Categorical("act", ["silu", "relu", "lrelu"], default="silu"),
            # training parameters
            "ema": Categorical(
                "ema", [True, False], default=True
            ),  # smoothing by applying exponential moving average to weights
            "batch_size": Integer("batch_size", (1, 32), default=16),
            "basic_lr_per_img": Float(
                "basic_lr_per_img", (1.0e-5, 1.0), default=0.01 / 32.0, log=True
            ),  # / 64.0
            "min_lr_ratio": Float("min_lr_ratio", (0.0, 1.0), default=0.05),
            # "max_epoch": Integer("max_epoch", (1, 100), default=50),
            "scheduler": Categorical(
                "scheduler",
                ["cos", "warmcos", "yoloxwarmcos", "yoloxsemiwarmcos", "multistep"],
                default="yoloxwarmcos",
            ),
            "warmup_epochs": Integer(
                "warmup_epochs", (1, 5), default=1
            ),  # 5 # TODO check if it should be adapted to budget
            # transformations
            "no_aug_epochs": Integer(
                "no_aug_epochs", (0, 5), default=1
            ),  # 15 # TODO check if it should be adapted to budget
            "mosaic_prob": Float("mosaic_prob", (0.0, 1.0), default=1.0),
            "mixup_prob": Float("mixup_prob", (0.0, 1.0), default=1.0),
            "hsv_prob": Float("hsv_prob", (0.0, 1.0), default=1.0),
            # evaluation parameters
            "nmsthre": Float(
                "nmsthre", (0.0, 1.0), default=0.65
            ),  # non maximum surpression threshold
            "test_conf": Float("test_conf", (0.0, 1.0), default=0.01),
        },
    )


if __name__ == "__main__":
    cfg = get_config_space(42).sample_configuration(1)
    print(cfg)
