import yaml
from pathlib import Path
from ConfigSpace import (
    ConfigurationSpace,
    Integer,
    Float,
    Categorical,
    Constant,
    Configuration,
)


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
            "max_epoch": Integer(
                "max_epoch", (1, 30), default=30
            ),  # maybe has to be excluded without sweeper
            "scheduler": Categorical(
                "scheduler",
                [
                    "cos",
                    "warmcos",
                    "yoloxwarmcos",
                ],  # "yoloxsemiwarmcos", "multistep" not working
                default="yoloxwarmcos",
            ),
            "warmup_epochs": Integer(
                "warmup_epochs", (0, 5), default=1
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


def line_prepender(filename, line):
    with open(filename, "r+") as f:
        content = f.read()
        f.seek(0, 0)
        f.write(line.rstrip("\r\n") + "\n" + content)


def save_config_space(config_space: ConfigurationSpace, config_dir: Path, name: str):
    space_dict = config_space.to_serialized_dict()

    # to hydra yaml
    yaml_dict = {"hyperparameters": {}}
    for hp in space_dict["hyperparameters"]:
        hp_dict = {
            "type": hp["type"],
            # replacing default values by pattern matching
            "default_value": f"${{{hp['name']}}}",
            "meta": hp["meta"],
        }
        if hp["type"] == "categorical":
            hp_dict["choices"] = hp["choices"]
        elif hp["type"] in ["uniform_float", "uniform_int"]:
            hp_dict["lower"] = hp["lower"]
            hp_dict["upper"] = hp["upper"]
            hp_dict["log"] = hp["log"]
        yaml_dict["hyperparameters"][hp["name"]] = hp_dict

    # saving default config
    defaults_file = config_dir / "target_function" / f"{name}.yaml"
    defaults = dict(config_space.get_default_configuration())
    defaults["hyperparameters"] = list(defaults.keys())
    with open(defaults_file, "w") as f:
        yaml.dump(defaults, f)
    # add directive so that entries are global in config system
    line_prepender(defaults_file, "# @package _global_")

    # saving search space
    with open(config_dir / "search_space" / f"{name}.yaml", "w") as f:
        yaml.dump(yaml_dict, f)


if __name__ == "__main__":
    config_space = get_config_space(42)
    save_config_space(config_space, Path("config/hpo"), "mf_smac")
