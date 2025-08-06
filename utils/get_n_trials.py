import yaml
from pathlib import Path
import tyro
from dataclasses import dataclass

from smac.intensifier.hyperband_utils import get_n_trials_for_hyperband_multifidelity


@dataclass
class Args:
    timestamp: str
    config_path: Path = Path("config/hpo/smac_sweeper.yaml")
    output_dir: Path = Path("results/sweep")
    output_file: str = "n_trials"


def get_n_trials(min_budget: int, max_budget: int, total_budget: int, eta: int):
    n_trials = get_n_trials_for_hyperband_multifidelity(
        total_budget=total_budget,
        min_budget=min_budget,
        max_budget=max_budget,
        eta=eta,
        print_summary=True,
    )
    return n_trials


if __name__ == "__main__":
    args = tyro.cli(Args)

    with open(args.config_path, "r") as cfg_file:
        cfg = yaml.safe_load(cfg_file)
        total_budget = cfg["total_budget"]
        smac_cfg = cfg["hydra"]["sweeper"]["sweeper_kwargs"]["optimizer_kwargs"]
        n_trials = get_n_trials(
            smac_cfg["scenario"]["min_budget"],
            smac_cfg["scenario"]["max_budget"],
            total_budget,
            smac_cfg["intensifier"]["eta"],
        )
    output_dir = args.output_dir / args.timestamp
    output_dir.mkdir()

    with open(output_dir / args.output_file, "w") as f:
        f.write(str(n_trials))
