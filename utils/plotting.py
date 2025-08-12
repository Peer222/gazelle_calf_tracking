from typing import Iterable, Optional, List, Tuple, Dict
from pathlib import Path
import itertools
from dataclasses import dataclass

import tyro

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from .data import GazelleCalfDataset


class Color:
    BLACK = (0, 0, 0)
    BLUE = (55 / 256, 88 / 256, 136 / 256)
    RED = (161 / 256, 34 / 256, 0)
    GREEN = (141 / 256, 201 / 256, 20 / 256)  # (0, 124/256, 6/256)
    YELLOW = (227 / 256, 193 / 256, 0)
    LIGHT_GREY = (230 / 256, 230 / 256, 230 / 256)
    GREY = (200 / 256, 200 / 256, 200 / 256)


def repeat_values(values: Iterable, repetitions: int):
    repeated_values = []
    for r in range(repetitions):
        repeated_values += list(values)
    return repeated_values


def plot_data_course(
    dataset: GazelleCalfDataset,
    columns: List[str],
    meta_data_label: str,
    output_fp: Optional[Path],
    ylim: Tuple[float, float] = (-0.1, 1.1),
    fps: int = 2,
    line_style: str = "-",
):
    assert len(ylim) == 2, "Ylim needs a bottom and a top value"

    data = pd.merge(
        dataset.frames,
        dataset.annotations,
        left_on="id",
        right_on="frame_id",
        how="outer",
    )[columns]

    time_series = list(np.arange(len(data)) / fps)
    meta_data = data[meta_data_label]
    pruned_data = data.loc[:, data.columns != meta_data_label]

    data_melted = pruned_data.melt(var_name="Label", value_name="Value")
    data_melted[meta_data_label] = repeat_values(meta_data, len(pruned_data.columns))
    data_melted["Time"] = repeat_values(time_series, len(pruned_data.columns))

    plt.figure(figsize=(18, 7))
    sns.set_palette("dark")
    ax = sns.lineplot(
        data_melted, x="Time", y="Value", hue="Label", linestyle=line_style
    )

    # plot makeup
    sns.despine(left=True, bottom=True)
    ax.grid(True, color=Color.LIGHT_GREY)
    ax.set_ylim(ymin=ylim[0], ymax=ylim[1])

    # adding additional background colors
    bg_colors = itertools.cycle(sns.color_palette("Set2"))
    min = 0
    max = 0
    prev_value = None
    for value in meta_data:
        if value != prev_value:
            bg_color = next(bg_colors)
            ax.axvspan(xmin=min, xmax=max, facecolor=bg_color, alpha=0.3)
            prev_value = value
            min = max
        max += 1 / fps
    bg_color = next(bg_colors)
    ax.axvspan(xmin=min, xmax=max, facecolor=bg_color, alpha=0.3)

    if output_fp:
        plt.savefig(output_fp, dpi=300)


def plot_attribute_abundance(
    dataset: GazelleCalfDataset, columns: List[str], output_fp: Optional[Path], include_absent: bool = True
):
    data = pd.merge(
        dataset.frames,
        dataset.annotations,
        left_on="id",
        right_on="frame_id",
        how="outer",
    )[columns]
    data_melted = data.melt(var_name="Attribute", value_name="Value")
    counts = data_melted.value_counts(sort=False, dropna=False).reset_index()

    total = len(dataset)  # counts[counts["Attribute"] == columns[0]]["count"].sum()
    absent_count = counts[counts["Value"].isna()]["count"].iloc[0]

    # TODO attributes without occurence are missing
    counts = counts[counts["Value"] == True][["Attribute", "count"]].rename(
        {"count": "Count"}, axis=1
    )

    if include_absent:
        df = pd.DataFrame(
            [
                {
                    "Attribute": "absent",
                    "Count": absent_count,
                }
            ]
        )
        counts = pd.concat([counts, df])

    plt.figure(figsize=(12, 7))
    ax = sns.barplot(counts, x="Attribute", y="Count")
    ax.axhline(total, label="Total")
    plt.tight_layout()

    # plot makeup
    sns.despine(left=True, bottom=True)
    ax.grid(True, color=Color.LIGHT_GREY)

    if output_fp:
        plt.savefig(output_fp, dpi=300)
        plt.close()


def plot_metric_course(
    gt_data: Iterable,
    prediction_data: Iterable,
    meta_data: Optional[Iterable],
    output_fp: Optional[Path],
    x_label: str,
    y_label: str,
    legend: Dict[str, str],
    ylim: Tuple[float, float] = (-1.2, 1.2),
    fps: int = 2,
    line_style: str = "-",
):
    assert (
        len(gt_data) == len(prediction_data) == len(meta_data)
    ), "All data needs same length"
    assert len(ylim) == 2, "Ylim needs a bottom and a top value"

    time_series = list(np.arange(len(gt_data)) / fps)
    gt_names = [legend["gt"] for _ in range(len(gt_data))]
    pred_names = [legend["pred"] for _ in range(len(gt_data))]

    plt.figure(figsize=(18, 7))

    legend_title = legend.get("title", "Data")
    data = pd.DataFrame(
        {
            y_label: list(gt_data) + list(prediction_data),
            x_label: time_series + time_series,
            legend_title: gt_names + pred_names,
        }
    )
    sns.set_palette("dark")
    ax = sns.lineplot(
        data, x=x_label, y=y_label, hue=legend_title, linestyle=line_style
    )

    # plot makeup
    sns.despine(left=True, bottom=True)
    ax.grid(True, color=Color.LIGHT_GREY)
    ax.set_ylim(ymin=ylim[0], ymax=ylim[1])

    # adding additional background colors
    if meta_data:
        bg_colors = itertools.cycle(sns.color_palette("Set2"))
        min = 0
        max = 0
        prev_value = None
        for value in meta_data:
            if value != prev_value:
                bg_color = next(bg_colors)
                ax.axvspan(xmin=min, xmax=max, facecolor=bg_color, alpha=0.3)
                prev_value = value
                min = max
            max += 1 / fps
        bg_color = next(bg_colors)
        ax.axvspan(xmin=min, xmax=max, facecolor=bg_color, alpha=0.3)

    plt.tight_layout()

    if output_fp:
        fig = ax.get_figure()
        fig.savefig(output_fp, dpi=300)
        plt.close()


if __name__ == "__main__":
    @dataclass
    class Args:
        seed: int = 0
        "dataset seed"
        split_batch_size: int = 400
        "size of cohesive video chunks used for dataset split"
        font_scale: int = 3

    args = tyro.cli(Args)

    sns.set_theme(context="paper", style="white", font_scale=args.font_scale)

    result_dir = Path(f"results/data/batch_{args.split_batch_size}_{args.seed}")
    result_dir.mkdir(exist_ok=True)
    val_dataset = GazelleCalfDataset(split="val", seed=args.seed, split_batch_size=args.split_batch_size)
    test_dataset = GazelleCalfDataset(split="test", seed=args.seed, split_batch_size=args.split_batch_size)
    train_dataset = GazelleCalfDataset(split="train", seed=args.seed, split_batch_size=args.split_batch_size)
    complete_dataset = GazelleCalfDataset(split="all", seed=args.seed, split_batch_size=args.split_batch_size)

    for attribute in val_dataset.situation_attributes:
        plot_data_course(
            val_dataset,
            [attribute, "video"],
            "video",
            result_dir / f"val_{attribute}_course.jpg",
        )
        plot_data_course(
            test_dataset,
            [attribute, "video"],
            "video",
            result_dir / f"test_{attribute}_course.jpg",
        )
        plot_data_course(
            train_dataset,
            [attribute, "video"],
            "video",
            result_dir / f"train_{attribute}_course.jpg",
        )
        plot_data_course(
            complete_dataset,
            [attribute, "video"],
            "video",
            result_dir / f"complete_{attribute}_course.jpg",
        )

    plot_attribute_abundance(
        val_dataset,
        ["alone", "following", "in_company", "is_drinking"],
        result_dir / "val_attribute_abundance.jpg",
        False,
    )
    plot_attribute_abundance(
        val_dataset,
        ["occluded", "truncated"],
        result_dir / "val_vis_attribute_abundance.jpg",
    )

    plot_attribute_abundance(
        test_dataset,
        ["alone", "following", "in_company", "is_drinking"],
        result_dir / "test_attribute_abundance.jpg",
        False,
    )
    plot_attribute_abundance(
        test_dataset,
        ["occluded", "truncated"],
        result_dir / "test_vis_attribute_abundance.jpg",
    )

    plot_attribute_abundance(
        train_dataset,
        ["alone", "following", "in_company", "is_drinking"],
        result_dir / "train_attribute_abundance.jpg",
        False,
    )
    plot_attribute_abundance(
        train_dataset,
        ["occluded", "truncated"],
        result_dir / "train_vis_attribute_abundance.jpg",
    )
    plot_attribute_abundance(
        complete_dataset,
        ["alone", "following", "in_company", "is_drinking"],
        result_dir / "complete_attribute_abundance.jpg",
        False,
    )
    plot_attribute_abundance(
        complete_dataset,
        ["occluded", "truncated"],
        result_dir / "complete_vis_attribute_abundance.jpg",
    )
    # plot_metric_course([1,1,1,1,0,0,0,0,1,1,1,1], [0, 0.5, 0.7, 0.8, 0.9, 0.9, 0.1, 0.2, 0.2, -.3, -.4, 0], [0,0,2,2,2,2,1,1,1,1,1,1], "test_plot.jpg", x_label="Time (s)", y_label="test", legend={"gt": "In Company", "pred": "Prediction", "meta": "Video"}, line_style="-")
