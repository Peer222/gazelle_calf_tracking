from typing import Iterable
from pathlib import Path
import itertools

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


class Color:
    BLACK = (0,0,0)
    BLUE = (55/256, 88/256, 136/256)
    RED = (161/256, 34/256, 0)
    GREEN = (141/256, 201/256, 20/256) #(0, 124/256, 6/256)
    YELLOW = (227/256, 193/256, 0)
    LIGHT_GREY = (240/256, 240/256, 240/256)
    GREY = (200/256, 200/256, 200/256)


def plot_metric_course(gt_data: Iterable, predicted_data: Iterable, meta_data: Iterable | None, output_fp: Path | None, x_label: str, y_label: str, legend: dict[str, str], ylim: tuple[float, float] = (-1.5, 1.5), fps: int = 2, line_style: str = ""):
    assert len(gt_data) == len(predicted_data) == len(meta_data), "All data needs same length"
    assert len(ylim) == 2, "Ylim needs a bottom and a top value"

    time_series = list(np.arange(len(gt_data)) / fps)
    gt_names = [legend["gt"] for _ in range(len(gt_data))]
    pred_names = [legend["pred"] for _ in range(len(gt_data))]

    legend_title = legend.get("title", "Data")
    data = pd.DataFrame({
        y_label: list(gt_data) + list(predicted_data),
        x_label: time_series + time_series,
        legend_title: gt_names + pred_names,
    })
    sns.set_palette("dark")
    ax = sns.lineplot(data, x=x_label, y=y_label, hue=legend_title, marker="o", linestyle=line_style)

    # plot makeup
    sns.despine(left=True, bottom=True)
    ax.grid(True, color=Color.LIGHT_GREY)
    ax.set_ylim(ymin=ylim[0], ymax=ylim[1])

    # adding additional background colors
    if meta_data:
        data["background"] = list(meta_data) + list(meta_data)
        ranges = data.groupby('background')[x_label].agg(['min', 'max'])
        prev_value = None
        bg_colors = itertools.cycle(sns.color_palette("Set2"))
        for meta_value, row in ranges.iterrows():
            if meta_value != prev_value:
                prev_value = meta_value
                bg_color = next(bg_colors)
            ax.axvspan(xmin=row['min'], xmax=row['max'], facecolor=bg_color, alpha=0.3)

    if output_fp:
        fig = ax.get_figure()
        fig.savefig(output_fp, dpi=300) 


if __name__ == "__main__":
    plot_metric_course([1,1,1,1,0,0,0,0,1,1,1,1], [0, 0.5, 0.7, 0.8, 0.9, 0.9, 0.1, 0.2, 0.2, -.3, -.4, 0], [0,0,2,2,2,2,1,1,1,1,1,1], "test_plot.jpg", x_label="Time (s)", y_label="test", legend={"gt": "In Company", "pred": "Prediction", "meta": "Video"}, line_style="-")
