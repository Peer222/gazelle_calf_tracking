import tyro
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal
from tqdm import tqdm

import pandas as pd
import torch
import clip
import PIL

import utils.data as data
import utils.plotting as plotting


device = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class Args:
    prompt: str
    """Text prompt for logit comparison"""
    dataset_split: Literal["train", "val", "test"] = "val"
    """Split of GazelleCalfDataset to use"""
    result_dir: Path = Path("results/zero_shot_clip/similarity")
    """Directory in which results are stored"""
    data_class: Literal["alone", "following", "in_company", "is_drinking"] = (
        "is_drinking"
    )
    """Data class to compare against"""


def run_clip_similarity(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    prompt: str,
    data_class: str,
    result_dir: Path,
):
    gt_index = dataloader.dataset.situation_attributes.index(data_class)
    cosine_similarity = torch.nn.CosineSimilarity(dim=1, eps=1e-6)

    gt_data = []
    prediction_data = []
    video_data = []
    with torch.no_grad():
        text_tokens = clip.tokenize(prompt).to(device)
        text_features = model.encode_text(text_tokens)

        for data in tqdm(dataloader):
            img, bbox, situation_attributes, occluded, truncated, video_id = data
            img_features = model.encode_image(img.to(device))
            try:
                gt_data.append(situation_attributes[0, 0, gt_index].item())
            except:
                gt_data.append(-1)
            video_data.append(video_id.item())
            pred = cosine_similarity(text_features, img_features).to("cpu")
            pred = torch.squeeze(pred).item()
            prediction_data.append(pred)

    result_dir.mkdir(parents=True, exist_ok=True)
    gt_name = data_class.replace("_", " ").title()
    prompt_name = prompt.replace(" ", "_")
    torch.save(
        prediction_data, result_dir / f"{dataloader.dataset.split}-{prompt_name}.pred"
    )
    plotting.plot_metric_course(
        gt_data,
        prediction_data,
        video_data,
        result_dir / f"{dataloader.dataset.split}-{prompt_name}-{data_class}.jpg",
        "Time",
        "CLIP Similarity vs Label",
        {"gt": gt_name, "pred": "CLIP", "meta": "Video"},
        line_style="-",
    )
    print("results saved successfully")


def run_clip_classification(
    classes: list[str],
    gt_data: pd.DataFrame,
    frames: list[Path],
    model: torch.nn.Module,
    transform: Callable[[PIL.Image], torch.Tensor],
):
    pass


def run_clip_detection():
    pass


if __name__ == "__main__":
    args = tyro.cli(Args)

    model, preprocess = clip.load(
        "ViT-B/32", device=device, download_root="/bigwork/nhwpduep/ml_project/CLIP"
    )
    dataloader = data.getDataloader(
        batch_size=1, transform=preprocess, split=args.dataset_split
    )

    run_clip_similarity(
        model, dataloader, args.prompt, args.data_class, args.result_dir
    )
