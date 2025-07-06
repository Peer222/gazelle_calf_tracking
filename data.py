from pathlib import Path
from typing import Literal
import json
import re
import warnings

from PIL import Image
import pandas as pd
import torch
from torch import Tensor
import torchvision.transforms.transforms as T


class GazelleCalfDataset(torch.utils.data.Dataset):
    def __init__(self, transform = T.ToTensor(), split: Literal["train", "val", "test"] = "train", split_type: Literal["instance", "video"] = "video", filter_by: list[str] = [], seed: int = 0) -> None:
        super().__init__()

        self.transform = transform
        self.split = split
        self.split_type = split_type

        self.data_dir = Path("scalabel/app/dist/img/frames")  #Path("data/frames")
        self.annotation_dir = Path("data/gazelle_calf_dataset")

        self.situation_attributes = []
        self.visual_attributes = []
        self.categories = []

        self.videos = set()
        self.annotations: pd.DataFrame = None
        self.frames: pd.DataFrame = None

        self._load_annotations()
        self._split_data()

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Getter for frame and gazelle calf annotations

        Extra dimension at annotations (in case of multiple calfs in frame)
        Args:
            index (int): Frame index of dataset

        Returns:
            tuple[Tensor, Tensor, Tensor, Tensor, Tensor]: Image, Bbox, Situation Annotation, Occluded, Truncated
        """
        frame_data = self.frames.iloc[index]
        ann_data: pd.DataFrame = self.annotations[self.annotations["frame_id"] == frame_data["id"]]
        img = Image.open(frame_data["file_name"])
        return self.transform(img), torch.tensor(ann_data["bbox"]), torch.tensor(ann_data[self.situation_attributes].values), torch.tensor(ann_data["occluded"]), torch.tensor(ann_data["truncated"])

    def __len__(self):
        return len(self.frames)

    def _split_data(self):
        pass

    def _load_annotations(self):
        annotation_files = self.annotation_dir.glob("*.json")
        raw_annotations: list[dict] = []
        for filepath in annotation_files:
            with open(filepath, "r") as file:
                raw_annotations.append(json.load(file))

        frames = []
        annotations = []
        frame_id = 0
        annotation_id = 0
        for ann in raw_annotations:
            self._parse_config(ann["config"])
            try:
                img = Image.open(self.data_dir / ann["frames"][0]["name"].split("frames/")[1])
                h, w = img.height, img.width
            except:
                warnings.warn(f"Could not open the first frame of a video to determine its image size! Using defaults instead (1024, 576)\n {ann}")
                h, w = 576, 1024
            for frame_ann in ann["frames"]:
                self.videos.add(frame_ann["videoName"])
                frames.append({
                    "id": frame_id,
                    "file_name": self.data_dir / frame_ann["name"].split("frames/")[1],
                    "frame_number": int(re.findall(r"_(\d+).jpg", frame_ann["name"])[0]),
                    "video": frame_ann["videoName"],
                    "width": w,
                    "height": h,
                })
                for label_ann in frame_ann["labels"]:

                    box2d = label_ann["box2d"]
                    x = box2d["x1"] / w
                    y = box2d["y1"] / h
                    w = (box2d["x2"] - box2d["x1"]) / w
                    h = (box2d["y2"] - box2d["y1"]) / h

                    annotations.append({
                        "id": annotation_id,
                        "frame_id": frame_id,
                        # should be just gazelle_baby
                        "category": label_ann["category"],

                        "bbox": [x, y, w, h],
                        "area": w * h,
                        # situation attributes
                        "alone": label_ann["attributes"]["alone"],
                        "following": label_ann["attributes"]["following"],
                        "in_company": label_ann["attributes"]["in_company"],
                        "is_drinking": label_ann["attributes"]["is_drinking"],
                        # visual attributes
                        "occluded": label_ann["attributes"]["Occluded"],
                        "truncated": label_ann["attributes"]["Truncated"],
                    })
                    annotation_id += 1
                frame_id += 1

        self.frames = pd.DataFrame(frames)
        self.annotations = pd.DataFrame(annotations)
        # renaming category
        self.categories.remove("baby_gazelle")
        self.categories.insert(0, "gazelle_calf")
        self.annotations[self.annotations["category"] == "baby_gazelle"]["category"] = "gazelle_calf"

    def _parse_config(self, scalabel_cfg: dict):
        categories = set(self.categories)
        situation_attributes = set(self.situation_attributes)
        visual_attributes = set(self.visual_attributes)

        for c in scalabel_cfg["categories"]:
            categories.add(c["name"])
        for a in scalabel_cfg["attributes"]:
            if a["name"].islower():
                situation_attributes.add(a["name"])
            else:
                visual_attributes.add(a["name"].lower())

        self.categories = list(categories)
        self.situation_attributes = list(situation_attributes)
        self.visual_attributes = list(visual_attributes)


if __name__ == "__main__":
    dataset = GazelleCalfDataset()

    print(dataset[0])