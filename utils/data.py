from pathlib import Path
from typing import Literal, List, Dict, Tuple
import json
import re
import warnings
from datetime import datetime
from dataclasses import dataclass

import tyro

import numpy as np
from PIL import Image
import pandas as pd
import torch
from torch import Tensor
import torchvision.transforms.transforms as T


def getDataloader(
    batch_size: int = 32,
    transform=T.ToTensor(),
    split: Literal["train", "val", "test"] = "train",
    split_type: Literal["instance", "batch", "video"] = "batch",
    filter_from: Literal["truncated", "occluded", "absent", ""] = "",
    seed: int = 0,
    shuffle: bool = False,
) -> torch.utils.data.DataLoader:
    dataset = GazelleCalfDataset(transform, split, split_type, filter_from, seed)
    return torch.utils.data.DataLoader(dataset, batch_size, shuffle)


class GazelleCalfDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        transform=T.ToTensor(),
        split: Literal["train", "val", "test", "all"] = "train",
        split_type: Literal["instance", "batch", "video"] = "batch",
        filter_from: Literal["truncated", "occluded", "absent", ""] = "",
        seed: int = 0,
        split_batch_size: int = 400,
    ) -> None:
        super().__init__()

        self.transform = transform
        self.split = split
        self.split_type = split_type
        self.seed = seed
        self.split_batch_size = split_batch_size

        self.data_dir = Path(
            "data/gazelle_calf_coco/frames"
        )  # Path("scalabel/app/dist/img")
        self.annotation_dir = Path("data/gazelle_calf_dataset")

        self.situation_attributes = []
        self.visual_attributes = []
        self.categories = []

        self.videos = []
        self.annotations: pd.DataFrame = None
        self.frames: pd.DataFrame = None

        self._load_annotations()
        if not self.split == "all":
            self._split_data()

        self.filter_from = filter_from
        if self.filter_from == "":
            pass
        elif self.filter_from == "absent":
            self._filter_from_absent()
        else:
            raise NotImplementedError(
                f"Filter option {self.filter_from} is currently not supported."
            )

    def __getitem__(
        self, index: int
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Getter for frame and gazelle calf annotations

        Extra dimension at annotations (in case of multiple calfs in frame)
        Bbox with absolute values
        Args:
            index (int): Frame index of dataset

        Returns:
            tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]: Image, Bbox, Situation Annotation, Occluded, Truncated, Video_ID
        """
        frame_data = self.frames.iloc[index]
        ann_data: pd.DataFrame = self.annotations[
            self.annotations["frame_id"] == frame_data["id"]
        ]
        img = Image.open(frame_data["file_name"])
        # TODO maybe catch empty/no annotations for frame?
        return (
            self.transform(img),
            torch.tensor(ann_data["bbox"].tolist()),
            torch.tensor(ann_data[self.situation_attributes].values),
            torch.tensor(ann_data["occluded"].tolist()),
            torch.tensor(ann_data["truncated"].tolist()),
            torch.tensor(self.videos.index(frame_data["video"])),
        )

    def __len__(self):
        return len(self.frames)

    def _filter_from_absent(self):
        """Filters out all frames without an annotation"""
        self.frames = self.frames[self.frames["id"].isin(self.annotations["frame_id"])]

    def _split_data(self):
        train = 0.7
        val = 0.1
        test = 0.2
        rng = np.random.default_rng(self.seed)
        if self.split_type == "instance":
            raise NotImplementedError("Split option instance not implemented")
        elif self.split_type == "batch":
            num_batches = np.ceil(len(self) / self.split_batch_size)
            batches = np.arange(num_batches)
            rng.shuffle(batches)
            if self.split == "train":
                batches = batches[: int(train * num_batches)]
            elif self.split == "val":
                batches = batches[
                    int(train * num_batches) : int((train + val) * num_batches)
                ]
            else:
                batches = batches[int((train + val) * num_batches) :]
            instances_per_batch = np.arange(self.split_batch_size)
            indices = [
                int(i + self.split_batch_size * batch)
                for batch in batches
                for i in instances_per_batch
                if int(i + self.split_batch_size * batch) < len(self.frames)
            ]
        elif self.split_type == "video":
            print(self.frames.groupby("video").count())
            raise NotImplementedError("Split option video not implemented")
        else:
            raise ValueError(f"Split type {self.split_type} not supported")

        self.frames = self.frames.iloc[indices]
        # filter annotation dataframe
        cols = list(self.annotations.columns)
        self.annotations = pd.merge(
            self.annotations,
            self.frames,
            left_on="frame_id",
            right_on="id",
            how="right",
        ).rename({"id_x": "id"}, axis=1)
        self.annotations = self.annotations.dropna()
        self.annotations = self.annotations[cols]

    def _load_annotations(self):
        annotation_files = self.annotation_dir.glob("*.json")
        raw_annotations: List[Dict] = []
        for filepath in annotation_files:
            with open(filepath, "r") as file:
                raw_annotations.append(json.load(file))

        frames = []
        annotations = []
        videos = set()
        frame_id = 0
        annotation_id = 0
        for ann in raw_annotations:
            self._parse_config(ann["config"])
            try:
                img = Image.open(
                    self.data_dir / ann["frames"][0]["name"].split("frames/")[1]
                )
                fh, fw = img.height, img.width
            except:
                warnings.warn(
                    f"Could not open the first frame of a video to determine its image size! Using defaults instead (1024, 576)"
                )
                fh, fw = 576, 1024

            for frame_ann in ann["frames"]:
                videos.add(frame_ann["videoName"])
                frames.append(
                    {
                        "id": frame_id,
                        "file_name": self.data_dir
                        / frame_ann["name"].split("frames/")[1],
                        "frame_number": int(
                            re.findall(r"_(\d+).jpg", frame_ann["name"])[0]
                        ),
                        "video": frame_ann["videoName"],
                        "width": fw,
                        "height": fh,
                    }
                )
                for label_ann in frame_ann["labels"]:

                    box2d = label_ann["box2d"]
                    x = box2d["x1"]  # / fw
                    y = box2d["y1"]  # / fh
                    w = box2d["x2"] - box2d["x1"]  # / fw
                    h = box2d["y2"] - box2d["y1"]  # / fh

                    annotations.append(
                        {
                            "id": annotation_id,
                            "frame_id": frame_id,
                            "track_id": hash(
                                label_ann["id"]
                            ),  # hashed to integer for coco compatibility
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
                            "conv": 1.0,  # for center track it acts as a flag to be considered or not / can be tweaked if filtering is applied...
                        }
                    )
                    annotation_id += 1
                frame_id += 1

        self.frames = pd.DataFrame(frames)
        self.annotations = pd.DataFrame(annotations)
        self.videos = list(videos)

        # renaming category
        self.categories.remove("baby_gazelle")
        self.categories.insert(0, "gazelle_calf")
        self.annotations[self.annotations["category"] == "baby_gazelle"][
            "category"
        ] = "gazelle_calf"

    def _parse_config(self, scalabel_cfg: Dict):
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
        self.categories.sort()
        self.situation_attributes = list(situation_attributes)
        self.situation_attributes.sort()
        self.visual_attributes = list(visual_attributes)
        self.visual_attributes.sort()

    def export_to_coco(
        self, directory: Path = Path("data/gazelle_calf_coco/annotations")
    ):
        annotations = []
        for i, ann in self.annotations.iterrows():
            # disambiguate multi label classification to prioritized class labeling
            cat_id = 0
            if ann["alone"]:
                cat_id = self.situation_attributes.index("alone")
            if ann["in_company"]:
                cat_id = self.situation_attributes.index("in_company")
            if ann["following"]:
                cat_id = self.situation_attributes.index("following")
            if ann["is_drinking"]:
                cat_id = self.situation_attributes.index("is_drinking")

            annotations.append(
                {
                    "id": int(ann["id"]),
                    "image_id": int(ann["frame_id"]),
                    "category_id": cat_id,
                    "area": ann["area"],
                    "bbox": ann["bbox"],
                    "iscrowd": 0,
                    "track_id": int(ann["track_id"]),
                    "conv": ann[
                        "conv"
                    ],  # for center track it acts as a flag to be considered or not
                }
            )
        categories = []
        for i, c in enumerate(self.situation_attributes):
            categories.append({"id": i, "name": c, "supercategory": "gazelle_calf"})

        frames = self.frames.copy()
        frames["file_name"] = frames["file_name"].map(
            lambda fp: f"{fp.parent.name}/{fp.name}"
        )

        coco_dataset = {
            "info": {
                "year": 2025,
                "version": "0.1",
                "description": f"Gazelle calf dataset with bounding boxes and situation/behaviour categories [{self.split_type}, {self.split}]",
                "contributor": "Peer Duensing",
                "url": "https://peer2world.eu",
                "datecreated": datetime.now().strftime("%Y/%m/%d-%H:%M"),
            },
            "licenses": [],  # TODO
            "images": frames.to_dict("records"),
            "annotations": annotations,
            "categories": categories,
        }

        directory.mkdir(parents=True, exist_ok=True)
        file_name = (
            f"{self.split}_{self.split_type}_{self.split_batch_size}_{self.seed}.json"
        )
        if self.filter_from:
            file_name = f"{self.split}_{self.split_type}_{self.split_batch_size}_{self.filter_from}_{self.seed}.json"

        with open(
            directory / file_name,
            "w",
        ) as file:
            json.dump(coco_dataset, file)


if __name__ == "__main__":

    @dataclass
    class Args:
        seed: int = 42
        "dataset seed"
        split_batch_size: int = 400
        "size of cohesive video chunks used for dataset split"
        filter_from: Literal["", "absent"] = ""
        "filter dataset from frames that fulfill condition"

    args = tyro.cli(Args)

    test_dataset = GazelleCalfDataset(
        split="test",
        seed=args.seed,
        split_batch_size=args.split_batch_size,
        filter_from=args.filter_from,
    )
    test_dataset.export_to_coco()
    val_dataset = GazelleCalfDataset(
        split="val",
        seed=args.seed,
        split_batch_size=args.split_batch_size,
        filter_from=args.filter_from,
    )
    val_dataset.export_to_coco()
    train_dataset = GazelleCalfDataset(
        split="train",
        seed=args.seed,
        split_batch_size=args.split_batch_size,
        filter_from=args.filter_from,
    )
    train_dataset.export_to_coco()
