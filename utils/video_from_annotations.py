import tyro
from dataclasses import dataclass
from pathlib import Path
import cv2
import json
from tqdm import tqdm


@dataclass
class Args:
    annotation_file: Path
    video_path: Path
    data_dir: Path = Path("data/gazelle_calf_coco/frames")
    fps: int = 4


def frames_to_video(args: Args):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    with open(args.annotation_file, "r") as f:
        frames = json.load(f)["images"]

    video_writer = cv2.VideoWriter(
        str(args.video_path),
        fourcc=fourcc,
        fps=args.fps,
        frameSize=(frames[0]["width"], frames[0]["height"]),
    )
    for frame in tqdm(frames):
        img = cv2.imread(args.data_dir / frame["file_name"])
        video_writer.write(img)


if __name__ == "__main__":
    args = tyro.cli(Args)
    frames_to_video(args)
