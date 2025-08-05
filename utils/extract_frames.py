from pathlib import Path
from dataclasses import dataclass
from typing import Literal

from tqdm import tqdm
import tyro
import logging
import yaml
import cv2
import numpy as np


@dataclass
class Args:
    """Extracts frames from the provided video."""

    video_path: Path
    """Path to video"""
    result_dir: Path = Path(__file__).parents[0] / "data" / "frames"
    """Directory in which the frames are stored"""
    target_fps: int = 2
    """FPS at which frames are saved"""
    frame_name: str = ""
    """Name stub of the resulting image files. If empty string, Video_name with frame position is used"""
    start_frame_number: int = 0
    """The position of the frame that should be the first extracted (in frames). Per default the first frame is extracted."""
    start_frame_time: int | None = None
    """Position of starting frame by time in seconds (If start_frame_time is set, `start_frame_number` is not considered)"""
    end_frame_number: int | None = None
    """The position of the frame that should be the last extracted (in frames). Per default all frames are extracted."""
    end_frame_time: int | None = None
    """Position of ending frame by time in seconds (If end_frame_time is set, `end_frame_number` is not considered)"""
    data_log: Literal["scalabel"] = "scalabel"
    """Logging format and place for images"""
    image_resolution: int = 1024
    """Max resolution of frames"""


def resize_image(image: np.ndarray, target_resolution: int) -> np.ndarray:
    h, w = image.shape[:2]
    if w > h:
        new_w = min(target_resolution, w)
        aspect_ratio = new_w / w
        new_h = int(aspect_ratio * h)
    else:
        new_h = min(target_resolution, h)
        aspect_ratio = new_h / h
        new_w = int(aspect_ratio * w)
    image = cv2.resize(image, (new_w, new_h))
    return image


def extract_frames(args: Args) -> list[str]:
    video_capture = cv2.VideoCapture(args.video_path)
    args.result_dir.mkdir(exist_ok=True)

    video_fps = video_capture.get(cv2.CAP_PROP_FPS)
    start_frame_number = args.start_frame_number
    if args.start_frame_time != None:
        start_frame_number = int(video_fps * args.start_frame_time)

    if start_frame_number > video_capture.get(cv2.CAP_PROP_FRAME_COUNT):
        raise ValueError(
            f"Start frame number {start_frame_number} is out of range! Number of frames in video: {video_capture.get(cv2.CAP_PROP_FRAME_COUNT)}"
        )
    
    end_frame_number = args.end_frame_number if args.end_frame_number else video_capture.get(cv2.CAP_PROP_FRAME_COUNT)
    if args.end_frame_time:
        end_frame_number = int(video_fps * args.end_frame_time)
    if end_frame_number <= start_frame_number:
        raise ValueError(f"End frame number ({end_frame_number}) is smaller than start frame number {start_frame_number}")

    video_capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame_number)

    # TODO does not align always e.g. 2 fps target and 25 fps original
    skipped_frames = int(video_fps // args.target_fps)
    frame_count = start_frame_number - 1
    logging.info(f"{skipped_frames=}")
    file_names = []
    with tqdm(total=int(end_frame_number / video_fps * args.target_fps)) as pbar:
        while True:
            success_read, frame = video_capture.read()
            frame_count += 1
            if (frame_count - start_frame_number) % skipped_frames != 0:
                continue
            if not success_read:
                break
            frame = resize_image(frame, args.image_resolution)


            frame_name = f"{args.frame_name}_{frame_count}.jpg"
            if args.frame_name == "":
                frame_name = f"{args.video_path.stem}_{frame_count}.jpg"
            success_write = cv2.imwrite(str(args.result_dir / frame_name), frame)
            if success_write:
                file_names.append(frame_name)
            pbar.update(1)
            if frame_count >= end_frame_number:
                break

    return file_names


def to_scalabel_image_list(args: Args, file_names: list[str]):
    config_path = Path("config") / "scalabel" / "image_list.yml"

    # compatible url for scalabel tool because filesystem path does not work
    yaml_items = [
        {
            "url": f"http://localhost:8686/img/frames/{args.result_dir.name}/{name}",  # str((args.result_dir / name).resolve()),
            "videoName": args.video_path.name,
        }
        for name in file_names
    ]

    # appends all data from videos to a single list
    with open(config_path, "a") as f:
        yaml.dump(yaml_items, f)
    logging.info(
        f"Frames of {args.video_path.name} are saved with {args.target_fps} fps in scalabel format"
    )


if __name__ == "__main__":
    args = tyro.cli(Args)

    file_names = extract_frames(args)

    if args.data_log == "scalabel":
        to_scalabel_image_list(args, file_names)
