from pathlib import Path
from dataclasses import dataclass

import tyro
import cv2


@dataclass
class Args:
    """Extracts a frame from the provided video."""

    video_path: Path
    """Path to video"""
    result_dir: Path = Path(__file__).parents[0] / "data" / "frames"
    """Directory in which the image is stored"""
    frame_name: str | None = None
    """Name of the resulting image file. If None, Video_name with frame position is used"""
    frame_number: int = 0
    """The position of the frame that should extracted (in frames). Per default the first frame is extracted."""
    frame_time: int | None = None
    """Position of frame by time in seconds (If frame_time is set `frame_number` is not considered)"""


if __name__ == "__main__":
    args = tyro.cli(Args)

    video_capture = cv2.VideoCapture(args.video_path)

    frame_number = args.frame_number
    if args.frame_time != None:
        fps = video_capture.get(cv2.CAP_PROP_FPS)
        frame_number = int(fps * args.frame_time)

    if frame_number > video_capture.get(cv2.CAP_PROP_FRAME_COUNT):
        raise ValueError(
            f"Frame number {frame_number} is out of range! Number of frames in video: {video_capture.get(cv2.CAP_PROP_FRAME_COUNT)}"
        )

    video_capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    success_read, frame = video_capture.read()

    frame_name = args.frame_name
    if args.frame_name is None:
        frame_name = f"{args.video_path.stem}_{frame_number}.png"
    args.result_dir.mkdir(exist_ok=True)
    success_write = cv2.imwrite(str(args.result_dir / frame_name), frame)

    print(
        f"The frame {frame_number} was extracted and saved as {frame_name}! (Success: {success_read & success_write})"
    )
