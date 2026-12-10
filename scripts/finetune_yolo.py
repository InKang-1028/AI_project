"""
Fine-tune YOLO11 (starting from the pretrained COCO weights) on the Roboflow
basketball dataset, with a split by *video* instead of by image.

Why re-split: the Roboflow export splits images at random, so frames of the
same video end up in both train and test (all 76 test videos also appear in
train). A model can then score well by remembering those clips. Here every
video goes to exactly one of train / valid / test.

The video id is the file-name part before "_No<frame>", e.g.
"20230222_082648_No280_jpg.rf.<hash>.jpg" -> "20230222_082648".

Steps
    1. prepare : build data/roboflow_by_video/{train,valid,test}/{images,labels}
                 (symbolic links, no copies) and its data.yaml
    2. train   : ultralytics training; runs/ and weights/ are git-ignored
    3. the best weights are copied to weights/ball_<model>_ft.pt

Usage:
    python scripts/finetune_yolo.py --model yolo11m.pt --epochs 60
    python scripts/finetune_yolo.py --epochs 2 --name timing      # quick timing run
"""

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.common.constants import SEED  # noqa: E402
from src.common.seeding import set_seed  # noqa: E402
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SPLIT_SHARES = {"train": 0.70, "valid": 0.15, "test": 0.15}


def video_id(image_path):
    return re.sub(r"_No\d+_jpg.*$", "", image_path.name)


def prepare_split(source_dir, target_dir, seed=SEED):
    """Group images by video and assign whole videos to train / valid / test."""
    images = sorted(path for path in source_dir.glob("*/images/*") if path.suffix.lower() in IMAGE_SUFFIXES)
    videos = sorted({video_id(path) for path in images})
    order = np.random.default_rng(seed).permutation(len(videos))
    train_end = int(round(SPLIT_SHARES["train"] * len(videos)))
    valid_end = train_end + int(round(SPLIT_SHARES["valid"] * len(videos)))
    split_of = {}
    for rank, index in enumerate(order):
        split_of[videos[index]] = "train" if rank < train_end else "valid" if rank < valid_end else "test"

    if target_dir.exists():
        shutil.rmtree(target_dir)
    counts = {split: [0, 0] for split in SPLIT_SHARES}          # images, videos
    for split in SPLIT_SHARES:
        (target_dir / split / "images").mkdir(parents=True)
        (target_dir / split / "labels").mkdir(parents=True)
        counts[split][1] = sum(1 for value in split_of.values() if value == split)
    for image_path in images:
        split = split_of[video_id(image_path)]
        label_path = image_path.parent.parent / "labels" / (image_path.stem + ".txt")
        (target_dir / split / "images" / image_path.name).symlink_to(image_path.resolve())
        if label_path.exists():
            (target_dir / split / "labels" / label_path.name).symlink_to(label_path.resolve())
        counts[split][0] += 1

    yaml_path = target_dir / "data.yaml"
    yaml_path.write_text(
        f"path: {target_dir.resolve()}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
        "nc: 1\nnames: ['basketball']\n")
    for split, (image_count, video_count) in counts.items():
        print(f"  {split:5s}: {image_count:4d} images from {video_count:3d} videos")
    return yaml_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=REPO_ROOT / "data" / "roboflow")
    parser.add_argument("--split-dir", type=Path, default=REPO_ROOT / "data" / "roboflow_by_video")
    parser.add_argument("--model", default="yolo11m.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=16)
    # Data loading + augmentation run on the CPU and limit the speed; use the cores this process may run on
    # (not `nproc`, which reports OMP_NUM_THREADS when that is set).
    parser.add_argument("--workers", type=int, default=min(8, len(os.sched_getaffinity(0))),
                        help="data-loader processes")
    parser.add_argument("--name", default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    set_seed(args.seed)

    if not args.source.exists():
        sys.exit(f"{args.source} not found. Download the Roboflow dataset in YOLOv8 format first.")
    print("Video-level split:")
    yaml_path = prepare_split(args.source, args.split_dir, args.seed)

    from ultralytics import YOLO
    model_stem = Path(args.model).stem
    run_name = args.name or f"{model_stem}_ft"
    model = YOLO(args.model)
    model.train(data=str(yaml_path), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                workers=args.workers, cache="ram", project=str(REPO_ROOT / "runs" / "ball"),
                name=run_name, exist_ok=True, seed=args.seed, patience=20, plots=True)

    best = REPO_ROOT / "runs" / "ball" / run_name / "weights" / "best.pt"
    if best.exists():
        target = REPO_ROOT / "weights" / f"ball_{run_name}.pt"
        target.parent.mkdir(exist_ok=True)
        shutil.copy(best, target)
        print(f"Best weights -> {target}")


if __name__ == "__main__":
    main()
