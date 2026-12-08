"""
Model analysis helper: look inside YOLO11 step by step on one image.

Prints
    1. architecture summary (layers, parameters, GFLOPs)
    2. pre-processing: original image -> letter-boxed input tensor
    3. raw network output tensor (1, 84, N) and what the 84 rows mean
    4. our own decoding of the raw tensor for class 32 ("sports ball")
       compared with Ultralytics' post-processed boxes (NMS)

Usage:
    python scripts/inspect_yolo.py --image frame.jpg [--model yolo11m.pt] [--imgsz 1280]
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ultralytics import YOLO  # noqa: E402

from src.ball_detector import SPORTS_BALL_CLASS_ID  # noqa: E402


def letterbox(image_bgr, size):
    """Resize keeping the aspect ratio and pad to size x size (gray 114), as YOLO does."""
    height, width = image_bgr.shape[:2]
    ratio = size / max(height, width)
    new_width, new_height = int(round(width * ratio)), int(round(height * ratio))
    resized = cv2.resize(image_bgr, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x, pad_y = (size - new_width) // 2, (size - new_height) // 2
    canvas[pad_y:pad_y + new_height, pad_x:pad_x + new_width] = resized
    return canvas, ratio, (pad_x, pad_y)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--model", default="yolo11m.pt")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.15)
    args = parser.parse_args()

    yolo = YOLO(args.model)
    network = yolo.model.eval()

    # --- 1. Architecture ---------------------------------------------------
    print("=== 1. Architecture ===")
    yolo.info(detailed=False)
    for index, layer in enumerate(network.model):
        print(f"  [{index:2d}] {type(layer).__name__:<10} from {str(layer.f):<10} params {sum(p.numel() for p in layer.parameters()):>9,}")
    print("  backbone: Conv / C3k2 blocks -> SPPF -> C2PSA (attention)")
    print("  neck    : upsample + concat (FPN/PAN) over strides 8, 16, 32")
    print("  head    : Detect - decoupled box branch (DFL, 4 x 16 bins) + class branch (80 scores)")

    # --- 2. Pre-processing -----------------------------------------------------
    print("\n=== 2. Pre-processing ===")
    image = cv2.imread(str(args.image))
    boxed, ratio, (pad_x, pad_y) = letterbox(image, args.imgsz)
    tensor = torch.from_numpy(boxed[:, :, ::-1].copy()).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    print(f"  original image : {image.shape[1]} x {image.shape[0]} (BGR uint8)")
    print(f"  letter-box     : scale {ratio:.3f}, padding x={pad_x}, y={pad_y}")
    print(f"  input tensor   : {tuple(tensor.shape)} float32 RGB in [0, 1]")

    # --- 3. Raw output -----------------------------------------------------------
    print("\n=== 3. Raw output ===")
    device = next(network.parameters()).device
    with torch.no_grad():
        raw = network(tensor.to(device))
    raw = raw[0] if isinstance(raw, (list, tuple)) else raw
    num_anchors = raw.shape[2]
    print(f"  raw tensor     : {tuple(raw.shape)}")
    print(f"  rows 0-3       : box center x, center y, width, height (input pixels)")
    print(f"  rows 4-83      : 80 COCO class scores (sigmoid), row {4 + SPORTS_BALL_CLASS_ID} = sports ball")
    grid_cells = sum((args.imgsz // stride) ** 2 for stride in (8, 16, 32))
    print(f"  anchors N      : {num_anchors} = ({args.imgsz}/8)^2 + ({args.imgsz}/16)^2 + ({args.imgsz}/32)^2 = {grid_cells}")

    # --- 4. Our decoding vs Ultralytics ----------------------------------------------
    print("\n=== 4. Decoding class 32 ===")
    predictions = raw[0].cpu().numpy()
    ball_scores = predictions[4 + SPORTS_BALL_CLASS_ID]
    best = np.argsort(ball_scores)[::-1][:5]
    for anchor in best:
        center_x, center_y, width, height = predictions[:4, anchor]
        # undo letter-box -> original pixels
        original_x, original_y = (center_x - pad_x) / ratio, (center_y - pad_y) / ratio
        print(f"  anchor {anchor:6d}: score {ball_scores[anchor]:.3f}  center ({original_x:7.1f}, {original_y:7.1f})"
              f"  size {width / ratio:5.1f} x {height / ratio:5.1f} px")
    result = yolo.predict(image, imgsz=args.imgsz, conf=args.conf, classes=[SPORTS_BALL_CLASS_ID], verbose=False)[0]
    print("  Ultralytics after confidence threshold + NMS:")
    for (center_x, center_y, width, height), confidence in zip(result.boxes.xywh.cpu().numpy(), result.boxes.conf.cpu().numpy()):
        print(f"    score {confidence:.3f}  center ({center_x:7.1f}, {center_y:7.1f})  size {width:5.1f} x {height:5.1f} px")


if __name__ == "__main__":
    main()
