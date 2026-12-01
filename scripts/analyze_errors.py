import argparse
from pathlib import Path
from collections import Counter

import pandas as pd
from PIL import Image, ImageDraw
import yaml


ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "data" / "ppe" / "test"

with open(ROOT / "configs" / "ppe.yaml", encoding="utf-8") as file:
    NAMES = yaml.safe_load(file)["names"]

CRITICAL_CLASSES = [
    "NO-Hardhat",
    "NO-Mask",
    "NO-Safety Vest"
]

def read_labels(path):
    boxes = []

    if not path.exists():
        return boxes

    for line in path.read_text().splitlines():
        if line.strip():
            boxes.append(list(map(float, line.split())))

    return boxes


def to_corners(box):
    x, y, w, h = box[1:5]

    return (
        x - w / 2,
        y - h / 2,
        x + w / 2,
        y + h / 2
    )


def calculate_iou(box1, box2):
    a = to_corners(box1)
    b = to_corners(box2)

    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))

    intersection = width * height

    area1 = box1[3] * box1[4]
    area2 = box2[3] * box2[4]

    union = area1 + area2 - intersection

    if union == 0:
        return 0

    return intersection / union

def analyze_errors(pred_dir):
    errors = []
    stats = Counter()

    for image in sorted((DATASET / "images").glob("*.jpg")):

        label_name = image.stem + ".txt"

        ground_truth = read_labels(
            DATASET / "labels" / label_name
        )

        predicted = read_labels(pred_dir / label_name)

        predicted.sort(
            key=lambda box: box[5],
            reverse=True
        )

        matched_gt = set()

        for pred in predicted:
            best_iou = 0
            best_index = -1

            for i, gt in enumerate(ground_truth):

                if i in matched_gt or gt[0] != pred[0]:
                    continue

                iou = calculate_iou(pred, gt)

                if iou > best_iou:
                    best_iou = iou
                    best_index = i

            if best_iou >= 0.5:
                matched_gt.add(best_index)
                stats["TP"] += 1

            else:
                stats["FP"] += 1

                errors.append({
                    "image": image.name,
                    "type": "False Positive",
                    "class": NAMES[int(pred[0])],
                    "confidence": pred[5],
                    "box": pred[1:5]
                })

        for i, gt in enumerate(ground_truth):

            if i not in matched_gt:
                stats["FN"] += 1

                errors.append({
                    "image": image.name,
                    "type": "False Negative",
                    "class": NAMES[int(gt[0])],
                    "confidence": None,
                    "box": gt[1:5]
                })

    columns = [
        "image", "type", "class",
        "confidence", "box"
    ]

    return pd.DataFrame(errors, columns=columns), stats

def draw_box(draw, box, width, height, color, label):
    x, y, w, h = box

    left = (x - w / 2) * width
    top = (y - h / 2) * height
    right = (x + w / 2) * width
    bottom = (y + h / 2) * height

    draw.rectangle(
        (left, top, right, bottom),
        outline=color,
        width=3
    )

    draw.text(
        (left + 3, max(0, top - 15)),
        label,
        fill=color,
        stroke_width=1,
        stroke_fill="black"
    )


def visualize_error(error, output_path):

    image_path = DATASET / "images" / error["image"]

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    width, height = image.size

    ground_truth = read_labels(
        DATASET / "labels" / (image_path.stem + ".txt")
    )

    for gt in ground_truth:
        draw_box(
            draw,
            gt[1:5],
            width,
            height,
            "green",
            "GT: " + NAMES[int(gt[0])]
        )

    if error["type"] == "False Positive":
        color = "red"
        label = (
            "FP: " + error["class"] +
            f" {error['confidence']:.2f}"
        )

    else:
        color = "yellow"
        label = "FN: " + error["class"]

    draw_box(
        draw,
        error["box"],
        width,
        height,
        color,
        label
    )

    image.save(output_path)

    return image

def create_gallery(errors, output_dir):

    output_dir.mkdir(parents=True, exist_ok=True)

    high_confidence_fp = errors[
        errors["type"] == "False Positive"
    ].sort_values(
        "confidence",
        ascending=False
    ).head(5)

    for number, (_, error) in enumerate(
        high_confidence_fp.iterrows(), start=1
    ):
        visualize_error(
            error,
            output_dir / f"fp_{number}.jpg"
        )

    for class_name in CRITICAL_CLASSES + ["Gloves"]:

        selected = errors[
            (errors["type"] == "False Negative") &
            (errors["class"] == class_name)
        ].drop_duplicates("image")

        count = 3 if class_name == "Gloves" else 2

        for number, (_, error) in enumerate(
            selected.head(count).iterrows(), start=1
        ):
            filename = (
                f"fn_{class_name.replace(' ', '_')}"
                f"_{number}.jpg"
            )

            visualize_error(
                error,
                output_dir / filename
            )

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--predictions",
        required=True
    )

    args = parser.parse_args()

    pred_dir = ROOT / args.predictions

    if not pred_dir.is_dir():
        raise FileNotFoundError(pred_dir)

    if not (DATASET / "images").is_dir():
        raise FileNotFoundError(DATASET / "images")

    output_dir = ROOT / "runs" / "error_gallery"

    errors, stats = analyze_errors(pred_dir)

    create_gallery(errors, output_dir)

    errors.to_csv(
        output_dir / "errors.csv",
        index=False
    )

    summary = pd.crosstab(
        errors["class"],
        errors["type"]
    )

    summary.to_csv(
        output_dir / "errors_by_class.csv"
    )

    print("TP:", stats["TP"])
    print("FP:", stats["FP"])
    print("FN:", stats["FN"])

    print(summary)
    print("Results:", output_dir)


if __name__ == "__main__":
    main()