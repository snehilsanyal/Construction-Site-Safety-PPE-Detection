from pathlib import Path
import random
import yaml
from PIL import Image, ImageDraw

DATASET = Path("data/dataset")
OUTPUT = Path("reports/annotation_check")

with open(DATASET / "data.yaml", encoding="utf-8") as file:
    classes = yaml.safe_load(file)["names"]


def draw_labels(image_path, label_path, output_path):
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    width, height = image.size

    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        class_id, x, y, w, h = line.split()

        class_id = int(class_id)
        x, y, w, h = map(float, (x, y, w, h))

        left = (x - w / 2) * width
        right = (x + w / 2) * width
        top = (y - h / 2) * height
        bottom = (y + h / 2) * height

        color = "lime"

        if classes[class_id].startswith("NO-"):
            color = "red"

        draw.rectangle(
            (left, top, right, bottom),
            outline=color,
            width=3
        )

        draw.text(
            (left, max(0, top - 12)),
            classes[class_id],
            fill=color,
            stroke_width=1,
            stroke_fill="black"
        )

    image.save(output_path)


def has_small_object(label_path):
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        class_id, x, y, w, h = line.split()

        area = float(w) * float(h)

        if 0 < area < 0.01:
            return True

    return False

def main():
    random.seed(42)

    images = sorted((DATASET / "train/images").glob("*.jpg"))
    selected = random.sample(images, 30)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    for image_path in selected:
        label_path = DATASET / "train/labels" / (image_path.stem + ".txt")
        output_path = OUTPUT / image_path.name

        draw_labels(image_path, label_path, output_path)

    small_images = []

    for image_path in images:
        if image_path in selected:
            continue

        label_path = DATASET / "train/labels" / (image_path.stem + ".txt")

        if has_small_object(label_path):
            small_images.append(image_path)

    selected_small = random.sample(small_images, min(10, len(small_images)))

    small_output = OUTPUT / "small_objects"
    small_output.mkdir(parents=True, exist_ok=True)

    for image_path in selected_small:
        label_path = DATASET / "train/labels" / (image_path.stem + ".txt")
        output_path = small_output / image_path.name

        draw_labels(image_path, label_path, output_path)

    print(f"Случайных изображений: {len(selected)}")
    print(f"Изображений с малыми объектами: {len(selected_small)}")
    print(f"Всего проверяем: {len(selected) + len(selected_small)}")
    print(f"Результаты сохранены в {OUTPUT}")


if __name__ == "__main__":
    main()