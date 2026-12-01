from pathlib import Path
from collections import defaultdict
from itertools import combinations
import hashlib
import csv
import yaml

CONFIG = Path("configs/ppe.yaml")
MANIFEST = Path("reports/split_manifest.csv")

SPLITS = ["train", "val", "test"]


def check_label(label, class_count):
    for line in label.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(f"Неверный формат: {label}")

        class_id = int(parts[0])
        coordinates = list(map(float, parts[1:]))

        if not 0 <= class_id < class_count:
            raise ValueError(f"Неверный класс: {label}")

        for value in coordinates:
            if not 0 <= value <= 1:
                raise ValueError(f"Неверные координаты: {label}")

        if coordinates[2] <= 0 or coordinates[3] <= 0:
            raise ValueError(f"Неверный размер рамки: {label}")


def check_intersections(values, description):
    for first, second in combinations(SPLITS, 2):
        common = values[first] & values[second]

        if common:
            raise ValueError(
                f"{description}: {first} и {second}"
            )

    print(f"OK: {description}")


def main():
    with CONFIG.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    dataset = (CONFIG.parent / config["path"]).resolve()

    names = defaultdict(set)
    hashes = defaultdict(set)
    groups = defaultdict(set)
    manifest_names = defaultdict(set)

    for split in SPLITS:
        images_dir = dataset / config[split]
        labels_dir = images_dir.parent / "labels"

        if not images_dir.is_dir():
            raise FileNotFoundError(images_dir)

        if not labels_dir.is_dir():
            raise FileNotFoundError(labels_dir)

        images = sorted(images_dir.glob("*.jpg"))

        if not images:
            raise ValueError(f"Пустая выборка: {split}")

        label_names = {
            label.stem for label in labels_dir.glob("*.txt")
        }

        image_names = {
            image.stem for image in images
        }

        if image_names != label_names:
            raise ValueError(
                f"Изображения и разметка не совпадают: {split}"
            )

        for image in images:
            label = labels_dir / (image.stem + ".txt")

            check_label(label, config["nc"])

            names[split].add(image.name)

            sha256 = hashlib.sha256(
                image.read_bytes()
            ).hexdigest()

            hashes[split].add(sha256)

        print(f"OK: {split} — {len(images)} изображений")

    with MANIFEST.open(encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, delimiter=";")

        for row in reader:
            split = row["Split"]
            groups[split].add(row["Group"])
            manifest_names[split].add(row["Image"])

    for split in SPLITS:
        if manifest_names[split] != names[split]:
            raise ValueError(
                f"Манифест не соответствует выборке: {split}"
            )

    check_intersections(
        names, "Нет пересечений имён файлов"
    )

    check_intersections(
        hashes, "Нет пересечений SHA-256"
    )

    check_intersections(
        groups, "Нет пересечений групп"
    )

    print("\nВсе проверки пройдены успешно")


if __name__ == "__main__":
    main()