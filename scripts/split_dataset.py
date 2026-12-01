from pathlib import Path
from collections import defaultdict, Counter
import csv
import random
import shutil

SOURCE = Path("data/prepared")
OUTPUT = Path("data/ppe")
GROUPS_FILE = Path("reports/groups.csv")

SEED = 42
RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15
}

CLASSES = [
    "Gloves",
    "Hardhat",
    "Mask",
    "NO-Hardhat",
    "NO-Mask",
    "NO-Safety Vest",
    "Person",
    "Safety Vest"
]

EXCLUDED = (
    "video_CDC-YOUTUBE_mp4-50_jpg.rf."
    "06953cb42074ecc11c513c8ceebc91bb.jpg"
)


def load_groups():
    groups = defaultdict(list)

    with GROUPS_FILE.open(encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, delimiter=";")

        for row in reader:
            original = Path(row["Image"])

            if original.name == EXCLUDED:
                continue

            relative = original.relative_to("data/dataset")
            image = SOURCE / relative

            if not image.exists():
                raise FileNotFoundError(image)

            groups[row["Group"]].append(image)

    return groups


def count_classes(images):
    counts = Counter()

    for image in images:
        label = image.parent.parent / "labels" / (
            image.stem + ".txt"
        )

        for line in label.read_text(encoding="utf-8").splitlines():
            if line.strip():
                class_id = int(line.split()[0])
                counts[class_id] += 1

    return counts


def split_groups(groups):
    random.seed(SEED)

    total = sum(len(images) for images in groups.values())

    # Крупнейшую группу помещаем в train.
    largest = max(groups, key=lambda group: len(groups[group]))

    remaining = [
        group for group in groups if group != largest
    ]

    group_counts = {
        group: count_classes(images)
        for group, images in groups.items()
    }

    total_counts = Counter()

    for counts in group_counts.values():
        total_counts.update(counts)

    best_result = None
    best_score = float("inf")

    # Проверяем несколько вариантов разбиения.
    for attempt in range(300):
        random.shuffle(remaining)

        result = {
            "train": [largest],
            "val": [],
            "test": []
        }

        sizes = {
            "train": len(groups[largest]),
            "val": 0,
            "test": 0
        }

        for group in remaining:
            if sizes["val"] < total * RATIOS["val"]:
                split = "val"
            elif sizes["test"] < total * RATIOS["test"]:
                split = "test"
            else:
                split = "train"

            result[split].append(group)
            sizes[split] += len(groups[group])

        score = 0
        valid = True

        for split in RATIOS:
            counts = Counter()

            for group in result[split]:
                counts.update(group_counts[group])

            score += abs(
                sizes[split] / total - RATIOS[split]
            )

            for class_id in range(len(CLASSES)):
                if counts[class_id] == 0:
                    valid = False
                    break

                score += abs(
                    counts[class_id] / total_counts[class_id]
                    - RATIOS[split]
                )

        if valid and score < best_score:
            best_score = score
            best_result = result

    if best_result is None:
        raise ValueError("Не удалось подобрать разбиение")

    return best_result


def save_dataset(groups, result):
    if OUTPUT.exists():
        raise FileExistsError(
            "Папка data/ppe уже существует"
        )

    names = [
        image.name
        for images in groups.values()
        for image in images
    ]

    if len(names) != len(set(names)):
        raise ValueError("Обнаружены одинаковые имена файлов")

    manifest = Path("reports/split_manifest.csv")

    with manifest.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.writer(file, delimiter=";")

        writer.writerow([
            "Image", "Group", "Split", "Source"
        ])

        for split, group_ids in result.items():
            images_dir = OUTPUT / split / "images"
            labels_dir = OUTPUT / split / "labels"

            images_dir.mkdir(parents=True)
            labels_dir.mkdir(parents=True)

            for group in group_ids:
                for image in groups[group]:
                    label = image.parent.parent / "labels" / (
                        image.stem + ".txt"
                    )

                    shutil.copy2(image, images_dir / image.name)
                    shutil.copy2(label, labels_dir / label.name)

                    writer.writerow([
                        image.name,
                        group,
                        split,
                        image.as_posix()
                    ])


def print_statistics(groups, result):
    total = sum(len(images) for images in groups.values())

    for split, group_ids in result.items():
        images = []

        for group in group_ids:
            images.extend(groups[group])

        counts = count_classes(images)

        print(f"\nВыборка: {split}")
        print(f"Изображений: {len(images)}")
        print(f"Доля: {len(images) / total * 100:.2f}%")
        print(f"Групп: {len(group_ids)}")

        for class_id, name in enumerate(CLASSES):
            print(f"{name:20} {counts[class_id]}")


def main():
    groups = load_groups()

    total = sum(len(images) for images in groups.values())
    print(f"Всего изображений: {total}")

    result = split_groups(groups)

    save_dataset(groups, result)
    print_statistics(groups, result)

    print("\nРазбиение завершено")
    print(f"Результаты: {OUTPUT}")


if __name__ == "__main__":
    main()