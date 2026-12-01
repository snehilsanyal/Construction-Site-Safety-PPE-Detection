from pathlib import Path
import shutil

SOURCE = Path("data/dataset")
OUTPUT = Path("data/prepared")

CLASS_MAP = {
    1: 0,
    2: 1,
    4: 2,
    5: 3,
    6: 4,
    7: 5,
    8: 6,
    11: 7
}


def convert_label(source, destination):
    new_lines = []

    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        parts = line.split()
        class_id = int(parts[0])

        if class_id in CLASS_MAP:
            parts[0] = str(CLASS_MAP[class_id])
            new_lines.append(" ".join(parts))

    destination.write_text(
        "\n".join(new_lines),
        encoding="utf-8"
    )

    return len(new_lines)


def main():
    image_count = 0
    object_count = 0
    empty_count = 0

    for split in ["train", "test"]:
        images = SOURCE / split / "images"
        labels = SOURCE / split / "labels"

        output_images = OUTPUT / split / "images"
        output_labels = OUTPUT / split / "labels"

        output_images.mkdir(parents=True, exist_ok=True)
        output_labels.mkdir(parents=True, exist_ok=True)

        for image in sorted(images.glob("*.jpg")):
            label = labels / (image.stem + ".txt")

            if not label.exists():
                raise FileNotFoundError(label)

            count = convert_label(
                label,
                output_labels / label.name
            )

            shutil.copy2(
                image,
                output_images / image.name
            )

            image_count += 1
            object_count += count

            if count == 0:
                empty_count += 1

    print(f"Обработано изображений: {image_count}")
    print(f"Сохранено объектов: {object_count}")
    print(f"Изображений без целевых объектов: {empty_count}")
    print(f"Результаты: {OUTPUT}")


if __name__ == "__main__":
    main()