from pathlib import Path
from itertools import combinations
import hashlib
import csv
import imagehash
from PIL import Image

DATASET = Path("data/dataset")
OUTPUT = Path("reports/similar_images.csv")

HASH_DISTANCE = 8


def calculate_hashes(image_path):
    sha256 = hashlib.sha256(
        image_path.read_bytes()
    ).hexdigest()

    with Image.open(image_path) as image:
        phash = imagehash.phash(image)

    return sha256, phash


def main():
    images = []

    for split in ["train", "test"]:
        images.extend(
            sorted((DATASET / split / "images").glob("*.jpg"))
        )

    hashes = []

    for image_path in images:
        sha256, phash = calculate_hashes(image_path)
        hashes.append((image_path, sha256, phash))

    exact_count = 0
    similar_count = 0

    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")

        writer.writerow([
            "Image 1",
            "Image 2",
            "Type",
            "Distance"
        ])

        for first, second in combinations(hashes, 2):
            path1, sha1, phash1 = first
            path2, sha2, phash2 = second

            distance = phash1 - phash2

            if sha1 == sha2:
                exact_count += 1
                pair_type = "Exact"

            elif distance <= HASH_DISTANCE:
                similar_count += 1
                pair_type = "Similar"

            else:
                continue

            writer.writerow([
                path1.as_posix(),
                path2.as_posix(),
                pair_type,
                distance
            ])

    print(f"Проверено изображений: {len(images)}")
    print(f"Пар одинаковых файлов: {exact_count}")
    print(f"Пар похожих изображений: {similar_count}")
    print(f"Результаты: {OUTPUT}")


if __name__ == "__main__":
    main()