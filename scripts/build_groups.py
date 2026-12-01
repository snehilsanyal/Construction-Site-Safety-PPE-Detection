from pathlib import Path
from collections import defaultdict
import csv
import re
import hashlib

DATASET = Path("data/dataset")
SIMILAR = Path("reports/similar_images.csv")
OUTPUT = Path("reports/groups.csv")


def get_source(name):
    name = name.split(".rf.")[0].lower()

    # Убираем обозначения форматов изображений.
    name = re.sub(r"(?:_(?:jpg|jpeg|png))+$", "", name)
    name = name.rstrip("_")

    # Группы, найденные при ручной проверке.
    manual_groups = {
        "cone_demo": [
            "235", "405", "60", "588",
            "616", "627", "ezgif-frame-048"
        ],

        "ppe_demo": [
            "image_23", "image_31", "image_46",
            "image_53", "image_55", "image_120",
            "image_153", "image_170"
        ],

        "workers_demo": [
            "img_5846", "img_5847", "img_5848",
            "img_5850", "img_5851"
        ],

        "inside_demo": [
            "ins27", "ins30"
        ],

        "library_demo": [
            "librairie_51",
            "libreria_09_20_altavista"
        ],

        "office_demo": [
            "mask-wearing-1632932085584",
            "mask-wearing-1632933572733"
        ],

        "racing_demo": [
            "mms_00691", "mms_00692"
        ],

        "production_demo": [
            "nhh_img_141", "nx_img_177"
        ]
    }

    for group, names in manual_groups.items():
        if name in names:
            return group

    # Группировка по началу имени файла.
    if name.startswith("autox"):
        return "autox"

    if name.startswith("class"):
        return "ladder_demo"

    if name.startswith("img_0871"):
        return "mask_demo_1"

    if name.startswith(("img_3100", "img_3103")):
        return "mask_demo_2"

    if name.startswith("img_5024"):
        return "mask_demo_3"

    if name.startswith("img_9949"):
        return "mask_demo_4"

    if name.startswith("inside-merge"):
        return "inside_demo"

    if name.startswith("youtube-"):
        return "youtube"

    # Определяем остальные видеоролики.
    video = re.search(
        r"(.+?)_(mp4|mov|avi)-\d+",
        name
    )

    if video:
        return video.group(1)

    return None


def main():
    images = []

    for split in ["train", "test"]:
        images.extend(
            sorted((DATASET / split / "images").glob("*.jpg"))
        )

    parents = {}

    for image in images:
        path = image.as_posix()
        parents[path] = path

    def find(path):
        while parents[path] != path:
            path = parents[path]

        return path

    def merge(first, second):
        root1 = find(first)
        root2 = find(second)

        if root1 != root2:
            parents[root2] = root1

    sources = {}
    hashes = {}

    # Объединяем по источникам и контрольным хэшам.
    for image in images:
        path = image.as_posix()
        source = get_source(image.name)

        if source is not None:
            if source in sources:
                merge(path, sources[source])
            else:
                sources[source] = path

        sha256 = hashlib.sha256(
            image.read_bytes()
        ).hexdigest()

        if sha256 in hashes:
            merge(path, hashes[sha256])
        else:
            hashes[sha256] = path

    # Объединяем проверенные похожие изображения.
    with SIMILAR.open(encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, delimiter=";")

        for row in reader:
            merge(row["Image 1"], row["Image 2"])

    groups = defaultdict(list)

    for image in images:
        path = image.as_posix()
        groups[find(path)].append(path)

    # Сохраняем идентификаторы групп.
    with OUTPUT.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.writer(file, delimiter=";")

        writer.writerow(["Image", "Group"])

        for number, paths in enumerate(groups.values(), 1):
            group_id = f"group_{number:03}"

            for path in paths:
                writer.writerow([path, group_id])

    print(f"Всего изображений: {len(images)}")
    print(f"Всего групп: {len(groups)}")

    single = 0
    multiple = 0

    for paths in groups.values():
        if len(paths) == 1:
            single += 1
        else:
            multiple += 1

    print(f"Одиночных групп: {single}")
    print(f"Групп из нескольких изображений: {multiple}")

    print("\nРазмеры 10 крупнейших групп:")

    sizes = sorted(
        [len(paths) for paths in groups.values()],
        reverse=True
    )

    for size in sizes[:10]:
        print(size)

    print(f"\nРезультаты сохранены: {OUTPUT}")


if __name__ == "__main__":
    main()