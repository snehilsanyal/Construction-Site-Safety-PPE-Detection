from pathlib import Path

DATASET = Path("data/dataset")

CLASSES = [
    "Excavator",
    "Gloves",
    "Hardhat",
    "Ladder",
    "Mask",
    "NO-Hardhat",
    "NO-Mask",
    "NO-Safety Vest",
    "Person",
    "SUV",
    "Safety Cone",
    "Safety Vest",
    "bus",
    "dump truck",
    "fire hydrant",
    "machinery",
    "mini-van",
    "sedan",
    "semi",
    "trailer",
    "truck and trailer",
    "truck",
    "van",
    "vehicle",
    "wheel loader"
]


def analyze_split(split):
    images = list((DATASET / split / "images").glob("*.jpg"))
    labels = list((DATASET / split / "labels").glob("*.txt"))

    counts = [0] * len(CLASSES)

    for label in labels:
        for line in label.read_text(encoding="utf-8").splitlines():
            if line.strip():
                class_id = int(line.split()[0])
                counts[class_id] += 1

    print(f"\nВыборка: {split}")
    print(f"Изображений: {len(images)}")
    print(f"Файлов разметки: {len(labels)}")

    for i in range(len(CLASSES)):
        print(f"{i:2} {CLASSES[i]:20} {counts[i]}")


analyze_split("train")
analyze_split("test")