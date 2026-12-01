from pathlib import Path
from collections import Counter
import re

DATASET = Path("data/dataset")

groups = Counter()

for split in ["train", "test"]:
    images = (DATASET / split / "images").glob("*.jpg")

    for image in images:
        name = image.name.split(".rf.")[0]

        video = re.search(r"(.+?_mp4)-\d+", name)

        if video:
            group = video.group(1)
        elif name.startswith("youtube-"):
            group = "youtube"
        else:
            group = "unknown"

        groups[group] += 1

print("Группы изображений:\n")

for group, count in groups.most_common():
    print(f"{group:40} {count}")

print(f"\nВсего изображений: {sum(groups.values())}")