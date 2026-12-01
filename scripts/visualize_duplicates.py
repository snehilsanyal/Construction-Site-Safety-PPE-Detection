from pathlib import Path
import csv
from PIL import Image, ImageDraw

SOURCE = Path("reports/similar_images.csv")
OUTPUT = Path("reports/similar_pairs")


def draw_pair(path1, path2, distance, number):
    with Image.open(path1) as first:
        image1 = first.convert("RGB")

    with Image.open(path2) as second:
        image2 = second.convert("RGB")

    image1.thumbnail((600, 400))
    image2.thumbnail((600, 400))

    result = Image.new("RGB", (1220, 480), "white")

    result.paste(image1, (5, 65))
    result.paste(image2, (615, 65))

    draw = ImageDraw.Draw(result)

    draw.text(
        (5, 5),
        f"Pair {number} | Distance: {distance}",
        fill="black"
    )

    draw.text(
        (5, 30),
        path1.name.split(".rf.")[0],
        fill="black"
    )

    draw.text(
        (615, 30),
        path2.name.split(".rf.")[0],
        fill="black"
    )

    result.save(OUTPUT / f"pair_{number:02}.jpg")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    with SOURCE.open(encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, delimiter=";")

        count = 0

        for row in reader:
            count += 1

            draw_pair(
                Path(row["Image 1"]),
                Path(row["Image 2"]),
                row["Distance"],
                count
            )

    print(f"Создано пар изображений: {count}")
    print(f"Результаты: {OUTPUT}")


if __name__ == "__main__":
    main()