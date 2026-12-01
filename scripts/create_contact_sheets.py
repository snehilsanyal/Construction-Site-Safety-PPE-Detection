from pathlib import Path
from PIL import Image, ImageDraw

DATASET = Path("data/dataset")
OUTPUT = Path("reports/contact_sheets")

COLUMNS = 6
ROWS = 5

CELL_WIDTH = 200
CELL_HEIGHT = 170


def main():
    images = []

    for split in ["train", "test"]:
        images.extend(
            (DATASET / split / "images").glob("*.jpg")
        )

    images.sort(key=lambda path: path.name.lower())

    OUTPUT.mkdir(parents=True, exist_ok=True)

    page_size = COLUMNS * ROWS
    page_count = 0

    for start in range(0, len(images), page_size):
        selected = images[start:start + page_size]

        sheet = Image.new(
            "RGB",
            (COLUMNS * CELL_WIDTH, ROWS * CELL_HEIGHT),
            "white"
        )

        draw = ImageDraw.Draw(sheet)

        for i, path in enumerate(selected):
            x = (i % COLUMNS) * CELL_WIDTH
            y = (i // COLUMNS) * CELL_HEIGHT

            with Image.open(path) as source:
                image = source.convert("RGB")
                image.thumbnail((190, 135))

            sheet.paste(image, (x + 5, y + 5))

            name = path.name.split(".rf.")[0]

            draw.text(
                (x + 5, y + 140),
                name[:30],
                fill="black"
            )

        page_count += 1

        sheet.save(
            OUTPUT / f"sheet_{page_count:02}.jpg"
        )

    print(f"Всего изображений: {len(images)}")
    print(f"Создано листов: {page_count}")


if __name__ == "__main__":
    main()