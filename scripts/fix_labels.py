from pathlib import Path

DATASET = Path("data/prepared")

# Установить True после подтверждения наличия жилета.
FIX_VEST = True

VEST_FILE = (
    "image_435_jpg.rf."
    "75796c9d6cf761c1043a8e5cc4493c25.txt"
)

BAD_IMAGE = (
    "video_CDC-YOUTUBE_mp4-50_jpg.rf."
    "06953cb42074ecc11c513c8ceebc91bb"
)


def fix_vest_label():
    label = DATASET / "train/labels" / VEST_FILE

    lines = label.read_text(encoding="utf-8").splitlines()

    corrected = []

    for line in lines:
        parts = line.split()

        if parts and parts[0] == "5":
            parts[0] = "7"

        corrected.append(" ".join(parts))

    label.write_text(
        "\n".join(corrected),
        encoding="utf-8"
    )

    print("Исправлен класс жилета:", label.name)


def remove_bad_image():
    image = DATASET / "train/images" / (BAD_IMAGE + ".jpg")
    label = DATASET / "train/labels" / (BAD_IMAGE + ".txt")

    image.unlink(missing_ok=True)
    label.unlink(missing_ok=True)

    print("Исключено изображение:", image.name)


def main():
    if FIX_VEST:
        fix_vest_label()
    else:
        print("Исправление класса жилета пропущено")

    remove_bad_image()

    print("Подготовка разметки завершена")


if __name__ == "__main__":
    main()