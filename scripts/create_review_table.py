from pathlib import Path
import csv

SOURCE = Path("reports/annotation_check")
OUTPUT = Path("reports/annotation_review.csv")


with OUTPUT.open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.writer(file, delimiter=";")

    writer.writerow([
        "Номер",
        "Изображение",
        "Группа",
        "Статус",
        "Замечания"
    ])

    number = 1

    for folder, group in [
        (SOURCE, "Случайное"),
        (SOURCE / "small_objects", "Малые объекты")
    ]:
        for image in sorted(folder.glob("*.jpg")):
            writer.writerow([
                number,
                image.name,
                group,
                "Не проверено",
                ""
            ])

            number += 1

print(f"Создана таблица на {number - 1} изображений")