# PPE Detection for Construction Site Safety using YoloV8
![Alt text](assets/videoconstruc2.gif)
> 4,764 workers died on the job in 2020 (3.4 per 100,000 full-time equivalent workers). Workers in transportation and material moving occupations and construction and extraction occupations accounted for nearly half of all fatal occupational injuries (47.4 percent), representing 1,282 and 976 workplace deaths, respectively. 
>
> *Occupational Safety and Health Administration (US Department of Labour)*


## Introduction

There have been various accidents in construction sites, due to the lack of safety equipments for workers. The aim of this project was to detect PPE on a worker, which can be further used for tracking and triggerring alarm (safety monitoring) in future. We use the dataset provided by Roboflow on [**Construction Site Safety Image Dataset**](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety). 

For easier use the dataset is already uploaded here: [**Kaggle Dataset**](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow).

The dataset consists of 2801 image samples with labels in YoloV8 format. These images are split into `train: 2605`, `valid: 114` and `test: 82` sets. Each folder consists of `images` and `labels` folders.

There are 10 classes to detect from the dataset: 

**'Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest', 'Person', 'Safety Cone', 'Safety Vest', 'machinery', 'vehicle'**


![](assets/ppe.webp)


## Setup

The code was run on Kaggle, with a P100 GPU. We installed the `ultralytics` library by [**Ultralytics**](https://docs.ultralytics.com) to run YoloV8 custom object detection on the dataset.

For more information check out this notebook: [**Check yo'self before you wreck yo'self - CSS EDA**](https://www.kaggle.com/code/snehilsanyal/check-yo-self-before-you-wreck-yo-self-css-eda). 

**Note:** This repository contains all the results, visualizations and best model after custom training on the dataset.

## File Hierarchy

1. `data` folder consists of the yaml file required for training. It also contains 3 folders `train`, `valid` and `test`. Each of these folders have 2 subfolders `images` (with .jpg files) and `labels` (with .txt annotations).
2. `results` folder consists of the prediction results of the model, confusion matrix plot, visualizations of the train and valid batches and PR curves.
3. `models` folder consists of 2 models, `yolov8n.pt` which is the pre-trained model on COCO128.yaml and `best.pt` which is the custom trained yolov8n model on our dataset.
4. `source_files` folder consists of videos and images for evaluation of our custom trained model.
5. `output` folder consists of output produced by our custom object detection model after 100 epochs of training.



## Code

```
├───.ipynb_checkpoints
├───assets
├───data
├───├──data.yaml
├───├──ppe_data.yaml
│   ├───test
│   │   ├───images
│   │   └───labels
│   ├───train
│   │   ├───images
│   │   └───labels
│   └───valid
│       ├───images
│       └───labels
├───models
├───output
│   └───output_yolov8n_100e
├───results
└───source_files
```

## Results

The training of YoloV8n model was done for 100 epochs and was completed in 2.719 hours. After training, we get the following results:

![Alt text](results/confusion_matrix.png)

![Alt text](results/train_batch14672.jpg)

![Alt text](results/val_batch2_pred.jpg)

![Alt text](results/results.png)

## Outputs

![Alt text](output/output_yolov8n_100e/construction-safety.jpg)
![Alt text](output/output_yolov8n_100e/portrait-of-woman-with-mask-and-man-with-safety-glasses-on-a-construction-HX01FH.jpg)
![Alt text](output/output_yolov8n_100e/two-young-construction-workers-wearing-555864.jpg)
## Future Work

1. Train the model for more epochs.
2. Compare with 4 other models by YoloV8.
3. Create ID tracking of workers and save bounding boxes of workers not wearing proper PPE.
4. ML App deployment with alarm trigerring.

# Лабораторная работа №3. Обнаружение СИЗ с YOLOv8

## Описание проекта

Проект посвящён исследованию методов промышленной видеоаналитики с использованием нейронной сети YOLOv8.

Основная задача — обнаружение людей, средств индивидуальной защиты и признаков их отсутствия на изображениях.

В рамках лабораторной работы выполнены подготовка датасета, обучение моделей, сравнение экспериментальных конфигураций, анализ ошибок, измерение производительности и проверка устойчивости к ухудшению качества изображений.

## Целевые классы

| ID | Класс | Описание |
|---:|---|---|
| 0 | Gloves | Защитные перчатки |
| 1 | Hardhat | Защитная каска |
| 2 | Mask | Защитная маска |
| 3 | NO-Hardhat | Отсутствие каски |
| 4 | NO-Mask | Отсутствие маски |
| 5 | NO-Safety Vest | Отсутствие защитного жилета |
| 6 | Person | Человек |
| 7 | Safety Vest | Защитный жилет |

## Датасет

Используется специализированный набор данных Construction Site Safety PPE Detection, версия 30, лицензия CC BY 4.0.

После подготовки датасет содержит 602 изображения и 3522 размеченных объекта.

| Выборка | Изображений | Групп | Объектов |
|---|---:|---:|---:|
| Train | 420 | 182 | 2539 |
| Val | 91 | 51 | 479 |
| Test | 91 | 71 | 504 |
| Всего | 602 | 304 | 3522 |

Разбиение выполнено по группам связанных изображений с проверкой отсутствия пересечений по именам файлов, SHA-256-хешам и идентификаторам групп.

Подробная информация об источнике, подготовке и ограничениях данных приведена в [паспорте датасета](data/README.md).

## Эксперименты

- E0 — предобученная модель YOLOv8n без дополнительного обучения.
- E1 — обучение YOLOv8n с размером изображения 320.
- E2 — обучение YOLOv8n с размером изображения 416.

Для E1 и E2 использовались одинаковые исходные веса, 20 эпох обучения, batch = 4, seed = 42 и deterministic = True.

Обучение выполнялось на CPU в Google Colab.

## Результаты

### Качество на тестовой выборке

| Метрика | E1 | E2 |
|---|---:|---:|
| Precision | 0.603 | 0.645 |
| Recall | 0.328 | 0.392 |
| mAP50 | 0.338 | 0.423 |
| mAP50-95 | 0.174 | 0.225 |

### Производительность

| Показатель | E1 | E2 |
|---|---:|---:|
| Время обучения, мин. | 27.77 | 45.11 |
| Средняя задержка, мс | 55.31 | 71.69 |
| Медианная задержка, мс | 42.78 | 62.04 |
| p95, мс | 130.40 | 121.52 |
| FPS | 18.08 | 13.95 |

Основной конфигурацией выбрана E2 на основании результатов проверочной выборки.

Увеличение разрешения позволило повысить качество распознавания, но привело к увеличению вычислительных затрат.

## Структура проекта

- `configs/` — конфигурации датасета и экспериментов.
- `data/` — данные и паспорт датасета.
- `scripts/` — программы подготовки данных, обучения, оценки и анализа результатов.
- `tests/` — автоматические тесты.
- `notebooks/` — блокнот Google Colab с проведёнными экспериментами.
- `reports/` — отчёт, графики, таблицы, веса моделей и галерея ошибок.
- `requirements.txt` — зависимости для подготовки данных.
- `requirements-ml.txt` — дополнительные зависимости машинного обучения.

## Установка и запуск

### Создание виртуального окружения

    python -m venv .venv

Активация в Windows PowerShell:

    .\.venv\Scripts\Activate.ps1

### Установка зависимостей

    python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements-ml.txt

### Подготовка данных

Исходный и подготовленный датасеты не включены в Git-репозиторий.

Необходимо скачать исходный набор данных и выполнить его подготовку согласно описанию в `data/README.md`.

Подготовленный датасет должен находиться в каталоге `data/ppe/` и содержать следующие папки:

    data/ppe/
        train/
            images/
            labels/
        val/
            images/
            labels/
        test/
            images/
            labels/

Зафиксированное разбиение хранится в `reports/split_manifest.csv`.

### Обучение моделей

    python scripts/train.py --config configs/e1.yaml
    python scripts/train.py --config configs/e2.yaml

Повторное обучение не является обязательным: лучшие веса обеих моделей сохранены в каталоге `reports/`.

### Оценка качества

    python scripts/evaluate.py --experiment e1 --split test
    python scripts/evaluate.py --experiment e2 --split test

### Распознавание объектов

    python scripts/predict.py --source data/ppe/test/images --experiment e2

### Анализ ошибок

    python scripts/analyze_errors.py --predictions runs/ppe/e2_predictions/labels

При повторном запуске необходимо указать фактическое имя каталога с предсказаниями.

### Измерение производительности

    python scripts/benchmark.py --experiment e1
    python scripts/benchmark.py --experiment e2

### Проверка устойчивости

    python scripts/robustness.py

### Автоматические тесты

    python -m pytest tests -v

Результат локального тестирования:

    14 passed in 16.58s

Результаты повторных экспериментов сохраняются в каталоге `runs/`.

## Анализ ошибок

Подготовлена галерея из 14 примеров ошибок, включающая ложные обнаружения, пропущенные объекты, ошибки локализации, путаницу классов и вероятные ошибки исходной разметки.

[Галерея ошибок](reports/error_gallery/)

## Ограничения

Разработанная модель является экспериментальным прототипом.

Из-за недостаточной полноты обнаружения нарушений и наличия ложных срабатываний модель не предназначена для самостоятельного принятия решений в области промышленной безопасности.

Необходима дополнительная проверка результатов человеком.

## Документация и результаты

- [Итоговый отчёт лабораторной работы](reports/lab03-report.md)
- [Паспорт датасета](data/README.md)
- [Эксперимент E0](reports/e0.md)
- [Результаты E1](reports/e1/)
- [Результаты E2](reports/e2/)
- [Тестирование E1](reports/e1_test/)
- [Тестирование E2](reports/e2_test/)
- [Системная оценка](reports/system_evaluation/)
- [Блокнот Google Colab](notebooks/lab03_ppe.ipynb)

## Использование искусственного интеллекта

При выполнении работы использовался ChatGPT для объяснения теоретического материала, разработки программ, подготовки тестов, анализа результатов и оформления документации.

Представленные численные результаты получены в ходе фактически выполненных экспериментов.

## Исходный проект

Работа выполнена на основе репозитория:

https://github.com/snehilsanyal/Construction-Site-Safety-PPE-Detection

## Дополнительный эксперимент E3. Экспорт в ONNX

Лучшая модель E2 экспортирована в формат ONNX для исследования возможности ускорения вычислений на CPU без снижения качества распознавания.

Сравнение выполнено на локальном компьютере AMD Ryzen 5 3500U с использованием одинаковых 91 тестового изображения.

| Показатель | PyTorch | ONNX |
|---|---:|---:|
| Средняя задержка, мс | 125.85 | 81.67 |
| Медианная задержка, мс | 115.99 | 76.99 |
| p95, мс | 200.15 | 107.09 |
| FPS | 7.95 | 12.24 |
| mAP50 | 0.418825 | 0.418825 |
| mAP50-95 | 0.221149 | 0.221149 |
| Размер модели, МиБ | 6.17 | 12.10 |

ONNX обеспечил ускорение приблизительно в 1.54 раза при сохранении значений mAP.

Все 91 тестовое изображение прошли проверку численной близости выходных тензоров.

### Воспроизведение эксперимента

Установка зависимостей:

    python -m pip install -r requirements-onnx.txt

Экспорт модели:

    python scripts/export_onnx.py

Сравнение производительности и численного расхождения:

    python scripts/compare_onnx.py

Сравнение качества:

    python scripts/evaluate_onnx.py

[Результаты дополнительного эксперимента](reports/onnx_comparison/)

[Экспортированная модель ONNX](reports/e2/weights/best.onnx)

Подробное описание эксперимента приведено в разделе 19 итогового отчёта.