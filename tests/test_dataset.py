import csv
from pathlib import Path
import hashlib

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "ppe.yaml"

SPLITS = ["train", "val", "test"]


def load_config():
    with open(CONFIG, encoding="utf-8") as file:
        return yaml.safe_load(file)


def dataset_path():
    config = load_config()

    return (CONFIG.parent / config["path"]).resolve()
def test_yaml_paths():
    config = load_config()
    root = dataset_path()

    assert root.is_dir()

    for split in SPLITS:
        assert split in config
        assert (root / config[split]).is_dir()


def test_classes():
    config = load_config()

    assert config["nc"] == 8

    assert len(config["names"]) == 8

def test_image_count():
    expected = {
        "train": 420,
        "val": 91,
        "test": 91
    }

    root = dataset_path()

    for split in SPLITS:
        images = list(
            (root / split / "images").glob("*.jpg")
        )

        assert len(images) == expected[split]

def test_image_label_pairs():
    root = dataset_path()

    for split in SPLITS:
        images = {
            path.stem
            for path in
            (root / split / "images").glob("*.jpg")
        }

        labels = {
            path.stem
            for path in
            (root / split / "labels").glob("*.txt")
        }

        assert images == labels

def test_label_values():
    root = dataset_path()

    for split in SPLITS:

        labels = (root / split / "labels").glob("*.txt")

        for path in labels:

            for line in path.read_text().splitlines():

                if not line.strip():
                    continue

                values = line.split()

                assert len(values) == 5, path.name

                class_id = int(values[0])

                assert 0 <= class_id < 8, path.name

                x, y, w, h = map(float, values[1:])

                assert 0 <= x <= 1, path.name
                assert 0 <= y <= 1, path.name
                assert 0 < w <= 1, path.name
                assert 0 < h <= 1, path.name

def test_no_data_leakage():
    root = dataset_path()

    filenames = set()
    hashes = set()

    for split in SPLITS:

        split_names = set()
        split_hashes = set()

        images = (root / split / "images").glob("*.jpg")

        for path in images:
            split_names.add(path.name)

            file_hash = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            split_hashes.add(file_hash)

        assert filenames.isdisjoint(split_names)
        assert hashes.isdisjoint(split_hashes)

        filenames.update(split_names)
        hashes.update(split_hashes)

def test_no_group_leakage():
    manifest = ROOT / "reports" / "split_manifest.csv"

    groups = {
        "train": set(),
        "val": set(),
        "test": set()
    }

    with open(manifest, encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, delimiter=";")

        for row in reader:
            split = row["Split"]
            group = row["Group"]

            assert split in SPLITS
            assert group.strip()

            groups[split].add(group)

    assert groups["train"].isdisjoint(groups["val"])
    assert groups["train"].isdisjoint(groups["test"])
    assert groups["val"].isdisjoint(groups["test"])

def test_manifest_matches_dataset():
    manifest = ROOT / "reports" / "split_manifest.csv"
    root = dataset_path()

    expected = set()

    with open(manifest, encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, delimiter=";")

        for row in reader:
            item = (row["Split"], row["Image"])

            assert item not in expected

            expected.add(item)

    actual = set()

    for split in SPLITS:
        images = (root / split / "images").glob("*.jpg")

        for image in images:
            actual.add((split, image.name))

    assert len(expected) == 602
    assert expected == actual

def test_group_consistency():
    groups_path = ROOT / "reports" / "groups.csv"
    manifest = ROOT / "reports" / "split_manifest.csv"

    original_groups = {}

    with open(groups_path, encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, delimiter=";")

        for row in reader:
            name = Path(row["Image"]).name
            original_groups[name] = row["Group"]

    with open(manifest, encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, delimiter=";")

        for row in reader:
            name = row["Image"]

            assert name in original_groups
            assert row["Group"] == original_groups[name]