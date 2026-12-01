from PIL import Image, ImageDraw

from scripts.analyze_errors import (
    draw_box,
    calculate_iou
)


def test_visualization_size():
    image = Image.new("RGB", (640, 480))

    original_size = image.size

    draw = ImageDraw.Draw(image)

    draw_box(
        draw,
        [0.5, 0.5, 0.3, 0.3],
        640,
        480,
        "green",
        "Hardhat"
    )

    assert image.size == original_size


def test_identical_boxes():
    box = [1, 0.5, 0.5, 0.2, 0.2]

    assert abs(calculate_iou(box, box) - 1) < 0.000001


def test_non_overlapping_boxes():
    box1 = [1, 0.2, 0.2, 0.1, 0.1]
    box2 = [1, 0.8, 0.8, 0.1, 0.1]

    assert calculate_iou(box1, box2) == 0


def test_partial_overlap():
    box1 = [1, 0.5, 0.5, 0.4, 0.4]
    box2 = [1, 0.6, 0.5, 0.4, 0.4]

    result = calculate_iou(box1, box2)

    assert abs(result - 0.6) < 0.000001

