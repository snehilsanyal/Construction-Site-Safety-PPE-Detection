from pathlib import Path

import yaml
import onnx
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]


def main():
    config_path = ROOT / "configs" / "onnx.yaml"

    with open(config_path, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    model_path = ROOT / config.pop("model")

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    model = YOLO(str(model_path))

    # Экспортируем обученную модель.
    exported_path = Path(model.export(**config))

    # Проверяем корректность структуры ONNX.
    onnx_model = onnx.load(str(exported_path))
    onnx.checker.check_model(onnx_model)

    pt_size = model_path.stat().st_size / (1024 ** 2)
    onnx_size = exported_path.stat().st_size / (1024 ** 2)

    print("\nExport completed successfully")
    print(f"ONNX model: {exported_path}")
    print(f"PyTorch size: {pt_size:.2f} MiB")
    print(f"ONNX size: {onnx_size:.2f} MiB")
    print("ONNX validation: OK")


if __name__ == "__main__":
    main()