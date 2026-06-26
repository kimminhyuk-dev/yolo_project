# forklift_helmet 학습 모델을 test split으로 검증하고 mAP 결과를 출력합니다.
"""forklift_helmet 학습 모델을 test split으로 검증하고 mAP 결과를 출력합니다."""

from pathlib import Path

from ultralytics import YOLO

MODEL_PATH = "C:/yolo_project/models/runs/forklift_helmet/train_v1/weights/best.pt"
DATA_YAML_PATH = "C:/yolo_project/datasets/forklift_helmet/data.yaml"


if __name__ == "__main__":
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(f"학습된 모델을 찾을 수 없습니다: {MODEL_PATH}")

    model = YOLO(MODEL_PATH)
    metrics = model.val(data=DATA_YAML_PATH, split="test")

    print(f"전체 mAP50: {metrics.box.map50:.3f}")
    print(f"전체 mAP50-95: {metrics.box.map:.3f}")