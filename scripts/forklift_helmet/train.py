# forklift_helmet 데이터셋으로 YOLO26 모델을 학습하고 이력 JSON을 저장합니다.
"""forklift_helmet 데이터셋으로 YOLO26 모델을 학습하고 이력 JSON을 저장합니다."""

import json
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO

RUN_ID = "train_v1"
BASE_MODEL_PATH = "C:/yolo_project/models/yolo26n.pt"
DATA_YAML_PATH = "C:/yolo_project/datasets/forklift_helmet/data.yaml"
PROJECT_DIR = "C:/yolo_project/models/runs/forklift_helmet"
RUN_DIR = f"{PROJECT_DIR}/{RUN_ID}"
BEST_MODEL_PATH = f"{RUN_DIR}/weights/best.pt"
HISTORY_DIR = Path("C:/yolo_project/history/forklift_helmet")
HISTORY_PATH = HISTORY_DIR / f"{RUN_ID}.json"


def class_map50(metrics):
    names = getattr(metrics, "names", {}) or {}
    if isinstance(names, list):
        names = {i: name for i, name in enumerate(names)}

    values = {}
    for class_id, class_name in names.items():
        try:
            _, _, map50, _ = metrics.box.class_result(int(class_id))
            values[str(class_name)] = round(float(map50), 6)
        except Exception:
            values[str(class_name)] = None
    return values


def save_training_history(metrics):
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": RUN_ID,
        "date": datetime.now().isoformat(timespec="seconds"),
        "epochs": 30,
        "class_map50": class_map50(metrics),
        "best_pt_path": BEST_MODEL_PATH,
    }
    HISTORY_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"학습 이력 저장 완료: {HISTORY_PATH.as_posix()}")


if __name__ == "__main__":
    Path(PROJECT_DIR).mkdir(parents=True, exist_ok=True)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(BASE_MODEL_PATH)
    model.train(
        data=DATA_YAML_PATH,
        epochs=30,
        imgsz=640,
        batch=16,
        device=0,
        workers=2,
        project=PROJECT_DIR,
        name=RUN_ID,
        exist_ok=True,
    )

    best_model = YOLO(BEST_MODEL_PATH)
    metrics = best_model.val(data=DATA_YAML_PATH, split="test")
    save_training_history(metrics)