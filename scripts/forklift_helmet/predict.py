# forklift_helmet 학습 모델로 test 이미지를 추론하고 결과 이미지를 저장합니다.
"""forklift_helmet 학습 모델로 test 이미지를 추론하고 결과 이미지를 저장합니다."""

from pathlib import Path

from ultralytics import YOLO

MODEL_PATH = "C:/yolo_project/models/runs/forklift_helmet/train_v1/weights/best.pt"
SOURCE_DIR = "C:/yolo_project/datasets/forklift_helmet/test/images"
OUTPUT_PROJECT_DIR = "C:/yolo_project/outputs/forklift_helmet"


if __name__ == "__main__":
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(f"학습된 모델을 찾을 수 없습니다: {MODEL_PATH}")

    Path(OUTPUT_PROJECT_DIR).mkdir(parents=True, exist_ok=True)

    model = YOLO(MODEL_PATH)
    results = model(
        SOURCE_DIR,
        save=True,
        project=OUTPUT_PROJECT_DIR,
        name="predict_v1",
        exist_ok=True,
    )

    print(f"추론 완료: {len(results)}장 처리")
    print("결과 폴더: C:/yolo_project/outputs/forklift_helmet/predict_v1")