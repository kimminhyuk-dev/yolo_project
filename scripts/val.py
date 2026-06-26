from ultralytics import YOLO

if __name__ == "__main__":
    # 내가 학습시킨 모델
    model = YOLO("C:/yolo_project/models/runs/helmet_v1/weights/best.pt")

    # test 폴더로 정확도 측정 (split='test')
    metrics = model.val(
        data="C:/yolo_project/datasets/helmet_ppe/data.yaml",
        split="test",  # ← test 데이터로 채점 (기본은 val)
    )

    print(f"전체 mAP50: {metrics.box.map50:.3f}")
    print(f"전체 mAP50-95: {metrics.box.map:.3f}")
