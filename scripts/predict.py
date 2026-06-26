from ultralytics import YOLO

if __name__ == "__main__":
    # 내가 학습시킨 모델 불러오기 (원본 yolo26n.pt 아님!)
    model = YOLO("C:/yolo_project/models/runs/helmet_v1/weights/best.pt")

    # test 폴더(안 본 이미지)로 추론
    results = model(
        "C:/yolo_project/datasets/helmet_ppe/test/images",  # 학습에 안 쓴 90장
        save=True,  # 박스 쳐진 결과 이미지 저장
        conf=0.25,  # 25% 이상 확신만 표시
        project="C:/yolo_project/outputs",
        name="predict",
        exist_ok=True,
    )

    print(f"테스트 완료! {len(results)}장 처리됨")
    print("결과는 C:/yolo_project/outputs/predict 폴더 확인")
