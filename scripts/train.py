from ultralytics import YOLO

if __name__ == "__main__":
    # 1. 사전학습된 yolo26 nano 모델 불러오기
    model = YOLO("C:/yolo_project/models/yolo26n.pt")

    # 2. 학습 시작
    model.train(
        data="C:/yolo_project/datasets/helmet_ppe/data.yaml",  # 우리가 만든 설계도
        epochs=30,  # 전체 데이터를 30번 반복 학습
        imgsz=640,  # 이미지를 640 크기로
        batch=16,  # 한 번에 16장씩 묶어서 학습
        device=0,  # 0번 GPU(4080) 사용
        workers=2,  # 프로세스를 2개로 사용(일꾼2명)
        project="C:/yolo_project/models/runs",  # 결과 저장 위치
        name="helmet_v1",  # 이번 학습 이름
    )
