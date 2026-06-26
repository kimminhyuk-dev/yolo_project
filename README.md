# YOLO26 기반 지게차/안전모 탐지 (EHS Watch)

## 목적

CCTV 영상에서 지게차와 안전모 착용 작업자를 동시에 검출하기 위한 YOLO26 기반 객체 탐지 프로젝트입니다.
현장 EHS 모니터링을 목표로 하며, 지게차 접근 상황과 작업자 보호구 착용 여부를 함께 확인할 수 있도록 구성합니다.

## 기술스택

- Python
- Ultralytics YOLO26
- PyTorch (CUDA)
- NVIDIA RTX 4080

## 폴더 구조

```text
yolo_project/
├─ datasets/                 # 데이터셋 위치, 이미지는 Git에 포함하지 않음. data.yaml만 추적
│  ├─ helmet_ppe/
│  └─ forklift_helmet/
├─ models/                   # 원본 모델과 학습 결과, Git에 포함하지 않음
│  └─ runs/
├─ scripts/                  # 학습/검증/추론 스크립트
│  └─ forklift_helmet/
├─ outputs/                  # 추론 결과, Git에 포함하지 않음
├─ history/                  # 학습 이력 JSON 저장
└─ venv/                     # 로컬 가상환경, Git에 포함하지 않음
```

## 학습 실행법

```powershell
python scripts/forklift_helmet/train.py
```

또는 프로젝트 venv를 직접 사용할 경우:

```powershell
C:/yolo_project/venv/Scripts/python.exe C:/yolo_project/scripts/forklift_helmet/train.py
```

## 현재 결과

- forklift mAP: 0.82
- person mAP: 0.75
- helmet: 데이터 부족으로 보강 예정

## Git 관리 원칙

데이터셋 이미지, 모델 가중치(`.pt`), 학습 결과, 추론 결과는 Git에 포함하지 않습니다.
코드, 설정 파일, 문서, 학습 이력 JSON만 버전 관리합니다.