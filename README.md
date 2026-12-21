# 주조 부품 불량 판정 (Casting Defect Detection)

주조(casting) 부품의 상면 이미지를 보고 **정상(OK) / 불량(DEF)** 을 판정하는 이진 분류 프로젝트입니다.
전처리 → 수작업 특징 추출 → 전통 ML 4종 → 딥러닝 2종까지 같은 데이터·같은 분할로 비교했습니다.

> 발표자료: [`casting-presentation-8slide.html`](casting-presentation-8slide.html) (8장, 브라우저로 열기)

## 핵심 결과

| 모델 | 입력 | Val Accuracy | DEF Precision | DEF Recall | DEF F1 |
|---|---|---:|---:|---:|---:|
| **SVM (RBF)** | 밝기+LBP (36차원) | **0.9982** | 1.0000 | 0.9968 | 0.9984 |
| **MLP** | 밝기+LBP+Sobel (41차원) | **0.9982** | 1.0000 | 0.9968 | 0.9984 |
| LightGBM | 밝기+LBP (36차원) | 0.9973 | 0.9984 | 0.9968 | 0.9976 |
| Random Forest | 밝기+LBP (36차원) | 0.9973 | 1.0000 | 0.9953 | 0.9976 |
| ResNet18 | 128×128 이미지 | 0.9963 | 0.9968 | 0.9968 | 0.9968 |
| MobileNetV3-Small (CNN) | 128×128 이미지 | 0.9844 | 0.9858 | 0.9873 | 0.9866 |

Validation 1,093장 기준. 최종 후보인 SVM을 **Test 1,093장**으로 한 번 평가한 결과:

| Accuracy | DEF Precision | DEF Recall | DEF F1 | 혼동행렬 (TN/FP/FN/TP) |
|---:|---:|---:|---:|---|
| 0.9936 | 0.9968 | 0.9921 | 0.9944 | 459 / 2 / 5 / 627 |

- 전체 파이프라인(원본 읽기 → 전처리 → 특징 추출 → 판정) CPU 속도: 약 **29.5 FPS** (평균 33.9 ms/장, 특징이 이미 있을 때 SVM 추론만은 약 6,350 FPS)
- CNN은 OK / REVIEW / NG 3단계 판정(임계값 2개)으로 설계해, 불량 포착률 100%(missed 0건), 자동 NG 정밀도 95.1%, 사람 재확인 비율 16.5%를 얻었습니다.

핵심 관찰: **밝기 + LBP(질감) 36개 특징만으로** 딥러닝과 동등하거나 더 높은 성능이 나왔고, 학습·추론이 훨씬 가볍습니다.
HOG(1,764차원)를 더해도 성능이 오르지 않았습니다. 특징 조합 비교는 `runs/*feature_ablation.csv`에 있습니다.

## 데이터

- 출처: [Real-life industrial dataset of casting product (Kaggle, ravirajsinh45)](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) — 라이선스와 이용 조건은 Kaggle 페이지를 확인하세요.
- 주조 부품 상면 흑백 이미지, 300×300, 클래스 `ok_front` / `def_front` (원본 `data/train`, `data/test`)
- 원본 폴더 기준 train 6,633장(불량 3,758 / 정상 2,875), test 715장(불량 453 / 정상 262)
- Train–Test 간 **중복 이미지 64쌍**(회전·반전 포함)을 MD5로 찾아 Test 쪽 64장을 제외하고, 남은 7,284장을 다시 70/15/15로 분할했습니다. 분할 후 Train/Val/Test 사이 중복은 없습니다(`runs/internal_duplicates.csv`가 빈 파일).
- 이 저장소에는 이미지를 포함하지 않았습니다. 위 링크에서 내려받아 `data/train`, `data/test` 구조로 두면 됩니다.

## 파이프라인

| 단계 | 노트북 | 내용 |
|---|---|---|
| 1 | `1_pre` | 파일 오류·크기 검사, **MD5 중복 검사**(90/180/270° 회전·좌우/상하 반전 포함, 원본 Train–Test 간 중복 64쌍의 Test 쪽 제거), 타원 마스크로 배경 제거, `corner_flatten` 조도 보정, 128×128 리사이즈, **Train/Val/Test = 70/15/15 층화 분할**(5,098 / 1,093 / 1,093) |
| 2 | `2_features` | 특징 추출: Brightness(26), LBP(10), Sobel(5), HOG(1,764) |
| 3-1 ~ 3-4 | `3-*_train` | SVM, LightGBM, MLP, Random Forest. 4개 특징 그룹의 **15개 조합을 5-Fold CV로 비교**(ablation)한 뒤 최고 조합으로 전체 Train 재학습 |
| 4-1 ~ 4-4 | `4-*_val` | 저장된 모델을 불러와 Validation만 평가 (학습 없음) |
| 5-1, 5-2 | `5-1_ResNet_model`, `5-2_CNN_model` | ResNet18, MobileNetV3-Small. 분류층 학습 후 상위 층 미세조정, Val로 임계값 선택 |
| 6 | `6_model_val` | 모델별 Validation 지표 비교표 생성 |
| 7 | `7_SVM_test` | 최종 SVM 모델을 Test로 평가하고 CPU 속도 측정 |

## 설계에서 신경 쓴 점

- **데이터 누수 방지**: 스케일러·imputer는 `Pipeline`으로 묶어 Fold 안에서만 fit, 원본 Train–Test 간 중복 이미지는 분할 전에 제거.
- **평가 분리**: 조합 선택은 Train 내부 CV, 모델 비교는 Val, Test는 최종 후보에만 사용.
- **지표 선택**: 불량을 놓치는 비용이 크므로 Accuracy보다 **DEF Recall / F1**을 우선 보고, 조합 선택도 DEF F1 → Recall → Accuracy 순.
- **조도 보정 검증**: 보정이 기공·경계 같은 결함 정보를 지우지 않는지 `detail_corr`, `edge_ratio`, `clip_fraction`으로 점검.

## 폴더 구조

```
.
├── 1_pre.ipynb ... 7_SVM_test.ipynb   # 위 파이프라인 순서대로 실행
├── casting-presentation-8slide.html   # 발표자료
├── data/                              # 원본 이미지 (저장소 미포함)
└── runs/                              # 중간 산출물
    ├── *_evaluation/                  # 모델별 지표·예측 CSV
    ├── *feature_ablation.csv          # 특징 조합 비교
    ├── joblib/                        # 모델·설정 (용량 때문에 저장소 미포함)
    └── data_clean, data_split/        # 전처리·분할 이미지 (저장소 미포함)
```

## 실행 방법

```bash
pip install numpy pandas scikit-learn lightgbm scikit-image opencv-python joblib matplotlib torch torchvision jupyter
```

1. `data/train`, `data/test`에 이미지를 배치합니다.
2. 노트북을 `1_pre` → `2_features` → `3-*` → `4-*` → `5-*` → `6` → `7` 순서로 실행합니다.
3. ResNet 첫 실행 시 ImageNet 사전학습 가중치를 내려받습니다.

## 한계와 다음 단계

- **중복 판정은 완전 일치(MD5)만** 봅니다. 같은 부품을 약간 다르게 촬영한 거의 같은 이미지는 걸러내지 못하므로, 부품 ID를 알 수 있다면 그룹 단위 분할로 확인해야 합니다. 성능이 99%대로 매우 높은 것도 이런 유사 이미지의 영향 가능성을 배제하지 못합니다.
- 공개 데이터셋 한 종류, 균일한 촬영 환경에서만 검증했습니다. 현장 조명·카메라·부품이 바뀌면 재검증이 필요합니다.
- Val/Test 성능이 모두 99%대로 포화되어 모델 간 차이(수 장 단위)는 통계적으로 유의하다고 보기 어렵습니다. 더 어려운 불량 유형이나 외부 데이터로 비교해야 합니다.
- Test는 SVM만 평가했고, 나머지 모델의 Test 평가는 하지 않았습니다.
