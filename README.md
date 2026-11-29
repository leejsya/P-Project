# UROP-P 연구 결과 보고서
- 소속 : IT융합대학 의공학과
- 성명 : 이준서
- 학번 : 202335314
- 연구기간 : 2026.09.03 ~ 2026.12.21

## 1. 연구 제목
> ### **ImageNet 사전학습 모델 기반 유방 초음파 영상 분류 모델 파인튜닝 및 서빙 구현**

## 2. 연구 배경 및 목적
딥러닝(Deep Learning)에서 인공신경망 모델은 주어진 데이터로부터 해당 데이터의 특징과 패턴을 스스로 학습한다. 모델이 더욱 복잡하고 고차원적인 특성을 포착하기 위해선 학습과 검증에 **충분한 양(Quantity)의 데이터**가 확보되어야 하며, 모델이 잘못된 패턴을 학습하지 않도록 **데이터의 질(Quality)** 또한 중요하다.

하지만 일반적으로 의료 데이터는 양과 질적인 측면에서 모두 불리한 부분을 보인다. 환자 개인정보 보호와 윤리적 제약으로 인해 데이터 수를 확보하기 어렵고, 지도학습(Supervised Learning)을 위한 라벨링에 큰 비용과 시간이 요구되며, 악성 사례가 적은 점으로 인해 클래스 불균형이 일어나기 쉽기 때문이다. 또한 의료 영상 데이터의 특성상, 영상이 노이즈에 민감하고 낮은 해상도를 갖는다.

따라서 이 연구에서 **전이학습(Transfer Learning)** 을 통해 위에서 드러난 의료 영상 데이터의 한계점을 극복할 수 있음을 확인하고자 한다. 전이학습을 적용한 모델과 적용하지 않은 모델의 성능을 비교•분석해봄으로써 그 효과를 직접적으로 확인해보고, 의료 영상 분류 특성을 반영하여 모델을 **파인튜닝(Fine-Tuning)** 해본다.\
또한, 해당 모델을 사용자에게 서빙(Serving)할 수 있도록 API로 구현하여 최종적으로 웹 어플리케이션으로 동작할 수 있도록 한다.

본 연구에서는 표준화된 의료 데이터셋을 확보하기 위해 **MedMNIST** 데이터셋을 활용하였다. [1]\
**MedMNIST**는 2D 또는 3D 의료 영상 분류를 위한 대규모 오픈소스 데이터셋으로, 흉부 X-ray, 병리 영상, 초음파 등의 전처리된 다양한 모달리티 영상을 제공한다. 그 중에서도 유방 초음파 모달리티의 **BreastMNIST** 데이터셋을 선택한 이유는 다음과 같다.
1) BreastMNIST는 데이터의 수가 780개로, 매우 적은 편에 속하기 때문에 전이학습의 효과를 기대할 수 있으며, 빠른 반복 학습이 가능하다.
2) 악성 여부를 가리는 이진 분류 문제이므로 모델을 검증하고 평가지표를 해석하는 데 비교적 단순하다.
3) BreastMNIST는 grayscale(1채널) 의료영상 데이터로, 이후에 사전학습 모델로 사용할 3채널의 ImageNet 기반 모델과 도메인 차이로 인한 전이학습의 효과를 추가로 확인해볼 수 있다.
4) BreastMNIST에서 28x28, 64x64, 128x128, 224x224 크기의 다양한 해상도를 지원하므로 사전학습 모델에 따라 요구하는 리사이즈 처리의 부담이 덜 하다.

[1]: Yang, J. et al. (2023). MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data, 10*, 41.

## 3. 연구 내용 및 방법

### 1) 기술 스택 및 환경

|항목|사용 기술|
|:---:|:---|
노트북 환경 | Jupyter Notebook(MPS)
개발환경 | Python 3.14.4
모델학습 | PyTorch 2.13.0
데이터셋 | BreastMNIST(224)
사전학습 모델 | ResNet18
백엔드 | Django 6.1 <br>Django REST Framework 3.18.1
프론트 | Nginx <br>HTML <br>JavaScript
Proxy | Nginx Proxy Manager
인프라 | Docker 29.7.2

### 2) BreastMNIST(224) 데이터셋 분석
BreastMNIST(224)는 원본 이미지 500x500 크기의 유방 초음파 영상 이미지를 cubic spline interpolation을 통해 224x224 크기로 다운샘플링한 데이터셋이다. 이후 사전학습 모델로 사용할 ResNet18이 입력으로 224 크기의 이미지를 요구하므로, 전처리의 편의를 위해 동일하게 224 크기의 데이터셋으로 진행하였다.\
데이터셋은 정상, 양성, 약성의 세 가지 클래스로 분류되지만, 저해상도 이미지를 사용하기 때문에 정상과 양성을 양성으로 정의하여 이진 분류(양성/악성)로 단순화하였다.

데이터셋은 총 780장으로 구성되어 있으며, 머신러닝을 위해 기본적으로 다음과 같은 형태로 분할되어 있다.
<p align="center">
    <img src="README_img/N_samples_bySplit.png" width="500" height="400">
</p>

- `train`: 546장
- `val`: 78장
- `test`: 156장
> 검증 샘플 수가 매우 적어 학습 샘플을 추가로 분할하여 검증샘플을 확보하고자 하였으나,\
데이터 누수(Data Leakage) 방지와 MedMNIST 벤치마크와 성능 비교를 위해 그대로 진행하였다.
---

모든 샘플은 지도학습(supervised learning)을 위한 라벨과 함께 제공되어 **Malignant(악성, 0)** 와 **Benign(양성, 1)** 두 가지 클래스로 분류된다. <u>라벨은 악성 데이터에 초점을 맞추기 위해 benign(양성)을 0으로, malignant(악성)를 1로 직접 변경하였다.</u>\
이와 함께 각 라벨별 샘플 이미지와 데이터 수의 분포를 확인하면 다음과 같다.

<p align="center">
    <img src="README_img/Sample_Images.png" width="280" height="400"> <img src="README_img/N_samples_byClass.png" width="420" height="400">
</p>

> 라벨이 malignant인 샘플 수가 약 27%, benign인 샘플 수가 약 73%로,\
**클래스 불균형**이 매우 심한 데이터셋임을 확인할 수 있다.
---

학습/검증/테스트로 분할된 데이터셋이 각각 균일한 클래스 분포를 갖는지 확인한다.

<p align="center">
    <img src="README_img/Class_Proportion.png" width="500" height="400">
</p>

앞서 말한대로 0과 1은 각각 benign, malignant를 의미하며, 각 클래스별로 학습/검증/테스트 데이터셋에서 차지하는 해당 클래스 샘플 수의 비율을 나타낸다.\
학습/검증/테스트 데이터셋에서 모두 benign 약 73%, malignant 약 27%의 비율을 보이고 있으므로, 각 클래스가 모든 split에 균일하게 분할되었음을 확인할 수 있다.

### 3) ImageNet-1k와 ResNet18 사전학습 모델 분석
**ImageNet-1k**는 이미지 분류 연구에서 가장 널리 쓰이는 벤치마크 데이터셋으로,\
동물, 사물, 자연물 등의 1,000개의 클래스로 분류된 컬러 이미지 총 1,431,167장으로 구성되어 있다.
- 학습 이미지 : 1,281,167장
- 검증 이미지 : 50,000장
- 테스트 이미지 : 100,000장

**ResNet**은 흔히 residual connection, skip connection 등으로 불리는 기법을 적용한 모델 아키텍처로, 입력을 출력에 그대로 반영하는 특성이 있어 안정적인 학습을 가능하게 하는 장점이 있다.\
**ResNet18**은 그중에서도 학습가능한 layer가 18개인 아키텍처를 가리키며, ImageNet 데이터셋으로 학습하여 이미지 인식의 사전학습 모델로 많이 사용된다. 자세한 구조는 다음과 같다.

<p align="center">
    <img src="README_img/ResNet18.png" width=450 height=400>
</p>

> Stage1은 2개의 Residual 블록으로 구성되며,\
Stage1을 제외한 모든 Stage는 (다운샘플링 블록 + Residual 블록)으로 구성된다.

### 4) 데이터 전처리(수정필요)
ResNet18은 3채널 이미지 입력을 요구하므로 모든 샘플이미지를 3채널로 복제하는 전처리가 필요하다. 따라서 모든 샘플에 대해 다음과 같은 전처리를 적용하였다.

```python
base_transform = v2.Compose(
    [
        # 1. 이미지를 텐서로 변환
        v2.ToImage(),
        # 2. 1채널을 3채널로 복제
        v2.Grayscale(num_output_channels=3),
        # 3. 모든 값을 0과 1 사이의 값으로 scaling하고 데이터 타입을 float32로 설정
        v2.ToDtype(dtype=torch.float32, scale=True),
        # 4. 사전학습 모델의 mean과 std값을 기준으로 normalize
        v2.Normalize(mean=base_mean, std=base_std),
    ]
)
```
이때 학습 데이터는 **데이터 증강(Data Augmentation)** 을 추가로 적용하여, 데이터의 다양성을 높이고 모델의 과적합(Overfitting)을 방지하도록 하였다. 구성한 학습 데이터 전처리는 다음과 같다.

```python
train_transform = v2.Compose(
    [
        # 1. 이미지를 텐서로 변환
        v2.ToImage(),
        # 2. 1채널을 3채널로 복제
        v2.Grayscale(num_output_channel=3),
        # 3. 랜덤 상하반전
        v2.RandomHorizontalFlip(),
        # 4. 일부분 잘라내기(224 크기로 다시 resize)
        v2.RandomResizedCrop(size=224, scale=(0.8, 1.0)), # scale : 잘라낼 면적 범위 지정
        # 5. 이미지 회전
        v2.RandomRotation(degrees=10),
        # 6. 모든 값을 0과 1 사이의 값으로 scaling하고 데이터 타입을 float32로 설정
        # 7. 사전학습 모델의 mean과 std값을 기준으로 normalize
        v2.Normalize(mean=base_mean, std=base_std)
    ]
)
```

### 5) 모델 학습
모델 학습은 전체적으로 두 단계로 진행하였다.
- Stage 1 : FC Layer 학습
- Stage 2 : FC Layer + Layer 4 학습

### 6) 모델 서빙 구조

### 7) 웹 어플리케이션 설계


## 3. 연구 결과

### 1) 학습 곡선

### 2) 테스트 및 평가 지표 분석

### 3) 모델 튜닝

### 4) 모델 서빙 API 테스트

### 5) 웹 어플리케이션 동작 

### 6) 추가 기능 구현

<img src="README_img/TrainCurve.png">

- 검은 수직점선을 기준으로 왼쪽은 Stage1, 오른쪽은 Stage2 학습을 나타낸다.

학습 데이터와 검증 데이터 모두 안정적으로 수렴하는 것처럼 보이지만, loss와 accuracy 모두 25 epoch 부근에서 검증 데이터가 학습 데이터와 격차가 벌어지는 것을 볼 수 있다. 이는 학습 데이터의 과적합으로 볼 수 있다.

참고로, 학습 데이터의 그래프에 비해 검즘 데이터의 그래프가 변화 폭이 큰 이유는 검증 데이터의 샘플 수가 적어 작은 오차에도 민감하게 반응하기 때문이다.


<img src="README_img/Classification_Metrics.png">

<img src="README_img/PR_ROC_Curve.png">


완성된 웹 애플리케이션 동작 화면, 실제로 동작함을 보여주기, 구현된 기능 목록

## 4. 기대 효과
- 최종 모델의 아쉬운 성능
- 