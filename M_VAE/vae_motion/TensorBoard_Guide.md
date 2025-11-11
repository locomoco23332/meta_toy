# SMPL VAE TensorBoard 시각화 가이드

이 가이드는 SMPL VAE 학습에서 TensorBoard를 사용하여 실시간으로 학습 과정을 모니터링하는 방법을 설명합니다.

## 🚀 빠른 시작

### 1. TensorBoard 설치

```bash
pip install tensorboard
```

### 2. TensorBoard와 함께 학습 시작

```bash
# 방법 1: 자동 TensorBoard 실행
python train_with_tensorboard.py

# 방법 2: 수동 TensorBoard 설정
python train_smpl_vae.py --num_epochs 50 --batch_size 32
```

### 3. TensorBoard 웹 인터페이스 열기

```bash
# 별도 터미널에서 실행
tensorboard --logdir runs

# 브라우저에서 열기
http://localhost:6006
```

## 📊 TensorBoard에서 볼 수 있는 그래프들

### 1. **손실 함수 (Loss)**

#### 배치 단위 손실 (`Loss/Batch/`)
- **Reconstruction**: 재구성 손실 (MSE)
- **KL_Divergence**: KL 발산 손실
- **Total**: 전체 손실 (재구성 + β × KL)

#### 에포크 단위 손실 (`Loss/Epoch/`)
- **Train_Total**: 학습 전체 손실
- **Train_Reconstruction**: 학습 재구성 손실
- **Train_KL**: 학습 KL 손실
- **Validation_Total**: 검증 전체 손실
- **Validation_Reconstruction**: 검증 재구성 손실
- **Validation_KL**: 검증 KL 손실

### 2. **학습 메트릭 (`Learning/`)**
- **Learning_Rate**: 학습률 변화

### 3. **잠재 공간 통계 (`Latent/`)**
- **Mean_Mu**: μ(평균)의 평균값
- **Mean_Logvar**: log(σ²)의 평균값
- **Std_Mu**: μ의 표준편차

### 4. **모델 파라미터 (`Parameters/`, `Gradients/`)**
- 각 레이어의 가중치와 기울기 히스토그램
- 10 에포크마다 업데이트

### 5. **생성된 샘플 (`Generated_Samples/`)**
- **Sample_X/Mean_X,Y,Z**: 각 샘플의 평균 위치
- **Sample_X/Std_X,Y,Z**: 각 샘플의 표준편차
- **Vertices_X,Y,Z**: 버텍스 좌표 분포 히스토그램
- **Diversity**: 생성된 샘플들의 다양성

## 🎛️ 명령행 옵션

### 기본 학습 옵션
```bash
python train_smpl_vae.py \
    --num_epochs 100 \
    --batch_size 32 \
    --train_samples 10000 \
    --val_samples 2000 \
    --latent_size 32 \
    --learning_rate 1e-4 \
    --beta 1.0
```

### TensorBoard 관련 옵션
```bash
# 사용자 정의 로그 디렉토리
python train_smpl_vae.py --log_dir my_experiment_logs

# TensorBoard 비활성화
python train_smpl_vae.py --no_tensorboard
```

## 📈 TensorBoard 사용 팁

### 1. **실시간 모니터링**
- 학습이 시작되면 즉시 TensorBoard에서 그래프를 확인할 수 있습니다
- 브라우저를 새로고침하면 최신 데이터가 업데이트됩니다

### 2. **실험 비교**
```bash
# 여러 실험을 동시에 비교
tensorboard --logdir experiments
```

디렉토리 구조:
```
experiments/
├── run_1/
│   └── events.out.tfevents...
├── run_2/
│   └── events.out.tfevents...
└── run_3/
    └── events.out.tfevents...
```

### 3. **주요 지표 모니터링**

#### 학습이 잘 되고 있는지 확인:
- **재구성 손실**이 감소하는가?
- **KL 손실**이 너무 크지 않은가?
- **검증 손실**이 학습 손실과 비슷하게 감소하는가?

#### 과적합 감지:
- 학습 손실은 감소하지만 검증 손실이 증가
- 검증 손실과 학습 손실의 차이가 커짐

#### VAE 특성 확인:
- **Mean_Mu**가 0 근처에 있는가?
- **Mean_Logvar**가 적절한 범위에 있는가?
- **Diversity**가 충분한가?

### 4. **하이퍼파라미터 튜닝**

#### β (베타) 파라미터 조정:
- β가 너무 크면: KL 손실이 지배적, 재구성 품질 저하
- β가 너무 작으면: 잠재 공간 정규화 부족, 다양성 저하

```bash
# β 값 실험
python train_smpl_vae.py --beta 0.1 --log_dir beta_0.1
python train_smpl_vae.py --beta 1.0 --log_dir beta_1.0
python train_smpl_vae.py --beta 10.0 --log_dir beta_10.0
```

#### 학습률 조정:
```bash
# 학습률 실험
python train_smpl_vae.py --learning_rate 1e-3 --log_dir lr_1e-3
python train_smpl_vae.py --learning_rate 1e-4 --log_dir lr_1e-4
python train_smpl_vae.py --learning_rate 1e-5 --log_dir lr_1e-5
```

## 🎯 실제 사용 예시

### 예시 1: 기본 학습 모니터링
```bash
# 터미널 1: 학습 시작
python train_smpl_vae.py --num_epochs 50

# 터미널 2: TensorBoard 시작
tensorboard --logdir runs

# 브라우저에서 http://localhost:6006 열기
```

### 예시 2: 여러 실험 비교
```bash
# 실험 1: 기본 설정
python train_smpl_vae.py --log_dir experiments/baseline

# 실험 2: 큰 잠재 공간
python train_smpl_vae.py --latent_size 64 --log_dir experiments/latent_64

# 실험 3: 작은 배치 크기
python train_smpl_vae.py --batch_size 16 --log_dir experiments/batch_16

# 모든 실험 비교
tensorboard --logdir experiments
```

### 예시 3: 자동화된 실험
```bash
# 자동으로 TensorBoard도 함께 시작
python train_with_tensorboard.py
```

## 🔧 문제 해결

### TensorBoard가 시작되지 않는 경우:
```bash
# TensorBoard 재설치
pip uninstall tensorboard
pip install tensorboard

# 포트 변경
tensorboard --logdir runs --port 6007
```

### 그래프가 업데이트되지 않는 경우:
- 브라우저 새로고침 (F5)
- 캐시 지우기 (Ctrl+F5)
- 다른 브라우저 시도

### 메모리 부족 오류:
```bash
# 작은 배치 크기 사용
python train_smpl_vae.py --batch_size 8 --train_samples 1000
```

## 📚 TensorBoard 고급 기능

### 1. **태그 필터링**
- 왼쪽 사이드바에서 특정 태그만 선택하여 보기
- 정규식을 사용한 태그 필터링

### 2. **스무딩 (Smoothing)**
- 그래프가 너무 복잡한 경우 스무딩 슬라이더 조정
- 0.0 (스무딩 없음) ~ 0.99 (강한 스무딩)

### 3. **다운로드**
- 그래프를 SVG/PNG 형태로 다운로드
- 데이터를 CSV 형태로 내보내기

### 4. **스칼라 비교**
- 여러 실험의 동일한 메트릭 비교
- X축을 에포크, 시간, 또는 스텝으로 변경

## 🎨 시각화 예시

TensorBoard에서 다음과 같은 그래프들을 볼 수 있습니다:

1. **손실 곡선**: 학습과 검증 손실의 감소 추이
2. **KL vs 재구성**: 두 손실의 균형 확인
3. **잠재 공간**: μ와 σ의 분포 변화
4. **파라미터 히스토그램**: 가중치와 기울기의 분포
5. **생성 품질**: 생성된 샘플의 통계적 특성

## 💡 베스트 프랙티스

1. **실험 이름 명명 규칙**:
   ```
   YYYYMMDD_HHMMSS_description
   20231201_143000_baseline
   20231201_150000_beta_0.1
   ```

2. **정기적인 체크포인트**:
   - `--save_interval` 옵션 사용
   - 중간 결과 저장

3. **실험 노트**:
   - 각 실험의 목적과 설정 기록
   - 결과 분석 및 다음 실험 계획

4. **리소스 관리**:
   - 불필요한 로그 파일 정리
   - 디스크 공간 모니터링

이제 TensorBoard를 활용하여 SMPL VAE 학습을 효과적으로 모니터링하고 최적화할 수 있습니다! 🚀
