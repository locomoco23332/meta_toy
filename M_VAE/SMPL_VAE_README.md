# SMPL VAE (Skinned Multi-Person Linear Variational Autoencoder)

이 프로젝트는 SMPL (Skinned Multi-Person Linear) 모델을 사용하여 인체 모션을 생성하는 VAE (Variational Autoencoder) 시스템입니다.

## 개요

SMPL 모델은 인체의 형태와 포즈를 파라미터화하여 3D 메시를 생성하는 통계적 인체 모델입니다. 이 프로젝트에서는 SMPL 모델을 사용하여 다양한 인체 모션을 생성하고, VAE를 통해 모션의 잠재 표현을 학습합니다.

## 주요 기능

- **SMPL 모델 로드 및 사용**: SMPL_MALE.npz 파일을 로드하여 인체 모델 생성
- **VAE 학습**: SMPL 데이터를 사용하여 모션 VAE 학습
- **모션 생성**: 학습된 VAE를 사용하여 새로운 모션 시퀀스 생성
- **3D 시각화**: 생성된 모션을 3D로 시각화
- **모션 분석**: 생성된 모션의 통계적 분석

## 파일 구조

```
character-motion-vaes/
├── environments/
│   ├── SMPL_MALE.npz          # SMPL 모델 파일
│   └── smpl_utils.py          # SMPL 유틸리티 클래스
├── vae_motion/
│   ├── train_smpl_vae.py      # SMPL VAE 학습 스크립트
│   ├── play_smpl_vae.py       # 모션 생성 및 시각화 스크립트
│   └── models.py              # VAE 모델 정의
└── SMPL_VAE_README.md         # 이 파일
```

## 설치 및 설정

### 1. 의존성 설치

```bash
pip install torch torchvision torchaudio
pip install numpy matplotlib tqdm
pip install gym  # 기존 프로젝트 의존성
```

### 2. SMPL 모델 확인

`environments/SMPL_MALE.npz` 파일이 있는지 확인하세요. 이 파일은 SMPL 모델의 파라미터를 포함하고 있습니다.

## 사용법

### 1. SMPL 모델 테스트

먼저 SMPL 모델이 제대로 로드되는지 테스트해보세요:

```bash
cd environments
python smpl_utils.py
```

이 스크립트는 SMPL 모델을 로드하고 기본 정보를 출력합니다.

### 2. VAE 학습

SMPL 데이터를 사용하여 VAE를 학습합니다:

```bash
cd vae_motion
python train_smpl_vae.py --num_epochs 50 --batch_size 32 --train_samples 5000
```

#### 주요 매개변수:

- `--smpl_path`: SMPL 모델 파일 경로 (기본값: ../environments/SMPL_MALE.npz)
- `--device`: 사용할 디바이스 (auto, cpu, cuda)
- `--latent_size`: 잠재 공간 차원 (기본값: 32)
- `--hidden_size`: 은닉층 크기 (기본값: 256)
- `--learning_rate`: 학습률 (기본값: 1e-4)
- `--beta`: VAE 베타 파라미터 (기본값: 1.0)
- `--num_epochs`: 학습 에포크 수 (기본값: 100)
- `--batch_size`: 배치 크기 (기본값: 32)
- `--train_samples`: 학습 샘플 수 (기본값: 10000)
- `--val_samples`: 검증 샘플 수 (기본값: 2000)

### 3. 모션 생성 및 시각화

학습된 VAE를 사용하여 모션을 생성하고 시각화합니다:

```bash
python play_smpl_vae.py --num_motions 5 --num_frames 60 --save_animation
```

#### 주요 매개변수:

- `--vae_model_path`: 학습된 VAE 모델 파일 경로 (기본값: models/smpl_vae_final.pt)
- `--num_motions`: 생성할 모션 수 (기본값: 3)
- `--num_frames`: 각 모션의 프레임 수 (기본값: 60)
- `--noise_scale`: 노이즈 스케일 (기본값: 0.1)
- `--save_animation`: 애니메이션 GIF 저장 여부
- `--output_dir`: 출력 디렉토리 (기본값: output)

## 코드 구조

### SMPLModel 클래스 (`environments/smpl_utils.py`)

SMPL 모델을 로드하고 사용하는 주요 클래스입니다.

```python
from environments.smpl_utils import load_smpl_model

# SMPL 모델 로드
smpl_model = load_smpl_model("environments/SMPL_MALE.npz", device="cuda")

# 모델 정보 확인
model_info = smpl_model.get_model_info()
print(f"버텍스 수: {model_info['num_vertices']}")

# 포워드 키네마틱스
pose_params = torch.randn(1, 72)  # 24개 조인트 * 3차원
shape_params = torch.randn(1, 10)  # 베타 파라미터
trans_params = torch.randn(1, 3)   # 글로벌 변환

results = smpl_model.forward_kinematics(pose_params, shape_params, trans_params)
vertices = results['vertices']  # (1, num_vertices, 3)
```

### SMPLVAETrainer 클래스 (`vae_motion/train_smpl_vae.py`)

SMPL 데이터를 사용하여 VAE를 학습하는 클래스입니다.

```python
from vae_motion.train_smpl_vae import SMPLVAETrainer

# 트레이너 초기화
trainer = SMPLVAETrainer(
    smpl_path="environments/SMPL_MALE.npz",
    device="cuda",
    latent_size=32,
    hidden_size=256,
    learning_rate=1e-4,
    beta=1.0
)

# 학습 실행
trainer.train(
    num_epochs=100,
    batch_size=32,
    train_samples=10000,
    val_samples=2000
)
```

### SMPLVAEPlayer 클래스 (`vae_motion/play_smpl_vae.py`)

학습된 VAE를 사용하여 모션을 생성하고 시각화하는 클래스입니다.

```python
from vae_motion.play_smpl_vae import SMPLVAEPlayer

# 플레이어 초기화
player = SMPLVAEPlayer(
    smpl_path="environments/SMPL_MALE.npz",
    vae_model_path="models/smpl_vae_final.pt",
    device="cuda"
)

# 모션 생성
motion = player.generate_motion_sequence(
    num_frames=60,
    latent_interpolation=True,
    noise_scale=0.1
)

# 시각화
player.visualize_motion_3d(motion, show_animation=True)
```

## 출력 파일

### 학습 과정에서 생성되는 파일들:

- `models/smpl_vae_epoch_X.pt`: 각 에포크별 모델 체크포인트
- `models/smpl_vae_final.pt`: 최종 학습된 모델
- `models/training_curves.png`: 학습 곡선 그래프

### 모션 생성에서 생성되는 파일들:

- `output/motion_X.npy`: 생성된 모션 데이터
- `output/motion_X_visualization.png`: 3D 시각화 이미지
- `output/motion_X_animation.gif`: 애니메이션 GIF (--save_animation 옵션 사용 시)
- `output/motion_X_stats.json`: 모션 통계 정보

## 모션 데이터 형식

생성된 모션 데이터는 다음과 같은 형식을 가집니다:

- **형태**: `(num_frames, num_vertices, 3)`
- **데이터 타입**: `float32`
- **좌표계**: 3D Cartesian 좌표 (x, y, z)

각 프레임은 SMPL 모델의 모든 버텍스 위치를 포함합니다.

## 고급 사용법

### 1. 커스텀 SMPL 파라미터 사용

```python
from environments.smpl_utils import SMPLModel

# 커스텀 SMPL 모델 생성
smpl_model = SMPLModel("path/to/smpl_model.npz", device="cuda")

# 특정 포즈 파라미터로 모션 생성
custom_poses = torch.randn(10, 72)  # 10개 프레임의 포즈
custom_shapes = torch.randn(10, 10)  # 10개 프레임의 형태

results = smpl_model.forward_kinematics(custom_poses, custom_shapes)
```

### 2. 잠재 공간 탐색

```python
# 잠재 공간에서 특정 방향으로 보간
z_start = torch.randn(1, latent_size)
z_end = torch.randn(1, latent_size)

# 다양한 보간 비율로 모션 생성
for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
    z_interp = (1 - alpha) * z_start + alpha * z_end
    motion = vae_model.decode(z_interp)
    # 모션 처리...
```

### 3. 모션 편집

```python
# 기존 모션을 잠재 공간으로 인코딩
encoded_motion = vae_model.encode(original_motion)

# 잠재 벡터 수정
modified_latent = encoded_motion + noise_vector

# 수정된 모션 생성
modified_motion = vae_model.decode(modified_latent)
```

## 문제 해결

### 1. 메모리 부족 오류

- 배치 크기를 줄이세요: `--batch_size 16`
- 샘플 수를 줄이세요: `--train_samples 5000`
- GPU 메모리가 부족한 경우 CPU를 사용하세요: `--device cpu`

### 2. 학습이 수렴하지 않는 경우

- 학습률을 조정하세요: `--learning_rate 5e-5`
- 베타 파라미터를 조정하세요: `--beta 0.1`
- 은닉층 크기를 늘리세요: `--hidden_size 512`

### 3. 생성된 모션이 부자연스러운 경우

- 노이즈 스케일을 줄이세요: `--noise_scale 0.05`
- 잠재 공간 보간을 사용하세요: `latent_interpolation=True`
- 더 많은 에포크로 학습하세요: `--num_epochs 200`

## 성능 최적화

### 1. GPU 가속

CUDA가 설치된 경우 자동으로 GPU를 사용합니다:

```bash
python train_smpl_vae.py --device cuda
```

### 2. 배치 크기 최적화

GPU 메모리에 맞는 최대 배치 크기를 찾으세요:

```bash
python train_smpl_vae.py --batch_size 64  # 메모리 허용 시
```

### 3. 데이터 로딩 최적화

대용량 데이터셋의 경우 멀티프로세싱을 사용하세요:

```python
# DataLoader에서 num_workers 설정
train_loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4)
```

## 라이선스

이 프로젝트는 기존 character-motion-vaes 프로젝트의 일부입니다. SMPL 모델 사용 시 해당 라이선스를 준수하세요.

## 참고 자료

- [SMPL: A Skinned Multi-Person Linear Model](https://files.is.tue.mpg.de/black/papers/SMPL2015.pdf)
- [Variational Autoencoders](https://arxiv.org/abs/1312.6114)
- [Character Motion VAE Project](https://github.com/character-motion-vaes)

## 문의사항

문제가 발생하거나 질문이 있으시면 이슈를 생성해주세요.
