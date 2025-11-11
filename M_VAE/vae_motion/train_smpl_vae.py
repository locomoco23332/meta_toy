import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

# 프로젝트 루트를 경로에 추가
current_dir = os.path.dirname(os.path.realpath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from environments.smpl_utils import load_smpl_model, create_smpl_dataset
from vae_motion.models import AutoEncoder, Encoder, Decoder, PoseVAE


class SMPLVAETrainer:
    """
    SMPL 모델을 사용하여 VAE를 학습하는 클래스
    """
    
    def __init__(self, 
                 smpl_path: str,
                 device: str = 'cpu',
                 latent_size: int = 32,
                 hidden_size: int = 256,
                 learning_rate: float = 1e-4,
                 beta: float = 1.0,
                 log_dir: str = None):
        """
        Args:
            smpl_path: SMPL 모델 파일 경로
            device: 사용할 디바이스
            latent_size: 잠재 공간 차원
            hidden_size: 은닉층 크기
            learning_rate: 학습률
            beta: VAE의 베타 파라미터
            log_dir: TensorBoard 로그 디렉토리
        """
        self.device = device
        self.latent_size = latent_size
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.beta = beta
        
        # TensorBoard writer 초기화
        self.use_tensorboard = log_dir is not None
        if self.use_tensorboard:
            if log_dir is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                log_dir = os.path.join(os.path.dirname(__file__), "runs", f"smpl_vae_{timestamp}")
            
            self.log_dir = log_dir
            self.writer = SummaryWriter(log_dir)
            print(f"TensorBoard 로그 디렉토리: {log_dir}")
        else:
            self.log_dir = None
            self.writer = None
            print("TensorBoard 로깅이 비활성화되었습니다.")
        
        # SMPL 모델 로드
        self.smpl_model = load_smpl_model(smpl_path, device)
        
        # 모델 정보 가져오기
        model_info = self.smpl_model.get_model_info()
        self.num_vertices = model_info['num_vertices']
        self.input_size = self.num_vertices * 3  # x, y, z 좌표
        
        # VAE 모델 초기화
        self.init_models()
        
        # 옵티마이저 초기화
        self.optimizer = optim.Adam(self.vae_model.parameters(), lr=learning_rate)
        
        # 손실 함수
        self.reconstruction_loss = nn.MSELoss()
        
        # 학습 히스토리
        self.train_losses = []
        self.val_losses = []
        self.recon_losses = []
        self.kl_losses = []
        
    def init_models(self):
        """VAE 모델들을 초기화합니다."""
        # 정규화 파라미터 (실제 데이터로부터 계산해야 함)
        normalization = {
            'mode': 'zscore',
            'avg': 0.0,
            'std': 1.0,
            'min': -1.0,
            'max': 1.0
        }
        
        # PoseVAE 모델 초기화
        self.vae_model = PoseVAE(
            frame_size=self.input_size,
            latent_size=self.latent_size,
            num_condition_frames=1,
            num_future_predictions=1,
            normalization=normalization
        ).to(self.device)
        
        print(f"VAE 모델 초기화 완료:")
        print(f"  입력 크기: {self.input_size}")
        print(f"  잠재 크기: {self.latent_size}")
        print(f"  은닉 크기: {self.hidden_size}")
        
    def create_dataset(self, num_samples: int = 10000) -> TensorDataset:
        """
        SMPL 데이터셋을 생성합니다.
        
        Args:
            num_samples: 생성할 샘플 수
            
        Returns:
            PyTorch TensorDataset
        """
        print(f"SMPL 데이터셋 생성 중... ({num_samples} 샘플)")
        
        # SMPL 데이터 생성
        smpl_data = create_smpl_dataset(self.smpl_model, num_samples, self.device)
        
        # 버텍스 데이터를 평면화 (batch_size, num_vertices * 3)
        vertices_flat = smpl_data['vertices'].view(num_samples, -1)
        
        # 데이터셋 생성
        dataset = TensorDataset(vertices_flat)
        
        print(f"데이터셋 생성 완료: {vertices_flat.shape}")
        return dataset
    
    def train_epoch(self, dataloader: DataLoader, epoch: int = 0) -> dict:
        """
        한 에포크를 학습합니다.
        
        Args:
            dataloader: 데이터 로더
            epoch: 현재 에포크 번호
            
        Returns:
            학습 통계
        """
        self.vae_model.train()
        total_recon_loss = 0.0
        total_kl_loss = 0.0
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (vertices,) in enumerate(tqdm(dataloader, desc="Training")):
            vertices = vertices.to(self.device)
            
            # VAE 포워드 패스
            recon_vertices, mu, logvar = self.vae_model(vertices, vertices)  # condition으로 같은 데이터 사용
            
            # 손실 계산
            recon_loss = self.reconstruction_loss(recon_vertices, vertices)
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            
            # 전체 손실
            loss = recon_loss + self.beta * kl_loss
            
            # 역전파
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # 통계 업데이트
            total_recon_loss += recon_loss.item()
            total_kl_loss += kl_loss.item()
            total_loss += loss.item()
            num_batches += 1
            
            # TensorBoard 로깅 (배치 단위)
            if self.use_tensorboard and batch_idx % 10 == 0:  # 10 배치마다 로깅
                global_step = epoch * len(dataloader) + batch_idx
                self.writer.add_scalar('Loss/Batch/Reconstruction', recon_loss.item(), global_step)
                self.writer.add_scalar('Loss/Batch/KL_Divergence', kl_loss.item(), global_step)
                self.writer.add_scalar('Loss/Batch/Total', loss.item(), global_step)
                self.writer.add_scalar('Learning/Learning_Rate', self.optimizer.param_groups[0]['lr'], global_step)
                
                # 잠재 공간 통계
                self.writer.add_scalar('Latent/Mean_Mu', mu.mean().item(), global_step)
                self.writer.add_scalar('Latent/Mean_Logvar', logvar.mean().item(), global_step)
                self.writer.add_scalar('Latent/Std_Mu', mu.std().item(), global_step)
        
        return {
            'recon_loss': total_recon_loss / num_batches,
            'kl_loss': total_kl_loss / num_batches,
            'total_loss': total_loss / num_batches
        }
    
    def validate(self, dataloader: DataLoader) -> dict:
        """
        검증을 수행합니다.
        
        Args:
            dataloader: 검증 데이터 로더
            
        Returns:
            검증 통계
        """
        self.vae_model.eval()
        total_recon_loss = 0.0
        total_kl_loss = 0.0
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch_idx, (vertices,) in enumerate(tqdm(dataloader, desc="Validation")):
                vertices = vertices.to(self.device)
                
                # VAE 포워드 패스
                recon_vertices, mu, logvar = self.vae_model(vertices, vertices)  # condition으로 같은 데이터 사용
                
                # 손실 계산
                recon_loss = self.reconstruction_loss(recon_vertices, vertices)
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                
                # 전체 손실
                loss = recon_loss + self.beta * kl_loss
                
                # 통계 업데이트
                total_recon_loss += recon_loss.item()
                total_kl_loss += kl_loss.item()
                total_loss += loss.item()
                num_batches += 1
        
        return {
            'recon_loss': total_recon_loss / num_batches,
            'kl_loss': total_kl_loss / num_batches,
            'total_loss': total_loss / num_batches
        }
    
    def train(self, 
              num_epochs: int = 100,
              batch_size: int = 32,
              train_samples: int = 10000,
              val_samples: int = 2000,
              save_interval: int = 10):
        """
        VAE 모델을 학습합니다.
        
        Args:
            num_epochs: 학습 에포크 수
            batch_size: 배치 크기
            train_samples: 학습 샘플 수
            val_samples: 검증 샘플 수
            save_interval: 모델 저장 간격
        """
        print(f"VAE 학습 시작:")
        print(f"  에포크 수: {num_epochs}")
        print(f"  배치 크기: {batch_size}")
        print(f"  학습 샘플: {train_samples}")
        print(f"  검증 샘플: {val_samples}")
        
        # 데이터셋 생성
        train_dataset = self.create_dataset(train_samples)
        val_dataset = self.create_dataset(val_samples)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # 학습 루프
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # 학습
            train_stats = self.train_epoch(train_loader, epoch)
            
            # 검증
            val_stats = self.validate(val_loader)
            
            # 통계 저장
            self.train_losses.append(train_stats['total_loss'])
            self.val_losses.append(val_stats['total_loss'])
            self.recon_losses.append(train_stats['recon_loss'])
            self.kl_losses.append(train_stats['kl_loss'])
            
            # TensorBoard 로깅 (에포크 단위)
            if self.use_tensorboard:
                self.writer.add_scalar('Loss/Epoch/Train_Total', train_stats['total_loss'], epoch)
                self.writer.add_scalar('Loss/Epoch/Train_Reconstruction', train_stats['recon_loss'], epoch)
                self.writer.add_scalar('Loss/Epoch/Train_KL', train_stats['kl_loss'], epoch)
                self.writer.add_scalar('Loss/Epoch/Validation_Total', val_stats['total_loss'], epoch)
                self.writer.add_scalar('Loss/Epoch/Validation_Reconstruction', val_stats['recon_loss'], epoch)
                self.writer.add_scalar('Loss/Epoch/Validation_KL', val_stats['kl_loss'], epoch)
                
                # 히스토그램 로깅 (모델 파라미터)
                if epoch % 10 == 0:
                    for name, param in self.vae_model.named_parameters():
                        if param.grad is not None:
                            self.writer.add_histogram(f'Parameters/{name}', param, epoch)
                            self.writer.add_histogram(f'Gradients/{name}', param.grad, epoch)
            
            # 결과 출력
            print(f"Train Loss: {train_stats['total_loss']:.6f} "
                  f"(Recon: {train_stats['recon_loss']:.6f}, KL: {train_stats['kl_loss']:.6f})")
            print(f"Val Loss: {val_stats['total_loss']:.6f} "
                  f"(Recon: {val_stats['recon_loss']:.6f}, KL: {val_stats['kl_loss']:.6f})")
            
            # 모델 저장
            if (epoch + 1) % save_interval == 0:
                self.save_model(f"smpl_vae_epoch_{epoch+1}.pt")
        
        # 최종 모델 저장
        self.save_model("smpl_vae_final.pt")
        
        # 샘플 생성 및 시각화
        if self.use_tensorboard:
            self.log_generated_samples(epoch=num_epochs-1)
        
        # 학습 곡선 플롯
        self.plot_training_curves()
        
        # TensorBoard writer 닫기
        if self.use_tensorboard:
            self.writer.close()
            print(f"TensorBoard 로그가 저장되었습니다: {self.log_dir}")
            print(f"TensorBoard 실행 명령: tensorboard --logdir {self.log_dir}")
        
    def save_model(self, filename: str):
        """모델을 저장합니다."""
        save_path = os.path.join(os.path.dirname(__file__), "models", filename)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        torch.save({
            'model_state_dict': self.vae_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'recon_losses': self.recon_losses,
            'kl_losses': self.kl_losses,
            'model_config': {
                'latent_size': self.latent_size,
                'hidden_size': self.hidden_size,
                'input_size': self.input_size,
                'beta': self.beta
            }
        }, save_path)
        
        print(f"모델 저장됨: {save_path}")
    
    def load_model(self, filename: str):
        """모델을 로드합니다."""
        load_path = os.path.join(os.path.dirname(__file__), "models", filename)
        
        checkpoint = torch.load(load_path, map_location=self.device)
        self.vae_model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.recon_losses = checkpoint.get('recon_losses', [])
        self.kl_losses = checkpoint.get('kl_losses', [])
        
        print(f"모델 로드됨: {load_path}")
    
    def plot_training_curves(self):
        """학습 곡선을 플롯합니다."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # 전체 손실
        axes[0, 0].plot(self.train_losses, label='Train')
        axes[0, 0].plot(self.val_losses, label='Validation')
        axes[0, 0].set_title('Total Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        
        # 재구성 손실
        axes[0, 1].plot(self.recon_losses, label='Train')
        axes[0, 1].set_title('Reconstruction Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        
        # KL 손실
        axes[1, 0].plot(self.kl_losses, label='Train')
        axes[1, 0].set_title('KL Loss')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].legend()
        
        # 검증 손실
        axes[1, 1].plot(self.val_losses, label='Validation')
        axes[1, 1].set_title('Validation Loss')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].legend()
        
        plt.tight_layout()
        
        # 저장
        save_path = os.path.join(os.path.dirname(__file__), "models", "training_curves.png")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.show()
        
        print(f"학습 곡선 저장됨: {save_path}")
    
    def generate_samples(self, num_samples: int = 10) -> torch.Tensor:
        """
        학습된 VAE를 사용하여 샘플을 생성합니다.
        
        Args:
            num_samples: 생성할 샘플 수
            
        Returns:
            생성된 버텍스 (num_samples, num_vertices, 3)
        """
        self.vae_model.eval()
        
        with torch.no_grad():
            # 랜덤 잠재 벡터 생성
            z = torch.randn(num_samples, self.latent_size).to(self.device)
            
            # 조건 데이터 생성 (간단한 0 텐서)
            condition = torch.zeros(num_samples, self.input_size).to(self.device)
            
            # 디코더를 통한 샘플 생성
            generated_flat = self.vae_model.decode(z, condition)
            
            # 버텍스 형태로 변환
            generated_vertices = generated_flat.view(num_samples, self.num_vertices, 3)
            
        return generated_vertices
    
    def log_generated_samples(self, epoch: int, num_samples: int = 5):
        """
        생성된 샘플을 TensorBoard에 로깅합니다.
        
        Args:
            epoch: 현재 에포크
            num_samples: 생성할 샘플 수
        """
        print("TensorBoard용 샘플 생성 중...")
        
        # 샘플 생성
        samples = self.generate_samples(num_samples)
        
        # 각 샘플에 대한 통계 계산
        for i, sample in enumerate(samples):
            sample_np = sample.cpu().numpy()
            
            # 기본 통계
            mean_pos = np.mean(sample_np, axis=0)
            std_pos = np.std(sample_np, axis=0)
            
            # TensorBoard에 통계 로깅
            self.writer.add_scalar(f'Generated_Samples/Sample_{i}/Mean_X', mean_pos[0], epoch)
            self.writer.add_scalar(f'Generated_Samples/Sample_{i}/Mean_Y', mean_pos[1], epoch)
            self.writer.add_scalar(f'Generated_Samples/Sample_{i}/Mean_Z', mean_pos[2], epoch)
            
            self.writer.add_scalar(f'Generated_Samples/Sample_{i}/Std_X', std_pos[0], epoch)
            self.writer.add_scalar(f'Generated_Samples/Sample_{i}/Std_Y', std_pos[1], epoch)
            self.writer.add_scalar(f'Generated_Samples/Sample_{i}/Std_Z', std_pos[2], epoch)
            
            # 3D 포인트 클라우드 시각화 (간단한 버전)
            if i == 0:  # 첫 번째 샘플만 상세 시각화
                # 샘플 포인트들을 히스토그램으로 시각화
                self.writer.add_histogram('Generated_Samples/Vertices_X', sample_np[:, 0], epoch)
                self.writer.add_histogram('Generated_Samples/Vertices_Y', sample_np[:, 1], epoch)
                self.writer.add_histogram('Generated_Samples/Vertices_Z', sample_np[:, 2], epoch)
        
        # 전체 샘플들의 다양성 측정
        all_samples = torch.cat([s.flatten() for s in samples], dim=0)
        diversity = torch.std(all_samples).item()
        self.writer.add_scalar('Generated_Samples/Diversity', diversity, epoch)
        
        print(f"✅ {num_samples}개 샘플이 TensorBoard에 로깅되었습니다.")


def main():
    parser = argparse.ArgumentParser(description='SMPL VAE 학습')
    parser.add_argument('--smpl_path', type=str, 
                       default='../environments/SMPL_MALE.npz',
                       help='SMPL 모델 파일 경로')
    parser.add_argument('--device', type=str, default='auto',
                       help='사용할 디바이스 (auto, cpu, cuda)')
    parser.add_argument('--latent_size', type=int, default=32,
                       help='잠재 공간 차원')
    parser.add_argument('--hidden_size', type=int, default=256,
                       help='은닉층 크기')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='학습률')
    parser.add_argument('--beta', type=float, default=1.0,
                       help='VAE 베타 파라미터')
    parser.add_argument('--num_epochs', type=int, default=100,
                       help='학습 에포크 수')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='배치 크기')
    parser.add_argument('--train_samples', type=int, default=10000,
                       help='학습 샘플 수')
    parser.add_argument('--val_samples', type=int, default=2000,
                       help='검증 샘플 수')
    parser.add_argument('--save_interval', type=int, default=10,
                       help='모델 저장 간격')
    parser.add_argument('--log_dir', type=str, default=None,
                       help='TensorBoard 로그 디렉토리')
    parser.add_argument('--no_tensorboard', action='store_true',
                       help='TensorBoard 로깅 비활성화')
    
    args = parser.parse_args()
    
    # 디바이스 설정
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"사용 디바이스: {device}")
    
    # TensorBoard 로그 디렉토리 설정
    log_dir = None if args.no_tensorboard else args.log_dir
    
    # 트레이너 초기화
    trainer = SMPLVAETrainer(
        smpl_path=args.smpl_path,
        device=device,
        latent_size=args.latent_size,
        hidden_size=args.hidden_size,
        learning_rate=args.learning_rate,
        beta=args.beta,
        log_dir=log_dir
    )
    
    # 학습 시작
    trainer.train(
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        train_samples=args.train_samples,
        val_samples=args.val_samples,
        save_interval=args.save_interval
    )
    
    # 샘플 생성 테스트
    print("\n샘플 생성 테스트...")
    samples = trainer.generate_samples(num_samples=5)
    print(f"생성된 샘플 형태: {samples.shape}")


if __name__ == "__main__":
    main()
