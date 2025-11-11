import os
import sys
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import json
from typing import List, Tuple, Optional
import pybullet as pb
import pybullet_data
from matplotlib.animation import FuncAnimation
import time

# 프로젝트 루트를 경로에 추가
current_dir = os.path.dirname(os.path.realpath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from environments.smpl_utils import load_smpl_model, SMPLModel
from vae_motion.models import PoseVAE
from vae_motion.train_smpl_vae import SMPLVAETrainer


def smpl_vertices_to_joints(vertices: np.ndarray) -> np.ndarray:
    """
    SMPL 버텍스를 24개 조인트로 변환합니다.
    간단한 구현으로 주요 버텍스들을 조인트로 사용합니다.
    
    Args:
        vertices: SMPL 버텍스 (num_frames, num_vertices, 3)
        
    Returns:
        조인트 위치 (num_frames, 24, 3)
    """
    num_frames, num_vertices, _ = vertices.shape
    
    # SMPL의 주요 조인트 인덱스 (간단한 매핑)
    # 실제로는 J_regressor를 사용해야 하지만, 여기서는 간단한 방법 사용
    joint_indices = [
        0,    # root
        1,    # left_hip
        2,    # right_hip
        3,    # spine1
        4,    # left_knee
        5,    # right_knee
        6,    # spine2
        7,    # left_ankle
        8,    # right_ankle
        9,    # spine3
        10,   # left_foot
        11,   # right_foot
        12,   # neck
        13,   # left_collar
        14,   # right_collar
        15,   # head
        16,   # left_shoulder
        17,   # right_shoulder
        18,   # left_elbow
        19,   # right_elbow
        20,   # left_wrist
        21,   # right_wrist
        22,   # left_hand
        23    # right_hand
    ]
    
    # 버텍스 수에 맞게 인덱스 조정
    joint_indices = [i % num_vertices for i in joint_indices]
    
    joints = vertices[:, joint_indices, :]
    return joints


class PyBulletCharacterRenderer:
    """
    PyBullet을 사용하여 3D 캐릭터를 렌더링하는 클래스
    """
    
    def __init__(self, num_characters=1, camera_distance=6.0):
        self.num_characters = num_characters
        self.camera_distance = camera_distance
        
        # PyBullet 클라이언트 초기화
        self.physics_client = pb.connect(pb.GUI)
        pb.setAdditionalSearchPath(pybullet_data.getDataPath())
        pb.setGravity(0, 0, -9.81)
        
        # 카메라 설정
        pb.resetDebugVisualizerCamera(
            cameraDistance=camera_distance,
            cameraYaw=45,
            cameraPitch=-10,
            cameraTargetPosition=[0, 0, 1]
        )
        
        # 바닥 평면 추가
        plane_id = pb.loadURDF("plane.urdf")
        
        # 캐릭터들을 위한 구체들 생성
        self.character_bodies = []
        self.joint_spheres = []
        
        # 각 캐릭터에 대해 24개 조인트 구체 생성
        for char_idx in range(num_characters):
            char_bodies = []
            for joint_idx in range(24):
                # 조인트별로 다른 크기 설정
                if joint_idx == 0:  # root
                    radius = 0.1
                elif joint_idx in [1, 2, 4, 5, 7, 8]:  # 다리 조인트
                    radius = 0.08
                elif joint_idx in [16, 17, 18, 19, 20, 21]:  # 팔 조인트
                    radius = 0.06
                else:  # 기타 조인트
                    radius = 0.05
                
                # 구체 생성
                sphere_id = pb.createMultiBody(
                    baseMass=0.1,
                    baseCollisionShapeIndex=pb.createCollisionShape(pb.GEOM_SPHERE, radius=radius),
                    baseVisualShapeIndex=pb.createVisualShape(pb.GEOM_SPHERE, radius=radius, rgbaColor=[0.8, 0.6, 0.4, 1.0]),
                    basePosition=[char_idx * 2, 0, 1]
                )
                char_bodies.append(sphere_id)
            
            self.character_bodies.append(char_bodies)
        
        # 뼈대 연결을 위한 선들 (간단한 스켈레톤)
        self.skeleton_connections = [
            (0, 1), (0, 2), (0, 3),  # root to hips and spine
            (1, 4), (2, 5),  # hips to knees
            (4, 7), (5, 8),  # knees to ankles
            (3, 6), (6, 9), (9, 12),  # spine chain
            (12, 13), (12, 14), (12, 15),  # neck to shoulders and head
            (13, 16), (14, 17),  # collar to shoulders
            (16, 18), (17, 19),  # shoulders to elbows
            (18, 20), (19, 21),  # elbows to wrists
            (20, 22), (21, 23),  # wrists to hands
        ]
    
    def update_character_positions(self, joints: np.ndarray, character_idx: int = 0):
        """
        캐릭터의 조인트 위치를 업데이트합니다.
        
        Args:
            joints: 조인트 위치 (24, 3)
            character_idx: 캐릭터 인덱스
        """
        if character_idx >= len(self.character_bodies):
            return
        
        char_bodies = self.character_bodies[character_idx]
        
        # 각 조인트 위치 업데이트
        for joint_idx, body_id in enumerate(char_bodies):
            if joint_idx < joints.shape[0]:
                position = joints[joint_idx]
                # PyBullet 좌표계로 변환 (y와 z 스왑)
                pb_position = [position[0], position[2], position[1]]
                pb.resetBasePositionAndOrientation(body_id, pb_position, [0, 0, 0, 1])
    
    def render_frame(self, joints: np.ndarray, character_idx: int = 0):
        """
        한 프레임을 렌더링합니다.
        
        Args:
            joints: 조인트 위치 (24, 3)
            character_idx: 캐릭터 인덱스
        """
        self.update_character_positions(joints, character_idx)
        
        # 뼈대 연결선 그리기 (선택사항)
        # self.draw_skeleton(joints, character_idx)
        
        # 렌더링
        pb.stepSimulation()
        time.sleep(0.01)  # 프레임 레이트 조절
    
    def draw_skeleton(self, joints: np.ndarray, character_idx: int = 0):
        """
        뼈대 연결선을 그립니다.
        """
        for start_idx, end_idx in self.skeleton_connections:
            if start_idx < joints.shape[0] and end_idx < joints.shape[0]:
                start_pos = joints[start_idx]
                end_pos = joints[end_idx]
                
                # PyBullet 좌표계로 변환
                start_pb = [start_pos[0], start_pos[2], start_pos[1]]
                end_pb = [end_pos[0], end_pos[2], end_pos[1]]
                
                # 선 그리기
                pb.addUserDebugLine(start_pb, end_pb, [1, 1, 1], 2)
    
    def close(self):
        """렌더러를 닫습니다."""
        pb.disconnect()


class SMPLVAEPlayer:
    """
    학습된 SMPL VAE를 사용하여 모션을 생성하고 시각화하는 클래스
    """
    
    def __init__(self, 
                 smpl_path: str,
                 vae_model_path: str,
                 device: str = 'cpu'):
        """
        Args:
            smpl_path: SMPL 모델 파일 경로
            vae_model_path: 학습된 VAE 모델 파일 경로
            device: 사용할 디바이스
        """
        self.device = device
        
        # SMPL 모델 로드
        self.smpl_model = load_smpl_model(smpl_path, device)
        
        # VAE 모델 로드
        self.load_vae_model(vae_model_path)
        
        # 모델 정보
        model_info = self.smpl_model.get_model_info()
        self.num_vertices = model_info['num_vertices']
        self.input_size = self.num_vertices * 3
        
    def load_vae_model(self, model_path: str):
        """VAE 모델을 로드합니다."""
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # 모델 설정 가져오기
        model_config = checkpoint['model_config']
        
        # 정규화 파라미터
        normalization = {
            'mode': 'zscore',
            'avg': 0.0,
            'std': 1.0,
            'min': -1.0,
            'max': 1.0
        }
        
        # VAE 모델 초기화
        self.vae_model = PoseVAE(
            frame_size=model_config['input_size'],
            latent_size=model_config['latent_size'],
            num_condition_frames=1,
            num_future_predictions=1,
            normalization=normalization
        ).to(self.device)
        
        # 모델 가중치 로드
        self.vae_model.load_state_dict(checkpoint['model_state_dict'])
        self.vae_model.eval()
        
        # 설정 저장
        self.latent_size = model_config['latent_size']
        self.hidden_size = model_config['hidden_size']
        
        print(f"VAE 모델 로드 완료: {model_path}")
        print(f"  잠재 크기: {self.latent_size}")
        print(f"  은닉 크기: {self.hidden_size}")
        
    def generate_motion_sequence(self, 
                                num_frames: int = 60,
                                latent_interpolation: bool = True,
                                noise_scale: float = 0.1) -> torch.Tensor:
        """
        모션 시퀀스를 생성합니다.
        
        Args:
            num_frames: 생성할 프레임 수
            latent_interpolation: 잠재 공간 보간 사용 여부
            noise_scale: 노이즈 스케일
            
        Returns:
            모션 시퀀스 (num_frames, num_vertices, 3)
        """
        self.vae_model.eval()
        
        with torch.no_grad():
            if latent_interpolation:
                # 잠재 공간에서 보간하여 부드러운 모션 생성
                z_start = torch.randn(1, self.latent_size).to(self.device) * noise_scale
                z_end = torch.randn(1, self.latent_size).to(self.device) * noise_scale
                
                # 선형 보간
                alphas = torch.linspace(0, 1, num_frames).to(self.device)
                z_sequence = []
                
                for alpha in alphas:
                    z_interp = (1 - alpha) * z_start + alpha * z_end
                    z_sequence.append(z_interp)
                
                z_sequence = torch.cat(z_sequence, dim=0)
            else:
                # 랜덤 잠재 벡터 시퀀스
                z_sequence = torch.randn(num_frames, self.latent_size).to(self.device) * noise_scale
            
            # 조건 데이터 생성 (간단한 0 텐서)
            condition = torch.zeros(z_sequence.shape[0], self.input_size).to(self.device)
            
            # 디코더를 통한 모션 생성
            motion_flat = self.vae_model.decode(z_sequence, condition)
            
            # 버텍스 형태로 변환
            motion_vertices = motion_flat.view(num_frames, self.num_vertices, 3)
            
        return motion_vertices
    
    def generate_diverse_motions(self, 
                                num_motions: int = 5,
                                frames_per_motion: int = 60) -> List[torch.Tensor]:
        """
        다양한 모션들을 생성합니다.
        
        Args:
            num_motions: 생성할 모션 수
            frames_per_motion: 각 모션의 프레임 수
            
        Returns:
            모션 리스트
        """
        motions = []
        
        for i in range(num_motions):
            print(f"모션 {i+1}/{num_motions} 생성 중...")
            
            # 다양한 노이즈 스케일로 모션 생성
            noise_scale = 0.05 + (i * 0.02)  # 0.05 ~ 0.13
            motion = self.generate_motion_sequence(
                num_frames=frames_per_motion,
                latent_interpolation=True,
                noise_scale=noise_scale
            )
            motions.append(motion)
            
        return motions
    
    def visualize_motion_3d(self, 
                           motion: torch.Tensor,
                           save_path: Optional[str] = None,
                           show_animation: bool = True,
                           use_3d_character: bool = False):
        """
        3D 모션을 시각화합니다.
        
        Args:
            motion: 모션 데이터 (num_frames, num_vertices, 3)
            save_path: 저장 경로 (None이면 저장하지 않음)
            show_animation: 애니메이션 표시 여부
            use_3d_character: 3D 캐릭터 렌더링 사용 여부
        """
        motion_np = motion.cpu().numpy()
        num_frames = motion_np.shape[0]
        
        if use_3d_character:
            # 3D 캐릭터 렌더링
            self.visualize_motion_3d_character(motion_np, save_path)
        else:
            # 기존 점 기반 시각화
            self.visualize_motion_points(motion_np, save_path, show_animation)
    
    def visualize_motion_3d_character(self, motion_np: np.ndarray, save_path: Optional[str] = None):
        """
        3D 캐릭터로 모션을 시각화합니다.
        
        Args:
            motion_np: 모션 데이터 (num_frames, num_vertices, 3)
            save_path: 저장 경로
        """
        print("3D 캐릭터 렌더링 시작...")
        
        # SMPL 버텍스를 조인트로 변환
        joints = smpl_vertices_to_joints(motion_np)  # (num_frames, 24, 3)
        
        # PyBullet 렌더러 초기화
        renderer = PyBulletCharacterRenderer(num_characters=1, camera_distance=8.0)
        
        try:
            # 각 프레임을 렌더링
            for frame_idx in range(joints.shape[0]):
                print(f"프레임 {frame_idx + 1}/{joints.shape[0]} 렌더링 중...")
                
                # 현재 프레임의 조인트 위치
                current_joints = joints[frame_idx]  # (24, 3)
                
                # 캐릭터 위치 업데이트 및 렌더링
                renderer.render_frame(current_joints, character_idx=0)
                
                # 사용자 입력 대기 (선택사항)
                # input("다음 프레임으로 이동하려면 Enter를 누르세요...")
            
            print("3D 캐릭터 렌더링 완료!")
            print("창을 닫으려면 아무 키나 누르세요...")
            
            # 사용자가 창을 닫을 때까지 대기
            input()
            
        except KeyboardInterrupt:
            print("사용자에 의해 중단되었습니다.")
        finally:
            renderer.close()
    
    def visualize_motion_points(self, motion_np: np.ndarray, save_path: Optional[str] = None, show_animation: bool = True):
        """
        점 기반으로 모션을 시각화합니다 (기존 방식).
        
        Args:
            motion_np: 모션 데이터 (num_frames, num_vertices, 3)
            save_path: 저장 경로
            show_animation: 애니메이션 표시 여부
        """
        num_frames = motion_np.shape[0]
        
        if show_animation:
            # 애니메이션 시각화
            fig = plt.figure(figsize=(12, 8))
            ax = fig.add_subplot(111, projection='3d')
            
            # 좌표축 범위 설정
            x_min, x_max = motion_np[:, :, 0].min(), motion_np[:, :, 0].max()
            y_min, y_max = motion_np[:, :, 1].min(), motion_np[:, :, 1].max()
            z_min, z_max = motion_np[:, :, 2].min(), motion_np[:, :, 2].max()
            
            ax.set_xlim([x_min, x_max])
            ax.set_ylim([y_min, y_max])
            ax.set_zlim([z_min, z_max])
            
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_title('SMPL Motion Visualization (Points)')
            
            # 첫 번째 프레임 표시
            scatter = ax.scatter(motion_np[0, :, 0], 
                               motion_np[0, :, 1], 
                               motion_np[0, :, 2], 
                               c='b', alpha=0.6, s=1)
            
            def animate(frame):
                ax.clear()
                ax.set_xlim([x_min, x_max])
                ax.set_ylim([y_min, y_max])
                ax.set_zlim([z_min, z_max])
                ax.set_xlabel('X')
                ax.set_ylabel('Y')
                ax.set_zlabel('Z')
                ax.set_title(f'SMPL Motion - Frame {frame+1}/{num_frames}')
                
                ax.scatter(motion_np[frame, :, 0], 
                          motion_np[frame, :, 1], 
                          motion_np[frame, :, 2], 
                          c='b', alpha=0.6, s=1)
                
                return ax,
            
            from matplotlib.animation import FuncAnimation
            anim = FuncAnimation(fig, animate, frames=num_frames, 
                               interval=100, blit=False, repeat=True)
            
            if save_path:
                anim.save(save_path, writer='pillow', fps=10)
                print(f"애니메이션 저장됨: {save_path}")
            
            plt.show()
        else:
            # 정적 시각화 (첫 번째, 중간, 마지막 프레임)
            fig, axes = plt.subplots(1, 3, figsize=(18, 6), subplot_kw={'projection': '3d'})
            
            frames_to_show = [0, num_frames//2, num_frames-1]
            titles = ['First Frame', 'Middle Frame', 'Last Frame']
            
            for i, (frame_idx, title) in enumerate(zip(frames_to_show, titles)):
                ax = axes[i]
                ax.scatter(motion_np[frame_idx, :, 0], 
                          motion_np[frame_idx, :, 1], 
                          motion_np[frame_idx, :, 2], 
                          c='b', alpha=0.6, s=1)
                ax.set_xlabel('X')
                ax.set_ylabel('Y')
                ax.set_zlabel('Z')
                ax.set_title(title)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"시각화 저장됨: {save_path}")
            
            plt.show()
    
    def analyze_motion_statistics(self, motion: torch.Tensor) -> dict:
        """
        모션 통계를 분석합니다.
        
        Args:
            motion: 모션 데이터 (num_frames, num_vertices, 3)
            
        Returns:
            통계 정보
        """
        motion_np = motion.cpu().numpy()
        
        # 기본 통계
        stats = {
            'num_frames': motion_np.shape[0],
            'num_vertices': motion_np.shape[1],
            'mean_position': np.mean(motion_np, axis=(0, 1)),
            'std_position': np.std(motion_np, axis=(0, 1)),
            'min_position': np.min(motion_np, axis=(0, 1)),
            'max_position': np.max(motion_np, axis=(0, 1)),
        }
        
        # 모션 범위 계산
        motion_range = stats['max_position'] - stats['min_position']
        stats['motion_range'] = motion_range
        stats['total_motion_range'] = np.sum(motion_range)
        
        # 프레임 간 변화량
        frame_diffs = np.diff(motion_np, axis=0)
        stats['mean_frame_diff'] = np.mean(np.linalg.norm(frame_diffs, axis=2))
        stats['max_frame_diff'] = np.max(np.linalg.norm(frame_diffs, axis=2))
        
        return stats
    
    def save_motion_data(self, motion: torch.Tensor, save_path: str):
        """
        모션 데이터를 저장합니다.
        
        Args:
            motion: 모션 데이터
            save_path: 저장 경로
        """
        motion_np = motion.cpu().numpy()
        np.save(save_path, motion_np)
        print(f"모션 데이터 저장됨: {save_path}")
        print(f"  형태: {motion_np.shape}")
        print(f"  데이터 타입: {motion_np.dtype}")
    
    def load_motion_data(self, load_path: str) -> torch.Tensor:
        """
        모션 데이터를 로드합니다.
        
        Args:
            load_path: 로드 경로
            
        Returns:
            모션 데이터
        """
        motion_np = np.load(load_path)
        motion_tensor = torch.from_numpy(motion_np).float().to(self.device)
        print(f"모션 데이터 로드됨: {load_path}")
        print(f"  형태: {motion_tensor.shape}")
        return motion_tensor


def main():
    parser = argparse.ArgumentParser(description='SMPL VAE 모션 생성 및 시각화')
    parser.add_argument('--smpl_path', type=str, 
                       default='../environments/SMPL_MALE.npz',
                       help='SMPL 모델 파일 경로')
    parser.add_argument('--vae_model_path', type=str, 
                       default='models/smpl_vae_final.pt',
                       help='학습된 VAE 모델 파일 경로')
    parser.add_argument('--device', type=str, default='auto',
                       help='사용할 디바이스 (auto, cpu, cuda)')
    parser.add_argument('--num_frames', type=int, default=60,
                       help='생성할 프레임 수')
    parser.add_argument('--num_motions', type=int, default=3,
                       help='생성할 모션 수')
    parser.add_argument('--noise_scale', type=float, default=0.1,
                       help='노이즈 스케일')
    parser.add_argument('--save_animation', action='store_true',
                       help='애니메이션 저장 여부')
    parser.add_argument('--use_3d_character', action='store_true',
                       help='3D 캐릭터 렌더링 사용 (PyBullet)')
    parser.add_argument('--output_dir', type=str, default='output',
                       help='출력 디렉토리')
    
    args = parser.parse_args()
    
    # 디바이스 설정
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"사용 디바이스: {device}")
    
    # 출력 디렉토리 생성
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 플레이어 초기화
    player = SMPLVAEPlayer(
        smpl_path=args.smpl_path,
        vae_model_path=args.vae_model_path,
        device=device
    )
    
    # 다양한 모션 생성
    print(f"\n{args.num_motions}개의 모션 생성 중...")
    motions = player.generate_diverse_motions(
        num_motions=args.num_motions,
        frames_per_motion=args.num_frames
    )
    
    # 각 모션 분석 및 시각화
    for i, motion in enumerate(motions):
        print(f"\n=== 모션 {i+1} 분석 ===")
        
        # 통계 분석
        stats = player.analyze_motion_statistics(motion)
        print(f"프레임 수: {stats['num_frames']}")
        print(f"버텍스 수: {stats['num_vertices']}")
        print(f"평균 위치: {stats['mean_position']}")
        print(f"모션 범위: {stats['motion_range']}")
        print(f"총 모션 범위: {stats['total_motion_range']:.4f}")
        print(f"평균 프레임 변화: {stats['mean_frame_diff']:.4f}")
        
        # 시각화
        save_path = os.path.join(args.output_dir, f"motion_{i+1}_visualization.png")
        player.visualize_motion_3d(
            motion, 
            save_path=save_path,
            show_animation=False,
            use_3d_character=args.use_3d_character
        )
        
        # 애니메이션 저장 (요청된 경우)
        if args.save_animation:
            anim_path = os.path.join(args.output_dir, f"motion_{i+1}_animation.gif")
            player.visualize_motion_3d(
                motion,
                save_path=anim_path,
                show_animation=True
            )
        
        # 데이터 저장
        data_path = os.path.join(args.output_dir, f"motion_{i+1}.npy")
        player.save_motion_data(motion, data_path)
        
        # 통계 저장
        stats_path = os.path.join(args.output_dir, f"motion_{i+1}_stats.json")
        with open(stats_path, 'w') as f:
            json.dump({k: v.tolist() if isinstance(v, np.ndarray) else v 
                      for k, v in stats.items()}, f, indent=2)
        print(f"통계 저장됨: {stats_path}")
    
    print(f"\n모든 모션 생성 및 분석 완료!")
    print(f"출력 디렉토리: {args.output_dir}")


if __name__ == "__main__":
    main()
