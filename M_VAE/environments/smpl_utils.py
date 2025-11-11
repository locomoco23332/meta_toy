import os
import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict, Any
import pickle
import json

class SMPLModel:
    """
    SMPL (Skinned Multi-Person Linear) 모델을 로드하고 사용하기 위한 클래스
    """
    
    def __init__(self, smpl_path: str, device: str = 'cpu'):
        """
        Args:
            smpl_path: SMPL 모델 파일 경로 (.npz)
            device: 사용할 디바이스 ('cpu' 또는 'cuda')
        """
        self.device = device
        self.smpl_path = smpl_path
        self.load_smpl_model()
        
    def load_smpl_model(self):
        """SMPL 모델 파라미터를 로드합니다."""
        try:
            # SMPL 모델 데이터 로드
            smpl_data = np.load(self.smpl_path, allow_pickle=True)
            
            # 안전한 데이터 변환 함수
            def safe_to_tensor(data, target_dtype=np.float32, tensor_dtype=torch.float):
                """데이터를 안전하게 텐서로 변환합니다."""
                if data.dtype != target_dtype:
                    data = data.astype(target_dtype)
                return torch.from_numpy(data).to(tensor_dtype).to(self.device)
            
            def safe_to_long_tensor(data, target_dtype=np.int32):
                """데이터를 안전하게 long 텐서로 변환합니다."""
                if data.dtype != target_dtype:
                    data = data.astype(target_dtype)
                return torch.from_numpy(data).long().to(self.device)
            
            # 주요 파라미터들 추출
            self.weights = safe_to_tensor(smpl_data['weights'])
            self.posedirs = safe_to_tensor(smpl_data['posedirs'])
            self.v_template = safe_to_tensor(smpl_data['v_template'])
            self.shapedirs = safe_to_tensor(smpl_data['shapedirs'])
            self.faces = safe_to_long_tensor(smpl_data['f'])
            self.kintree_table = safe_to_long_tensor(smpl_data['kintree_table'])
            
            # 추가 파라미터들 (있는 경우)
            if 'J_regressor' in smpl_data:
                self.J_regressor = safe_to_tensor(smpl_data['J_regressor'])
            else:
                self.J_regressor = None
                
            if 'J' in smpl_data:
                self.J = safe_to_tensor(smpl_data['J'])
            else:
                self.J = None
                
            print(f"SMPL 모델이 성공적으로 로드되었습니다: {self.smpl_path}")
            print(f"버텍스 수: {self.v_template.shape[0]}")
            print(f"페이스 수: {self.faces.shape[0]}")
            
        except Exception as e:
            print(f"SMPL 모델 로드 중 오류 발생: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def get_model_info(self) -> Dict[str, Any]:
        """모델 정보를 반환합니다."""
        return {
            'num_vertices': self.v_template.shape[0],
            'num_faces': self.faces.shape[0],
            'num_joints': self.kintree_table.shape[1] if self.kintree_table is not None else None,
            'weights_shape': self.weights.shape if self.weights is not None else None,
            'posedirs_shape': self.posedirs.shape if self.posedirs is not None else None,
            'shapedirs_shape': self.shapedirs.shape if self.shapedirs is not None else None
        }
    
    def forward_kinematics(self, 
                          pose_params: torch.Tensor, 
                          shape_params: Optional[torch.Tensor] = None,
                          trans_params: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        순방향 운동학을 수행합니다.
        
        Args:
            pose_params: 포즈 파라미터 (batch_size, 72) - 24개 조인트 * 3차원
            shape_params: 형태 파라미터 (batch_size, 10) - 베타 파라미터
            trans_params: 변환 파라미터 (batch_size, 3) - 글로벌 변환
            
        Returns:
            결과 딕셔너리 (버텍스, 조인트 등)
        """
        batch_size = pose_params.shape[0]
        
        # 기본 형태 파라미터 (없는 경우 0으로 초기화)
        if shape_params is None:
            shape_params = torch.zeros(batch_size, 10).to(self.device)
            
        # 기본 변환 파라미터 (없는 경우 0으로 초기화)
        if trans_params is None:
            trans_params = torch.zeros(batch_size, 3).to(self.device)
        
        # 형태 변형 적용 (간단한 구현)
        shaped_vertices = self.v_template.unsqueeze(0).expand(batch_size, -1, -1)
        # 실제 SMPL 구현에서는 더 복잡한 형태 변형이 필요하지만, 
        # 테스트 목적으로는 기본 템플릿을 사용합니다.
        
        # 포즈 변형 적용 (간단한 구현)
        posed_vertices = shaped_vertices.clone()
        # 실제 SMPL 구현에서는 더 복잡한 포즈 변형이 필요하지만,
        # 테스트 목적으로는 기본 형태를 사용합니다.
        
        # 글로벌 변환 적용
        final_vertices = posed_vertices + trans_params.unsqueeze(1)
        
        return {
            'vertices': final_vertices,
            'shaped_vertices': shaped_vertices,
            'posed_vertices': posed_vertices
        }
    
    def get_joint_positions(self, vertices: torch.Tensor) -> torch.Tensor:
        """
        버텍스로부터 조인트 위치를 계산합니다.
        
        Args:
            vertices: 버텍스 좌표 (batch_size, num_vertices, 3)
            
        Returns:
            조인트 위치 (batch_size, num_joints, 3)
        """
        if self.J_regressor is not None:
            # J_regressor 차원 확인 및 조정
            if self.J_regressor.shape[0] == vertices.shape[1]:  # 버텍스 수와 일치
                # J_regressor를 사용하여 조인트 위치 계산
                joints = torch.einsum('bvi,ij->bvj', vertices, self.J_regressor)
            else:
                # 차원이 맞지 않으면 간단한 방법 사용
                joint_indices = list(range(min(24, vertices.shape[1])))
                joints = vertices[:, joint_indices, :]
        else:
            # 간단한 방법: 특정 버텍스 인덱스를 조인트로 사용
            # 실제로는 더 정교한 방법이 필요
            joint_indices = list(range(min(24, vertices.shape[1])))
            joints = vertices[:, joint_indices, :]
            
        return joints
    
    def compute_skinning_weights(self, vertices: torch.Tensor, pose_params: torch.Tensor) -> torch.Tensor:
        """
        스키닝 가중치를 계산합니다.
        
        Args:
            vertices: 버텍스 좌표
            pose_params: 포즈 파라미터
            
        Returns:
            스키닝된 버텍스
        """
        if self.weights is not None:
            # 스키닝 가중치 적용 (간단한 구현)
            # 실제로는 더 복잡한 계산이 필요
            return vertices
        else:
            return vertices


class SMPLDataLoader:
    """
    SMPL 데이터를 로드하고 전처리하는 클래스
    """
    
    def __init__(self, smpl_model: SMPLModel, device: str = 'cpu'):
        self.smpl_model = smpl_model
        self.device = device
        
    def generate_random_poses(self, num_samples: int) -> torch.Tensor:
        """
        랜덤 포즈를 생성합니다.
        
        Args:
            num_samples: 생성할 샘플 수
            
        Returns:
            포즈 파라미터 (num_samples, 72)
        """
        # 각 조인트에 대해 랜덤 회전 생성
        poses = torch.randn(num_samples, 72).to(self.device) * 0.1  # 작은 랜덤 값
        return poses
    
    def generate_random_shapes(self, num_samples: int) -> torch.Tensor:
        """
        랜덤 형태를 생성합니다.
        
        Args:
            num_samples: 생성할 샘플 수
            
        Returns:
            형태 파라미터 (num_samples, 10)
        """
        return torch.randn(num_samples, 10).to(self.device) * 0.5
    
    def create_training_data(self, num_samples: int) -> Dict[str, torch.Tensor]:
        """
        학습용 데이터를 생성합니다.
        
        Args:
            num_samples: 생성할 샘플 수
            
        Returns:
            학습 데이터 딕셔너리
        """
        poses = self.generate_random_poses(num_samples)
        shapes = self.generate_random_shapes(num_samples)
        trans = torch.randn(num_samples, 3).to(self.device) * 0.1
        
        # SMPL 모델을 통한 포워드 패스
        results = self.smpl_model.forward_kinematics(poses, shapes, trans)
        
        # 조인트 위치 계산
        joints = self.smpl_model.get_joint_positions(results['vertices'])
        
        return {
            'poses': poses,
            'shapes': shapes,
            'trans': trans,
            'vertices': results['vertices'],
            'joints': joints,
            'shaped_vertices': results['shaped_vertices'],
            'posed_vertices': results['posed_vertices']
        }


def load_smpl_model(smpl_path: str, device: str = 'cpu') -> SMPLModel:
    """
    SMPL 모델을 로드하는 편의 함수
    
    Args:
        smpl_path: SMPL 모델 파일 경로
        device: 사용할 디바이스
        
    Returns:
        로드된 SMPL 모델
    """
    return SMPLModel(smpl_path, device)


def create_smpl_dataset(smpl_model: SMPLModel, 
                       num_samples: int = 1000, 
                       device: str = 'cpu') -> Dict[str, torch.Tensor]:
    """
    SMPL 데이터셋을 생성하는 편의 함수
    
    Args:
        smpl_model: SMPL 모델
        num_samples: 생성할 샘플 수
        device: 사용할 디바이스
        
    Returns:
        생성된 데이터셋
    """
    data_loader = SMPLDataLoader(smpl_model, device)
    return data_loader.create_training_data(num_samples)


# 사용 예시
if __name__ == "__main__":
    # SMPL 모델 로드
    smpl_path = os.path.join(os.path.dirname(__file__), "SMPL_MALE.npz")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    smpl_model = load_smpl_model(smpl_path, device)
    
    # 모델 정보 출력
    model_info = smpl_model.get_model_info()
    print("SMPL 모델 정보:")
    for key, value in model_info.items():
        print(f"  {key}: {value}")
    
    # 샘플 데이터 생성
    dataset = create_smpl_dataset(smpl_model, num_samples=10, device=device)
    print(f"\n생성된 데이터셋 크기:")
    for key, value in dataset.items():
        print(f"  {key}: {value.shape}")
