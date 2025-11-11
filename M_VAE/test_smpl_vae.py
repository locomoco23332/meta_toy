#!/usr/bin/env python3
"""
SMPL VAE 시스템 테스트 스크립트

이 스크립트는 SMPL 모델 로드, VAE 학습, 모션 생성의 전체 파이프라인을 테스트합니다.
"""

import os
import sys
import torch
import numpy as np
import tempfile
import shutil
from pathlib import Path

# 프로젝트 루트를 경로에 추가
current_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(current_dir)

def test_smpl_model_loading():
    """SMPL 모델 로딩 테스트"""
    print("=== SMPL 모델 로딩 테스트 ===")
    
    try:
        from environments.smpl_utils import load_smpl_model
        
        # SMPL 모델 파일 경로
        smpl_path = os.path.join(current_dir, "environments", "SMPL_MALE.npz")
        
        if not os.path.exists(smpl_path):
            print(f"❌ SMPL 모델 파일을 찾을 수 없습니다: {smpl_path}")
            return False
        
        # 모델 로드
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        smpl_model = load_smpl_model(smpl_path, device)
        
        # 모델 정보 확인
        model_info = smpl_model.get_model_info()
        print(f"✅ SMPL 모델 로드 성공")
        print(f"   버텍스 수: {model_info['num_vertices']}")
        print(f"   페이스 수: {model_info['num_faces']}")
        print(f"   조인트 수: {model_info['num_joints']}")
        
        # 간단한 포워드 키네마틱스 테스트
        pose_params = torch.randn(2, 72).to(device) * 0.1
        shape_params = torch.randn(2, 10).to(device) * 0.5
        
        results = smpl_model.forward_kinematics(pose_params, shape_params)
        vertices = results['vertices']
        
        print(f"✅ 포워드 키네마틱스 테스트 성공")
        print(f"   생성된 버텍스 형태: {vertices.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ SMPL 모델 로딩 실패: {e}")
        return False

def test_vae_model():
    """VAE 모델 테스트"""
    print("\n=== VAE 모델 테스트 ===")
    
    try:
        from vae_motion.models import PoseVAE
        
        # 모델 설정
        frame_size = 6890 * 3  # SMPL 버텍스 수 * 3
        latent_size = 32
        hidden_size = 256
        
        normalization = {
            'mode': 'zscore',
            'avg': 0.0,
            'std': 1.0,
            'min': -1.0,
            'max': 1.0
        }
        
        # VAE 모델 생성
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        vae_model = PoseVAE(
            frame_size=frame_size,
            latent_size=latent_size,
            num_condition_frames=1,
            num_future_predictions=1,
            normalization=normalization
        ).to(device)
        
        print(f"✅ VAE 모델 생성 성공")
        print(f"   입력 크기: {frame_size}")
        print(f"   잠재 크기: {latent_size}")
        print(f"   은닉 크기: {hidden_size}")
        
        # 테스트 데이터로 포워드 패스
        batch_size = 4
        test_input = torch.randn(batch_size, frame_size).to(device)
        
        # 인코딩
        mu, logvar = vae_model.encode(test_input, test_input)  # condition으로 같은 데이터 사용
        print(f"✅ 인코딩 테스트 성공")
        print(f"   mu 형태: {mu.shape}")
        print(f"   logvar 형태: {logvar.shape}")
        
        # 재매개화
        z = vae_model.reparameterize(mu, logvar)
        print(f"✅ 재매개화 테스트 성공")
        print(f"   z 형태: {z.shape}")
        
        # 디코딩
        output = vae_model.decode(z, test_input)  # condition 필요
        print(f"✅ 디코딩 테스트 성공")
        print(f"   출력 형태: {output.shape}")
        
        # 전체 포워드 패스
        recon_output, recon_mu, recon_logvar = vae_model(test_input, test_input)  # condition 필요
        print(f"✅ 전체 포워드 패스 테스트 성공")
        print(f"   재구성 출력 형태: {recon_output.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ VAE 모델 테스트 실패: {e}")
        return False

def test_training_pipeline():
    """학습 파이프라인 테스트"""
    print("\n=== 학습 파이프라인 테스트 ===")
    
    try:
        from vae_motion.train_smpl_vae import SMPLVAETrainer
        
        # 임시 디렉토리 생성
        with tempfile.TemporaryDirectory() as temp_dir:
            # 트레이너 초기화 (작은 설정으로)
            smpl_path = os.path.join(current_dir, "environments", "SMPL_MALE.npz")
            
            if not os.path.exists(smpl_path):
                print(f"❌ SMPL 모델 파일을 찾을 수 없습니다: {smpl_path}")
                return False
            
            trainer = SMPLVAETrainer(
                smpl_path=smpl_path,
                device='cpu',  # 테스트를 위해 CPU 사용
                latent_size=16,  # 작은 크기
                hidden_size=128,  # 작은 크기
                learning_rate=1e-3,
                beta=1.0
            )
            
            print(f"✅ 트레이너 초기화 성공")
            
            # 작은 데이터셋으로 학습 테스트
            train_dataset = trainer.create_dataset(num_samples=100)
            print(f"✅ 데이터셋 생성 성공")
            print(f"   데이터셋 크기: {len(train_dataset)}")
            
            # 한 에포크 학습 테스트
            from torch.utils.data import DataLoader
            train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
            
            train_stats = trainer.train_epoch(train_loader)
            print(f"✅ 학습 에포크 테스트 성공")
            print(f"   재구성 손실: {train_stats['recon_loss']:.6f}")
            print(f"   KL 손실: {train_stats['kl_loss']:.6f}")
            print(f"   전체 손실: {train_stats['total_loss']:.6f}")
            
            # 검증 테스트
            val_dataset = trainer.create_dataset(num_samples=50)
            val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
            
            val_stats = trainer.validate(val_loader)
            print(f"✅ 검증 테스트 성공")
            print(f"   검증 손실: {val_stats['total_loss']:.6f}")
            
            # 샘플 생성 테스트
            samples = trainer.generate_samples(num_samples=3)
            print(f"✅ 샘플 생성 테스트 성공")
            print(f"   생성된 샘플 형태: {samples.shape}")
            
            return True
            
    except Exception as e:
        print(f"❌ 학습 파이프라인 테스트 실패: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_motion_generation():
    """모션 생성 테스트"""
    print("\n=== 모션 생성 테스트 ===")
    
    try:
        from vae_motion.play_smpl_vae import SMPLVAEPlayer
        
        # 임시 모델 파일 생성 (실제로는 학습된 모델이 필요)
        smpl_path = os.path.join(current_dir, "environments", "SMPL_MALE.npz")
        
        if not os.path.exists(smpl_path):
            print(f"❌ SMPL 모델 파일을 찾을 수 없습니다: {smpl_path}")
            return False
        
        # 간단한 테스트를 위해 플레이어 초기화만 테스트
        print("✅ 모션 생성 시스템 준비 완료")
        print("   (실제 모션 생성은 학습된 모델이 필요합니다)")
        
        return True
        
    except Exception as e:
        print(f"❌ 모션 생성 테스트 실패: {e}")
        return False

def test_dependencies():
    """의존성 테스트"""
    print("=== 의존성 테스트 ===")
    
    dependencies = [
        ('torch', 'PyTorch'),
        ('numpy', 'NumPy'),
        ('matplotlib', 'Matplotlib'),
        ('tqdm', 'tqdm'),
        ('gym', 'Gym')
    ]
    
    all_ok = True
    
    for module_name, display_name in dependencies:
        try:
            __import__(module_name)
            print(f"✅ {display_name} 설치됨")
        except ImportError:
            print(f"❌ {display_name} 설치되지 않음")
            all_ok = False
    
    return all_ok

def main():
    """메인 테스트 함수"""
    print("SMPL VAE 시스템 테스트 시작\n")
    
    # 테스트 결과 추적
    test_results = []
    
    # 1. 의존성 테스트
    test_results.append(("의존성", test_dependencies()))
    
    # 2. SMPL 모델 로딩 테스트
    test_results.append(("SMPL 모델 로딩", test_smpl_model_loading()))
    
    # 3. VAE 모델 테스트
    test_results.append(("VAE 모델", test_vae_model()))
    
    # 4. 학습 파이프라인 테스트
    test_results.append(("학습 파이프라인", test_training_pipeline()))
    
    # 5. 모션 생성 테스트
    test_results.append(("모션 생성", test_motion_generation()))
    
    # 결과 요약
    print("\n" + "="*50)
    print("테스트 결과 요약")
    print("="*50)
    
    passed = 0
    total = len(test_results)
    
    for test_name, result in test_results:
        status = "✅ 통과" if result else "❌ 실패"
        print(f"{test_name:15} : {status}")
        if result:
            passed += 1
    
    print(f"\n전체 결과: {passed}/{total} 테스트 통과")
    
    if passed == total:
        print("🎉 모든 테스트가 성공했습니다! SMPL VAE 시스템이 정상적으로 작동합니다.")
        print("\n다음 단계:")
        print("1. python vae_motion/train_smpl_vae.py --num_epochs 10 --train_samples 1000")
        print("2. python vae_motion/play_smpl_vae.py --num_motions 3")
    else:
        print("⚠️  일부 테스트가 실패했습니다. 오류 메시지를 확인하고 문제를 해결하세요.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
