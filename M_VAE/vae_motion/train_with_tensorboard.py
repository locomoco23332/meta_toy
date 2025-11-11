#!/usr/bin/env python3
"""
TensorBoard 시각화와 함께 SMPL VAE를 학습하는 스크립트

사용법:
    python train_with_tensorboard.py
    
TensorBoard 실행:
    tensorboard --logdir vae_motion/runs
"""

import os
import sys
import subprocess
import time
import threading
from datetime import datetime

# 프로젝트 루트를 경로에 추가
current_dir = os.path.dirname(os.path.realpath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

def start_tensorboard(log_dir: str, port: int = 6006):
    """
    TensorBoard 서버를 백그라운드에서 시작합니다.
    
    Args:
        log_dir: 로그 디렉토리
        port: TensorBoard 포트
    """
    try:
        print(f"TensorBoard 서버 시작 중... (포트: {port})")
        print(f"로그 디렉토리: {log_dir}")
        
        # TensorBoard 명령 실행
        cmd = [
            "tensorboard", 
            "--logdir", log_dir,
            "--port", str(port),
            "--host", "0.0.0.0"
        ]
        
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        # 잠시 대기하여 서버가 시작되었는지 확인
        time.sleep(3)
        
        if process.poll() is None:  # 프로세스가 여전히 실행 중
            print(f"✅ TensorBoard 서버가 시작되었습니다!")
            print(f"🌐 브라우저에서 http://localhost:{port} 를 열어보세요.")
            return process
        else:
            stdout, stderr = process.communicate()
            print(f"❌ TensorBoard 시작 실패:")
            print(f"stdout: {stdout}")
            print(f"stderr: {stderr}")
            return None
            
    except FileNotFoundError:
        print("❌ TensorBoard를 찾을 수 없습니다. 다음 명령으로 설치하세요:")
        print("pip install tensorboard")
        return None
    except Exception as e:
        print(f"❌ TensorBoard 시작 중 오류: {e}")
        return None

def main():
    """메인 함수"""
    print("🚀 TensorBoard와 함께 SMPL VAE 학습을 시작합니다!")
    print("=" * 60)
    
    # 로그 디렉토리 설정
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.join(current_dir, "runs")
    
    # TensorBoard 서버 시작
    tensorboard_process = start_tensorboard(log_dir)
    
    if tensorboard_process:
        print("\n📊 TensorBoard가 백그라운드에서 실행 중입니다.")
        print("학습이 시작되면 실시간으로 그래프를 확인할 수 있습니다.")
    
    try:
        # SMPL VAE 학습 시작
        print("\n🎯 SMPL VAE 학습을 시작합니다...")
        print("-" * 60)
        
        from train_smpl_vae import main as train_main
        
        # 명령행 인수 시뮬레이션
        import sys
        original_argv = sys.argv.copy()
        
        # 기본 학습 설정
        sys.argv = [
            "train_smpl_vae.py",
            "--num_epochs", "20",
            "--batch_size", "16",
            "--train_samples", "2000",
            "--val_samples", "500",
            "--latent_size", "32",
            "--learning_rate", "1e-4",
            "--beta", "1.0",
            "--save_interval", "5"
        ]
        
        # 사용자 정의 설정이 있다면 추가
        if len(original_argv) > 1:
            sys.argv.extend(original_argv[1:])
        
        # 학습 실행
        train_main()
        
        # 원래 argv 복원
        sys.argv = original_argv
        
        print("\n🎉 학습이 완료되었습니다!")
        
    except KeyboardInterrupt:
        print("\n⚠️ 사용자에 의해 학습이 중단되었습니다.")
    except Exception as e:
        print(f"\n❌ 학습 중 오류 발생: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # TensorBoard 프로세스 정리
        if tensorboard_process and tensorboard_process.poll() is None:
            print("\n🔄 TensorBoard 서버를 종료하는 중...")
            tensorboard_process.terminate()
            try:
                tensorboard_process.wait(timeout=5)
                print("✅ TensorBoard 서버가 정상적으로 종료되었습니다.")
            except subprocess.TimeoutExpired:
                print("⚠️ TensorBoard 서버 강제 종료...")
                tensorboard_process.kill()
        
        print("\n📈 TensorBoard 결과 확인:")
        print(f"tensorboard --logdir {log_dir}")
        print("\n감사합니다! 🙂")

if __name__ == "__main__":
    main()
