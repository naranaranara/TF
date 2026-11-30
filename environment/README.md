# 실행 환경

`requirements.txt`는 Python 의존성 목록이다. Windows CPU 실행에 사용한 버전은 `requirements-windows-cpu.lock.txt`에 있다. PyTorch 및 PyG 확장 패키지를 설치할 때는 Python과 장치에 맞는 휠을 사용한다.

학습은 CUDA를 사용한다. 검증한 GPU 환경은 PyTorch 2.1.0 (CUDA 12.1)과 PyG 2.2.0이다. 당시 설치 버전은 `original_environment_versions.json`에 있다.
