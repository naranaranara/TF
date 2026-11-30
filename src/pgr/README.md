# src/pgr

PNAS 그래프 신경망(PGR)과 보존된 PDE refiner의 정식 구현이다.

| 위치 | 내용 |
| --- | --- |
| data | PNAS payload, 분할, 정규화, 궤적 로딩, Abaqus 접촉 상태, 누수 검사 |
| models | GNN, PDE refiner, model factory |
| geometry | pair cache, 현재 위치 기반 cross-body 이웃, refiner용 미분 가능 기하 |
| losses | 좌표, pair-gap, excess-closing 손실 |
| training | staged PF, terminal-gradient PF, R15+K1 joint, refiner 학습, runtime, checkpoint |
| evaluation | rollout, 접촉 통계·보정, refiner 비교, export/CLI |
| force.py | 검증된 R15+K1 settle 접촉 → 동결 FE GPR 박리력 경로 (`predict-force`가 사용) |
| inference.py | 한 물리 스텝 예측과 dt 기반 상태 갱신 |
| cli.py | `scripts/pgr.py` 명령 분배 |
| source_contract.py | 학습 실행 시 source snapshot 해시 기록 |
| path_compat.py | 옛 체크포인트 경로 해석 |

staged 학습과 refiner 학습은 checkpoint schema가 다르다. 그래서 각각 `trainer.py`/`checkpoint.py`와 `refiner_trainer.py`/`refiner_checkpoint.py`로 나뉘어 있다.
