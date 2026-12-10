# PNAS PGR–GPR 박리력 예측

FE 접촉 과정을 GNN rollout(PGR)으로 재현하고, 그 settle 최종 형상에서 접촉 특징을 뽑아 FE로 학습한 GPR로 4개 팁의 합산 박리력을 예측한다.

```
Abaqus ODB → [데이터] graphs_coarse.pt, raw_surface.npz, GPR 힘 라벨
           → [PGR] Base → PRG → push-forward → R15+K1(리파이너) → L
           → [접촉 특징] Si 평면 gap ≤ 영역별 임계값 → 면적, 노드 비율, 눌림
           → [GPR v4.1] Tip/Collapse SwitchGP × 인출 속도 → 박리력 (µN)
```

- **PGR**은 preload → hold → settle을 한 스텝씩 자기 예측을 다시 넣어 진행하는 GNN이다.
- **K1 리파이너**는 매 스텝 Base GNN이 낸 좌표를 한 번 더 다듬는다. Base와 함께 학습한다.
- **L**은 R15+K1을 같은 손실로 100 epoch 더 학습한 최종 PGR이다.
- `.gitattributes`는 학습 기록이 해시로 확인하는 소스 파일의 줄바꿈 변환을 막는다.

## 실행

[환경](environment/README.md). 검증한 환경은 PyTorch 2.1.0, CUDA 12.1, PyG 2.2.0이다. 저장소 루트에서 실행한다.

### 1. 데이터 준비

Abaqus Python으로 ODB에서 parent별 표면 데이터를 뽑는다(`scripts/data/abaqus/`). 그다음 그래프를 만들고 데이터셋을 검증한다.

```powershell
python -B scripts/data/prepare_pnas_graphs.py --dataset data_files/PNAS_GPR_aligned_h9_aug_v1 --parents H10p6_P0p6_s10
python -B scripts/data/finalize_pnas_dataset.py --dataset data_files/PNAS_GPR_aligned_h9_aug_v1
```

박리력 라벨은 `GPR_v4.1_final/fixed_silicon_rf3_unified_v1/pnas_gpr_data.csv`에 속도별 행으로 넣는다. 정의는 인출 중 고정 Si 바닥 반력(RF3)의 최대 인장값을 4개 팁에 대해 합한 것이다.

### 2. PGR 학습

fold(A/B/C)마다 순서대로 학습한다. 각 명령의 입력은 `--help`로 확인한다.

```powershell
python -B scripts/pgr.py base --help     # Base
python -B scripts/pgr.py prg --help      # PRG
python -B scripts/pgr.py train --help    # push-forward
python -B scripts/evaluation/compare_pnas_r15_contact.py --output experiments/R15_K1 --folds A --gpu 0
python -B scripts/evaluation/compare_pnas_r15_contact_loss.py --condition L --output experiments/L --folds A --gpu 0
```

- R15+K1은 fold별 PRG·push-forward 체크포인트(`experiments/PNAS_PGR_regional_RF3_20261129_v1`)에서 시작한다.
- L은 R15+K1 체크포인트에서 이어서 학습한다.
- A/B/C는 같은 출력 폴더에 fold별 worker로 병렬 학습할 수 있다. `--smoke`는 연결 확인용이다.

### 3. GPR 학습

```powershell
python GPR_v4.1_final/gpr_v4.py train --data GPR_v4.1_final/fixed_silicon_rf3_unified_v1/pnas_gpr_data.csv --lopo-output gpr_lopo.csv
```

### 4. 박리력 예측

```powershell
python -B scripts/pgr.py predict-force --graph <graphs_coarse.pt> --speed 200 500 750
```

## 저장소에 없는 파일

데이터, 체크포인트, GPR 상태는 별도로 배치한다.

| 용도 | 위치 |
| --- | --- |
| FE 데이터 | `data_files/PNAS_GPR_aligned_h9_aug_v1/` (`dataset_manifest.json`, `dataset_status.json`, `cases/<parent>/`) |
| PGR 시작점 | `experiments/PNAS_PGR_regional_RF3_20261129_v1/` (fold별 `split.json`, `prg/`, `pushforward/`) |
| R15+K1, L 체크포인트 | `experiments/PNAS_R15_K1_RF3_contact_20261129_v1/`, `experiments/PNAS_R15_K1_RF3_contactloss_L_v1/` |
| 동결 GPR | `GPR_v4.1_final/fixed_silicon_rf3_unified_v1/` (`gpr_parameters.json`, `gpr_numerical_state.npz`, `pnas_gpr_data.csv`), `experiments/PNAS_GPR_randomPF_H9aug_seed11_20261128_v1/fixed_test_h8_h11_rf3_v1/report.json` |
| 예측 경로 | `experiments/PNAS_R15_K1_RF3_collapse_gate_06_20261129_v1/report.json` |
