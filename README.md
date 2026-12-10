# PNAS PGR–GPR 박리력 예측

FE 접촉 과정을 GNN rollout(PGR)으로 재현하고, settle 최종 형상에서 접촉 특징을 뽑아 FE로 학습한 GPR로 4개 팁의 합산 박리력을 예측한다. 데이터만 있으면 이 저장소만으로 데이터 준비부터 학습, 예측까지 실행할 수 있다.

```
Abaqus ODB ─ 데이터 준비 ─→ cases/<parent>/{raw_surface.npz, graphs_coarse.pt}
           ─ PGR 학습 ───→ fold별 Base → PRG → L (GNN + K1 리파이너)
           ─ 임계값 ─────→ OOF rollout으로 영역별 gap 임계값 적합
           ─ 예측 ───────→ rollout → 접촉 특징 → GPR v4.1 → 박리력 (µN)
```

- **PGR**은 preload → hold → settle을 한 스텝씩 자기 예측을 다시 넣어 진행하는 GNN이다.
- **K1 리파이너**는 매 스텝 GNN이 낸 좌표를 한 번 더 다듬는다.
- **L**은 PRG에서 시작해 GNN과 리파이너를 함께 학습한다. 최대 15스텝 rollout prefix를 쓰고, 100 epoch, Adam lr 1e-5에서 1e-6으로 cosine 감소하며, 마지막 epoch을 쓴다.
- **GPR v4.1**은 접촉 면적 5%를 기준으로 Tip GP와 Collapse GP 중 하나를 쓴다. 입력은 접촉 면적, Tip·middle 접촉 노드 비율, middle 평균 눌림, 높이, 인출 속도다.

## 환경

[environment/README.md](environment/README.md). 검증한 환경은 Python 3.10, PyTorch 2.1.0 (CUDA 12.1), PyG 2.2.0이다. 모든 명령은 저장소 루트에서 실행한다.

## 필요한 데이터

| 파일 | 내용 |
| --- | --- |
| `<dataset>/cases/<parent>/raw_manifest.json`, `raw_surface.npz` | Abaqus에서 뽑은 표면 노드 좌표, 접촉 상태, 메시 |
| `<dataset>/cases/<parent>/graphs_coarse.pt` | 1단계에서 만든다 |
| `<dataset>/dataset_manifest.json` | 1단계에서 만든다 |
| 박리력 표 (`pnas_gpr_data.csv`) | parent·속도별 FE 접촉 특징과 4-tip 박리력. 박리력은 인출 중 고정 Si 바닥 반력(RF3)의 최대 인장값이다 |

parent 이름은 `H<높이>_P<preload>_s10` 형식이다(예: `H10p6_P0p5_s10`). fold 구성은 [configs/folds_rf3.json](configs/folds_rf3.json)에 있다. 새 parent를 학습에 넣으려면 이 파일의 fold에 추가한다.

## 1. 데이터 준비

Abaqus Python으로 ODB에서 parent별 표면 데이터를 뽑는다(`scripts/data/abaqus/`). 그다음 그래프를 만들고 데이터셋을 검사한다.

```powershell
python -B scripts/data/prepare_pnas_graphs.py --dataset <dataset> --parents H10p6_P0p6_s10 H12p7_P0p5_s10
python -B scripts/data/write_dataset_manifest.py --dataset <dataset>
```

## 2. PGR 학습

```powershell
python -B scripts/train_pgr.py --data <dataset> --output runs/pgr --folds A --device cuda:0
python -B scripts/train_pgr.py --data <dataset> --output runs/pgr --folds B --device cuda:1
python -B scripts/train_pgr.py --data <dataset> --output runs/pgr --folds C --device cuda:0
```

- 각 fold는 `runs/pgr/<fold>/` 아래에 `base/`, `prg/`, 최종 `best.pt`를 만든다.
- 같은 명령을 다시 실행하면 끝난 단계는 건너뛰고, L은 마지막 epoch부터 이어서 학습한다.
- `--smoke`는 연결 확인용 최소 실행이다.

## 3. 접촉 임계값 적합

각 parent를 그 parent를 학습하지 않은 fold로 rollout하고, 이 OOF 예측으로 Tip·middle gap 임계값을 맞춘다.

```powershell
python -B scripts/fit_contact_thresholds.py --data <dataset> --run runs/pgr --output runs/pgr/thresholds.json
```

## 4. 박리력 예측

```powershell
python -B scripts/predict_force.py --graph <dataset>/cases/<parent>/graphs_coarse.pt --run runs/pgr --thresholds runs/pgr/thresholds.json --gpr-table <pnas_gpr_data.csv> --speed 200 500 750
```

- 새 조건은 세 fold의 중앙값을 쓴다. 학습 parent는 그것을 제외한 fold만 쓴다.
- GPR은 박리력 표로 매번 다시 적합한다. 예측하는 parent의 행은 적합에서 뺀다.
- GPR LOPO 검증만 할 때는 다음 명령을 쓴다.

```powershell
python GPR_v4.1_final/gpr_v4.py train --data <pnas_gpr_data.csv> --lopo-output gpr_lopo.csv
```
