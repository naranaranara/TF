# PNAS PGR–GPR 박리력 예측

R15+K1 PGR의 settle 형상에서 접촉 특징을 계산하고, FE로 학습한 동결 GPR로 4개 팁의 합산 박리력을 예측한다. L은 기존 손실로 재학습하고, P는 Si 바닥면 근처의 수직 gap 손실을 추가한다.

## 실행

[환경 설정](environment/README.md)을 참고한다. 각 명령은 저장소 루트에서 실행한다.

```powershell
python -B scripts/pgr.py predict-force --graph ./graphs_coarse.pt --speed 200 --device cpu
python -B scripts/evaluation/compare_pnas_r15_contact_loss.py --condition P --folds A --gpu 0 --output experiments/contactloss_p
python -B scripts/evaluation/evaluate_pnas_r15_oof_thresholds.py --run experiments/contactloss_p --output experiments/contactloss_p_oof
```

L 실험은 별도 출력 폴더에서 `--condition L`로 실행한다. 전체 OOF 평가를 위해 A/B/C를 각각 같은 조건의 출력 폴더에 학습한다. GPU에서 16스텝 점검만 하려면 학습 명령에 `--smoke`를 추가하고 별도 출력 폴더를 사용한다.

## 실행에 필요한 별도 파일

가공 FE 데이터와 동결 모델은 별도로 배치한다. 현재 실행기는 아래 상대 경로와 일부 파일의 해시를 사용한다.

| 작업 | 파일 |
| --- | --- |
| L/P 학습 | `data_files/PNAS_GPR_aligned_h9_aug_v1/`의 `dataset_manifest.json`, `dataset_status.json`, 케이스별 `graphs_coarse.pt`, `raw_surface.npz`. `experiments/PNAS_PGR_regional_RF3_20261129_v1/`의 `plan.json`, `status.json`, 각 fold의 `split.json`, `features.json`, `prg/best.pt`, `pushforward/best.pt` |
| 박리력 예측 | 입력 그래프, `experiments/PNAS_R15_K1_RF3_contact_20261129_v1/`의 `plan.json`과 A/B/C의 `best.pt`, Random PF 실행의 `plan.json`, `experiments/PNAS_R15_K1_RF3_collapse_gate_06_20261129_v1/report.json`, 아래 동결 GPR 공통 파일 |
| OOF 평가 | 평가할 실행의 `plan.json`과 A/B/C 체크포인트, 개발 케이스 그래프와 `raw_surface.npz`, 동결 GPR 공통 파일, `experiments/PNAS_R15_K1_RF3_force_pipeline_validation_20261130_v1/report.json`, `GPR_v4.1_final/fixed_silicon_rf3_unified_v1/pnas_gpr_data.csv`. 기존 R15+K1 기본 실행을 평가할 때는 Collapse gate 보고서도 필요하다. |

동결 GPR 공통 파일은 `GPR_v4.1_final/fixed_silicon_rf3_unified_v1/`의 `gpr_parameters.json`과 `gpr_numerical_state.npz`, 그리고 `experiments/PNAS_GPR_randomPF_H9aug_seed11_20261128_v1/fixed_test_h8_h11_rf3_v1/report.json`이다.
