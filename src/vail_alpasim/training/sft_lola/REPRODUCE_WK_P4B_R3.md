# WK · P4b · R3 재현 문서

> 팀 공유용 · 작성 10-19 03:10 (레시피 설명 세션)
> 세 모델을 다시 만들기 위한 정보만 적었다: 데이터, 캡처 지점, 데이터를 만든 모델, 시작 모델, 손실, 장면과 길이, 설정, 명령, 파일. 설계 이유와 실험 경위는 별도 문서(`TEAM_WK_SFT_RECIPE.md`, `TEAM_P4B_DAGGER_RECIPE.md`, 학습 서버의 `<HOME>/jm/SFT/`)에 있고, 이 묶음에는 넣지 않았다.
> 값은 각 학습의 `args.json`, 실행 스크립트, 데이터 요약 파일에서 읽었다.
> 묶음 폴더: `reproduce_wk_p4b_r3/` = 이 문서 + 장면별 데이터 경로 파일 `scenes/*.csv` + 장면 목록 `scenes/lists/`(5장) + 코드 사본 `code/`(6장). 학습 서버에서는 `<HOME>/reproduce_wk_p4b_r3/`에 있고, 문서 원본은 `<HOME>/jm/SFT/REPRODUCE_WK_P4B_R3.md`다.

## 경로 읽는 법 (다른 서버에서 볼 때)

문서와 CSV의 경로는 모두 **학습 서버의 절대 경로**다. 데이터를 다른 위치에 받았다면 아래 앞부분만 바꿔 읽으면 된다.

| 앞부분 | 들어 있는 것 | 이 묶음에 |
|---|---|---|
| `<SFT_ROOT>/` | 데이터 전부: GT 추종·closed-loop·P4b 수집 주행 기록(`gtfollow_off*`, `closedloop_off*`, `lond_p4b`), 장면 묶음(`packs/off`, `dagger/packs/*`), CoC(`coc`, `dagger/coc/*`), manifest·정답(`manifest.parquet`, `dagger/manifest/*`), 학습 결과 LoRA(`runs`, `dagger/runs`), 실행기(`dagger/run_*.sh`) | 없음 (공유된 데이터) |
| `<NUREC_ROOT>/`, `<NUREC_ROOT>/` | NuRec 장면 원본 `.usdz` (26.04, 26.01) | 없음 (CSV의 `usdz_nurec_source` 칸에 장면별 경로) |
| `<HOME>/jm/SFT/scenes/` | 장면 목록 (`scenes.csv`, `route_sanity_reject.txt`, `eval441.txt`, `val182.txt`, `lond_902.txt`, `sft/dagger/train1628.txt`) | **있음** `scenes/lists/` |
| `<HOME>/jm/SFT/sft/`, `collect/`, `deploy/` | 학습·데이터 생성·배포 코드 (명령의 `-v <HOME>/jm/SFT/sft:/work/sft`) | **있음** `code/` (원리 확인용 사본, 6장) |
| `<ALPASIM_ROOT>/` | AlpaSim 작업 공간(시뮬레이터, 파이썬 환경, `.usdz` 심볼릭 링크) | 없음 |
| `/work/sft` | Docker 안에서 코드가 붙는 자리 (위 `sft/`를 붙임) | — |

- Docker 이미지 `jm-a15-b858q3-route:20260923-v1`(학습·데이터 생성)과 `jm-a15-b858q3-sft:dagger_p4b`(P4b 수집 주행)는 학습 서버의 로컬 이미지다. `jm-a15-b858q3-sft:*`는 `deploy/build.sh`로 LoRA를 얹어 만든다.

## 0. 한눈에

| | WK (SFT) | P4b (DAgger 횡 1) | R3 (DAgger 종 1, lonr3) |
|---|---|---|---|
| 시작 모델 | 제출 모델 (LoRA 0) | WK | P4b |
| 붙잡기 기준 (얼린 모델) | 없음 | WK | P4b |
| 데이터 | SFT 행 | SFT 행 + DAgger 행(조향 복귀) | SFT 행 + DAgger 행(앞뒤 복귀 + 사람 자리) |
| DAgger 상태를 만든 주행 | — | 제출 모델(학습 전)이 학습 장면을 달린 기록 | P4b가 학습 장면 902개를 달린 기록 |
| 정답 | 사람 궤적 | SFT: 사람 / DAgger: 복귀 플래너 v3p | SFT: 사람 / 복귀: 플래너 v3p / 사람 자리: 사람 궤적 |
| 배우는 채널 | 가속도 + 곡률 | SFT: 둘 다 / DAgger: 곡률만 | 가속도만 (곡률은 P4b에 붙잡음) |
| 뽑기 수 (업데이트) | 8,000 (500) | 6,000 (375) | 12,000 (750) |
| GPU · 시간 | RTX 5090 1장 · 4.7시간 | 2장 · 1.8시간 | 2장 · 약 3.9시간 |
| 결과 LoRA | `<SFT_ROOT>/runs/v2_WK/lora_final.pt` | `<SFT_ROOT>/dagger/runs/p4b/lora_final.pt` | `<SFT_ROOT>/dagger/runs/lonr3/lora_final.pt` |
| sha256 앞 16자 | `b60710756e06dca1` | `9b0d843be10a83b3` | `b45a0896800f8b07` |

---

## 1. 세 모델 공통

### 1.1 환경

| 항목 | 값 |
|---|---|
| 학습·추론 이미지 | `jm-a15-b858q3-route:20260923-v1` (제출 모델 = Alpamayo 1.5 W8 + CoC-CFG, Q3 B858) |
| 학습 코드 | `<HOME>/jm/SFT/sft/train.py` (WK), `<HOME>/jm/SFT/sft/dagger/train_dagger.py` (P4b, R3). 이미지 안에서 런타임 코드를 그대로 쓴다 |
| 시뮬레이터 | AlpaSim, 평가와 같은 ec2 설정. 장면당 20초(0.1초 × 200 tick), harmonizer 끔, 결정론적 |
| closed-loop 주행 | 처음 1.7초는 사람 궤적으로 출발하고, 그 뒤부터 모델이 운전한다. 계획은 1.6초마다 새로 세운다(N = 16) |
| 수집기 | `<HOME>/jm/SFT/collect/orchestrate.py --mode gtfollow\|closedloop --harmonizer off` (`run_chunk.py`, 기본 `--cache-ticks 16`) |
| 장면 표 | `<HOME>/jm/SFT/scenes/scenes.csv` (1,923개: 학습 1,723 / 검증 200). `route_sanity_reject.txt` 56개는 전부 제외. 평가 장면 `eval441.txt`는 학습 풀에 없다 |

### 1.2 학습하는 부분

- action expert에 붙인 LoRA만 학습한다. VLM과 Q3는 고정한다.
- LoRA: rank 16, alpha 32, expert의 Linear 252개(2,606만 파라미터). LoRA 가중치는 fp32, 계산은 bf16이다.

### 1.3 입력과 정답 형식

| | 내용 |
|---|---|
| 입력 | 카메라 4대(좌 120°, 전방 광각 120°, 우 120°, 전방 망원 30°) × 최근 4프레임, 지난 1.6초 자차 이력, 경로 안내 문장(nav), CoC 문장 |
| 정답 | 그 순간부터 6.4초 동안의 궤적 64점(0.1초 간격, t0 차체 좌표) → 이미지의 `traj_to_action`으로 가속도·곡률 64칸 |
| 정규화 | 가속도 ÷ 0.68 m/s², 곡률 ÷ 0.026 1/m |

### 1.4 손실 `q3_fm` (세 모델 모두)

상태 하나마다 아래를 한다.
1. 배포와 똑같이 Q3를 켠 채 flow matching 10걸음을 기울기 없이 걸어, 걸음마다 Q3가 고른 w를 얻는다. 출발 잡음은 절반은 seed 42, 절반은 무작위다(`seed42_frac 0.5`).
2. 10걸음 중 2걸음을 무작위로 고른다(`chain_draws 2`).
3. 고른 걸음의 t에서 x_t = t × 정답 + (1 − t) × 잡음, 목표 = 정답 − 잡음으로 둔다.
4. 두 갈래(CoC 있음 / 없음)의 방향을 그 걸음의 w로 섞는다.
5. 손실 = |섞은 방향 − 목표|² + 0.25 × ½ × (|갈래 CoC − 목표|² + |갈래 prompt − 목표|²) (`anchor 0.25`, 두 갈래 평균의 0.25배).

- 곡률 채널 손실에는 clamp((v ÷ 5 m/s)², 1, 25)를 곱한다(`curv_speed_ref 5`, `curv_speed_max 25`). v는 정답 궤적의 첫 1.6초 평균 속도다(1.6초 지점까지 직선거리 ÷ 1.6; SFT 행은 사람, DAgger 행은 플래너 정답).
- 붙잡기(P4b, R3): 같은 입력·같은 x_t에서 얼린 기준 LoRA의 섞은 방향을 계산하고, 학습 중 모델과의 제곱 차를 더한다. 채널 가중은 본 손실과 같다.
- 5배 붙잡기 대상(P4b, R3): 사람의 5초 방향 변화 > 15°, 또는 태그 `turn`·`gt_lane_change`, 또는 사람 속도 < 1.944 m/s.

### 1.5 최적화

AdamW (β 0.9 / 0.95, weight decay 0), 최고 학습률 2e-4, 처음 3 % 예열, 그 뒤 코사인으로 최고값의 10 %까지 낮춘다. 기울기 자르기 1.0. 업데이트당 16개(1장 × 16 또는 2장 × 8).

### 1.6 배포

- `<HOME>/jm/SFT/deploy/build.sh <lora.pt> <tag>` → `jm-a15-b858q3-sft:<tag>`. 드라이버가 불러올 때 LoRA를 expert에 합친다.
- 기본 이미지는 `JM_FIXED_CACHE_TICKS=32`다. N = 16으로 제출하려면 이미지 ENV를 16으로 넣어야 한다. 제출에는 실행 시 환경 변수가 실리지 않는다.

---

## 2. WK (SFT)

### 2.1 데이터를 만든 순서

| 단계 | 무엇 | 어떤 모델·도구 | 출력 |
|---|---|---|---|
| ① 촬영 | **GT 추종**: 차를 사람 궤적 그대로 움직이며, 0.1초마다 카메라 6대를 렌더(장면당 20초). 모델은 운전하지 않음 | `collect/orchestrate.py --mode gtfollow --harmonizer off` | `<SFT_ROOT>/gtfollow_off`(961) + `<SFT_ROOT>/gtfollow_off_part2`(962) |
| ② 장면 묶음 | 카메라 4대 JPEG, GT 궤적, 드라이버가 받은 자차 위치, nav 문구(드라이버 경로 추적기 재생), 주변 객체 | `sft/pack_scenes.py` | `<SFT_ROOT>/packs/off/<scene_id>/` (1,874개) |
| ③ 학습 순간 고르기 | 아래 2.2 | `sft/select_states.py`, `sft/map_tags.py` | `<SFT_ROOT>/states_all/states_map.parquet` |
| ④ CoC 생성 | 순간마다 **제출 모델(학습 전)**의 추론을 그대로 재현해 CoC 문장과 학습 전 계획을 저장(이미지 캐시, route 프롬프트, CoC seed 순서, Q3, 계획 변환 동일). 드라이버 기록과 6/6 비트 일치 확인 | `sft/gen_coc.py`, 이미지 `jm-a15-b858q3-route:20260923-v1` | `<SFT_ROOT>/coc/<scene_id>.npz` |
| ⑤ manifest | 순간별 가중치, 학습/검증 구분 | `sft/build_manifest.py` | `<SFT_ROOT>/manifest.parquet`, 요약 `<SFT_ROOT>/manifest.summary.json` |

### 2.2 캡처 지점 (학습 순간)

- 쓸 수 있는 순간: 카메라 4대에 최근 4프레임이 있고, 과거 1.6초와 미래 6.4초가 기록 안에 있음.
- 기본은 0.5초 간격이다.
- 0.2초 간격으로 더하는 곳이 둘 있다(정답은 둘 다 사람 궤적).
  1. 장면마다 사람의 다음 3초 속도·방향이 이웃 순간 사이에 크게 바뀌는 곳 상위 10 %.
  2. 제출 모델의 closed-loop 진단 주행(`<SFT_ROOT>/closedloop_off*`)에서 무너진 구간. 벗어나기 시작 3초 전부터 실패까지, 최대 6초다.
- 결과: 학습 55,994 순간(1,628개 장면), 검증 6,301 순간(182개 장면). 장면 단위로 나눴다.

### 2.3 뽑기 무게 (`manifest.parquet`의 weight)

- **틀림**: 학습 전 계획이 사람과 1.6초 오차 > 0.5 m, 5초 옆 > 1 m, 3초 앞뒤 > 1 m 중 하나.
- **약점 유형**: 순간마다 아래 순서로 첫 번째 하나만 붙인다.

| 유형 | 조건 |
|---|---|
| L1 | CoC가 차로 변경·비켜 가기를 말하고, 지도상 사람은 옆 차선으로 넘어가지 않음 |
| L6 | 차 중심이 도로 경계에서 1.5 m 미만 |
| L34 | 5초 방향 변화 > 10° |
| C | 앞차 접근·정지, 끼어들기 |
| L2 | 지도상 사람이 옆 차선으로 넘어감 |
| L5 | 시속 54 km 이상, 5초 방향 변화 < 10° |

- 모든 순간을 한 번씩 뽑는 기본 위에, "틀렸고 약점 유형인 순간"이 뽑기의 52 %가 되도록 더 뽑는다. 유형별 목표 몫은 학습 전 모델의 441 실패 수 비율이다.
- 정답 첫 1.6초 평균 가속도의 5구간(< −1.5, −1.5 ~ −0.5, ±0.5, 0.5 ~ 1.5, > 1.5 m/s²) 비율을 검증 순간과 같게 맞춘다. `train.py`가 학습 부분집합에서 한 번 더 맞춘다.

### 2.4 학습

| 항목 | 값 (`<SFT_ROOT>/runs/v2_WK/args.json`) |
|---|---|
| 시작 | LoRA 0 (`init_lora null`) |
| 데이터 | `manifest.parquet`, `subset train`, CoC `<SFT_ROOT>/coc` |
| 뽑기 | 8,000 = 16 × 500 업데이트, 약점 가중 + 가속 맞추기(`uniform false`) |
| 손실 | `q3_fm`, `chain_draws 2`, `anchor 0.25`, `seed42_frac 0.5`, 곡률 속도 가중 5 / 25 |
| 저장 | 50 업데이트마다. **WK = `lora_final.pt` (500)** |

```bash
docker run --rm --gpus device=0 --ipc=host \
  -v <HOME>/jm/SFT/sft:/work/sft:ro -v <SFT_ROOT>:<SFT_ROOT> -w /work/sft \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python jm-a15-b858q3-route:20260923-v1 \
  train.py --manifest <SFT_ROOT>/manifest.parquet --subset train --samples 8000 --batch 16 --lr 2e-4 \
  --rank 16 --objective q3_fm --curv-speed-ref 5 --curv-speed-max 25 --save-every 50 --log-samples \
  --out <SFT_ROOT>/runs/v2_WK
```

---

## 3. P4b (DAgger 횡 1)

### 3.1 데이터

| 행 | 출처 | 개수 | 뽑기 몫 |
|---|---|---:|---:|
| SFT 행 | WK와 같은 `manifest.parquet` (같은 무게) | 55,994 | 50 % |
| DAgger 행 | `<SFT_ROOT>/dagger/manifest/mini_r0_v4.parquet` + `.labels.npz` | 2,927 (1,240개 장면) | 50 % |

### 3.2 DAgger 행을 만든 순서

| 단계 | 무엇 | 어떤 모델·도구 | 출력 |
|---|---|---|---|
| ① 주행 | **제출 모델(학습 전)**이 학습 장면을 closed-loop로 달린 진단 기록(N = 16, harmonizer 끔, 20초, 1.7초부터 모델 운전) | 이미지 `jm-a15-b858q3-route:20260923-v1`, `collect/orchestrate.py --mode closedloop` | `<SFT_ROOT>/closedloop_off`, `_off_part2`, 각 `_rerun` |
| ② 상태 고르기 | 아래 3.3 | `sft/dagger/states.py --scenes sft/dagger/train1628.txt --round r0` | 상태 표 |
| ③ CoC | 그 tick에 **드라이버가 실제로 만든 CoC**를 기록에서 읽음 → 계획 tick(1.6초마다)만 씀 | `sft/dagger/coc_from_rollout.py` | `<SFT_ROOT>/dagger/coc/r0` |
| ④ 정답 | 복귀 플래너 **v3p** (3.4) | `sft/dagger/planner.py`, `labels.py`, 점검 `label_qa.py` | labels |
| ⑤ 사진 묶음 | 고른 순간의 프레임 | `sft/dagger/pack.py` | `<SFT_ROOT>/dagger/packs/r0_v2` |
| ⑥ 경로 안내 충돌 제외 | 사람이 nav 안내와 반대로 꺾은 회전 정답 175개, 지도 오류 장면 11개 제외 | `sft/dagger/nav_conflict.py` | — |
| ⑦ manifest | 띠 몫·무게(3.5) | `sft/dagger/build_dagger_manifest.py` (당시 판, 3.5 참고) | `mini_r0_v4.parquet`, `.labels.npz` |

- 개수 흐름: 고른 순간 3,482 → 정답 생성 3,170 → 학습 형식 왕복 점검 통과 3,113 → 제외 후 2,927.

### 3.3 캡처 지점 (DAgger 상태)

- tick마다 차의 위치를 사람 경로에 투영해 옆 거리 d, 방향 오차, 뒤처짐을 잰다.
- 후보 조건: 사람이 운전하는 출발 구간 뒤, 공식 채점이 끊기기 전, 남은 기록 경로 > 0.5 m, 남은 기록 시간 ≥ 3.5초.
- 제외: 방향 오차 > 20°, 1 m/s 미만으로 기면서 0.3 m 넘게 벗어남, 후진. 1 m 넘게 벗어나 다른 같은 방향 차로에 완전히 들어가 있고 이유가 보이지 않는 상태도 뺀다.

| 띠 | 상태 | 행 | 뽑기 몫 |
|---|---|---:|---:|
| A | \|d\| < 0.3 m, \|뒤처짐\| < 2 m | 916 | 10 % |
| B | 0.3–1.0 m, 바깥으로 ≥ 0.2 m/s 또는 방향이 바깥 | 700 | 20 % |
| C | 1.0–1.5 m | 415 | 20 % |
| D | 1.5–4.0 m | 370 | 30 % |
| E | \|d\| < 0.5 m, 5 m 넘게 뒤 + 1 m/s 넘게 느림, 또는 멈춘 기록 끝에 빨리 다가감 | 297 | 10 % |
| F | 실패 1–4초 전 (A·E·띠 없음 자리만 가져감) | 229 | 10 % |

### 3.4 정답: 복귀 플래너 v3p

- 기준선: 사람 경로(0.25 m 간격 매끄럽게). 시작 상태: 차의 실제 위치·방향·속도·가속·회전 속도(제어기 기록).
- 옆: 지금 곡률에서 시작하는 5차 다항식으로 2.5초에 사람 경로에 합류한다. 고속에서 합쳐진 가속이 max(3, 사람 값 + 0.5) m/s²를 넘으면 긴 합류를 쓴다.
- 앞뒤: 차가 있는 자리의 사람 속도(곡선 상한 √(3/|κ|), 사람 속도 아래로는 안 내림)를 따르고, 기록된 앞차와는 IDM + ACC 간격을 둔다. 사람이 아직 서 있는 정지선·STOP 표지(1초)·멈춘 기록 끝에서 선다. 시간 뒤처짐은 따라잡지 않는다.
- 후보 순서: 기본 → 합류 3.0 / 3.5 / 4.0 / 2.0초 → 1초 버틴 뒤 합류 → 속도 −1, −2 m/s → 양보(최대 감속 1.5 / 2.5 / 4) → 기다렸다 출발(2 / 3 / 4.5초) → 서기. 처음 통과한 것을 쓴다. 모두 실패하면 정답 없음.
- 점검(정답 6.4초 전체, 기록 안에서, 최소 3.5초)
  - 다른 차·보행자와 접촉 없음(여유 차 0.3 m, 보행자·자전거 0.5 m, 뒤에서 받힘 포함)
  - 공식 도로 이탈 규칙 + 경계 0.3 m 여유
  - 사람 경로에서 3.8 m 안
  - |v²κ| ≤ max(4, 사람 + 1) m/s², 가속 [min(−4, a0), max(1.5, a0)]
  - 공식 MPC로 3.5초 몰아 다시 점검
  - 근거 없는 기어가기 제외
- 형식: t0 차체 좌표의 64점 → SFT와 같은 `traj_to_action`. 학습 형식 왕복 오차는 1.6초 ≤ 0.05 m, 5초 ≤ 0.15 m다. 기록 끝 너머 칸은 손실 마스크로 뺀다.

### 3.5 DAgger 무게 (`mini_r0_v4` 당시 규칙)

- 띠 안: 실패로 끝난 이탈 × 2(단 실패까지 1초 미만이면 × 1), 바깥으로 ≥ 0.2 m/s × 1.5, 사람 ≥ 54 km/h × 1.5.
- 좌우: (띠 × 속도 구간 < 54 / 54–90 / ≥ 90 km/h)마다 좌우 무게를 같게 맞춘다(배율 0.5–2).
  - 지금 `build_dagger_manifest.py`는 이후 바뀐 규칙(D137·D139)이다. 당시 코드는 `<SFT_ROOT>/dagger/oracle/v3/build_dagger_manifest_before_lr_fix.py`, 코드 해시는 `<SFT_ROOT>/dagger/code_sha256_data_v4.txt`에 있다.
  - 그대로 재현하려면 위 manifest·labels 파일을 쓴다.
- 가속 구간 비율은 트레이너가 맞춘다(`no_dagger_accel_balance false`).

### 3.6 학습

| 항목 | 값 (`<SFT_ROOT>/dagger/runs/p4b/args.json`) |
|---|---|
| 시작 / 붙잡기 기준 | `<SFT_ROOT>/runs/v2_WK/lora_final.pt` / 같은 파일 |
| 섞기 | `dagger_frac 0.5` |
| 손실 | SFT 행: `q3_fm` 두 채널 + 붙잡기(무게 1, 두 채널, 5배 대상 ×5). DAgger 행: `q3_fm` **곡률만**(`dagger_accel_off_bands ABCDEF`), 붙잡기 없음. 곡률 속도 가중은 모든 행(`curv_on all`) |
| 뽑기 | 6,000 = 2장 × 8 × 375 업데이트. DAgger 3,000번 뽑기가 서로 다른 DAgger 행 1,875개를 봄 |
| 저장 | 75마다. **P4b = `lora_final.pt` (375)** |

```bash
docker run --rm --gpus '"device=0,1"' --ipc=host \
  -v <HOME>/jm/SFT/sft:/work/sft:ro -v <SFT_ROOT>:<SFT_ROOT> -w /work/sft \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python jm-a15-b858q3-route:20260923-v1 \
  -m torch.distributed.run --nproc_per_node 2 dagger/train_dagger.py \
  --init-lora <SFT_ROOT>/runs/v2_WK/lora_final.pt --batch 8 --objective q3_fm \
  --curv-speed-ref 5 --curv-speed-max 25 --curv-on all \
  --dagger-manifest <SFT_ROOT>/dagger/manifest/mini_r0_v4.parquet \
  --dagger-labels <SFT_ROOT>/dagger/manifest/mini_r0_v4.labels.npz --dagger-frac 0.5 --samples 6000 \
  --lr 2e-4 --save-every 75 --keep-weight 1.0 --keep-on sft --keep-ref <SFT_ROOT>/runs/v2_WK/lora_final.pt \
  --keep-channels both --keep-boost 5 --keep-boost-heading 15 --keep-boost-speed 1.944 \
  --keep-boost-tags turn,gt_lane_change --dagger-accel-off-bands ABCDEF \
  --out <SFT_ROOT>/dagger/runs/p4b
```

- 제출 이미지 `jm-a15-b858q3-sft:p4b-n16-20261013`은 이 LoRA를 합치고 N = 16을 넣은 이미지다(`jm_driver/experiments/1013_p4b_n16_submission/`).

---

## 4. R3 (DAgger 종 1, lonr3)

### 4.1 데이터

| 행 | 출처 | 개수 | 뽑기 몫 (맞춘 뒤) |
|---|---|---:|---:|
| 앞뒤 복귀 행 | P4b 수집의 "옆은 맞고 앞뒤만 벗어난" 순간 + 복귀 플래너 v3p 정답 | 2,872 (학습) + 327 (검증, 72 장면) | 27.2 % |
| 사람 자리 행 | P4b 수집의 "차가 사람 자리에 있는" 순간 + 사람 궤적 정답 (lonB 데이터) | 1,383 (645 장면) | 22.8 % |
| SFT 평범 행 | `manifest.parquet`에서 사람 상태의 "천천히" 사건 행을 0으로 하고 평범 행만 남김 | 30,570 (무게 > 0) | 50 % |

- 파일: `<SFT_ROOT>/dagger/manifest/r3_dag.parquet` + `r3_dag.labels.npz`(복귀 + 사람 자리 4,255행, 753 장면), `r3_sft.parquet`, 요약 `r3.json`, 검증 `r3_valrec.parquet`·`lonb_valdag.parquet`.

### 4.2 데이터를 만든 순서

| 단계 | 무엇 | 어떤 모델·도구 | 출력 |
|---|---|---|---|
| ① 주행 | **P4b**가 학습 장면 902개(`scenes/lond_902.txt`)를 제출 설정(N = 16, Q3, harmonizer 끔, 20초, 1.7초부터 모델 운전)으로 closed-loop 주행. 144개씩 7묶음 | 이미지 `jm-a15-b858q3-sft:dagger_p4b`(P4b LoRA 합침), `collect/orchestrate.py --mode closedloop`, 실행기 `<SFT_ROOT>/dagger/run_lond_collect.sh` | 원본 `<SFT_ROOT>/lond_p4b` |
| ② 순간 재기 | 새 계획 순간(1.6초마다)마다 옆 거리·방향·뒤처짐·계획의 3초 부족분을 잼. 새 계획 순간 7,931개 | `sft/dagger/lond_states.py` | `<SFT_ROOT>/dagger/lond/states` |
| ③ CoC·사진·nav | 드라이버가 실제로 만든 CoC, 그 순간 프레임, 경로 안내 충돌 검사 | `coc_from_rollout.py`, `pack.py`, `nav_conflict.py` | `<SFT_ROOT>/dagger/coc/lond`, `packs/lond`·`packs/r3`, `lond/nav` |
| ④ 복귀 순간 고르기 | 4.3 | `lond_states.py` 출력에서 고름 | `<SFT_ROOT>/dagger/r3/states_r3.parquet` (3,493) |
| ⑤ 복귀 정답 | 복귀 플래너 v3p (3.4와 같은 플래너) | `sft/dagger/labels.py` | `<SFT_ROOT>/dagger/r3/labels_r3.parquet` |
| ⑥ manifest | 4.4 | `sft/dagger/build_r3_manifest.py` (사용법은 파일 맨 위) | `manifest/r3_*` |

- 복귀 정답 흐름: 3,493 → 통과 3,401(빠진 것: 충돌만 남음 60, 근거 없는 기어가기 10, 운동 한계 7, 지도 함정 7, 경계 4, 여유 4) → 경로 안내 충돌 99개 제외 → 앞선 상태에서 −2.0 m/s²보다 세게 제동하는 정답 103개 제외 → 3,199.

### 4.3 캡처 지점

- **앞뒤 복귀 행**: P4b 수집의 새 계획 순간 중 옆은 맞고(\|d\| < 0.5 m, 방향 오차 < 5°) 앞뒤만 벗어난 순간.
  - 뒤처짐 0.5–15 m: 2,920개. 15 m 넘는 순간은 뺐다.
  - 앞섬 0.5–5 m: 573개. 사람 경로 끝 3.5초 안은 플래너 규칙대로 뺐다.
- **사람 자리 행**: 새 계획 순간 중 옆 0.5 m 안, 뒤처짐 ±0.5 m 안, 속도 차 1.5 m/s 미만인 순간(on-track 1,759개).
  - 정답은 사람의 다음 6.4초를 그 순간 차의 자세에 다시 붙인 궤적이다.
  - 모델 CoC와 반대로 사람이 움직인 141개, 경로 안내 충돌 68개는 뺐다.
  - 종류: 빨리 816 · 맞음 296 · 천천히 271.
- 검증: crc32(scene_id) % 10 == 0인 장면을 두 DAgger 출처 모두에서 뺐다.

### 4.4 무게

- 복귀 행 종류
  - `rec_faster`: d3 > 0.3 m. d3는 정답의 3초 호 길이 − 실행된 계획의 3초 진행이다.
  - `rec_slower`: d3 < −0.3 m.
  - `rec_right`: 그 사이.
  - 무게는 clip(\|d3\|, 0.3, 3)이고, `rec_right`는 0.3이다.
- 속도대(정지, < 30, 30–54, ≥ 54 km/h)마다 복귀 + 사람 자리 행이 계획을 미는 평균을 \|밀기\| ≤ 0.05 m로 맞춘다(`--cap-push 0.05`). 우세한 쪽을 줄였다.
  - "빨리" 쪽 배율은 차례로 0.539 / 0.232 / 0.121 / 0.168이다.
  - 맞춘 뒤 밀기는 모두 +0.025 m다.
- 장면 하나는 DAgger 무게의 1 %를 넘지 않는다(최대 0.63 %).
- 행마다 `keep_accel`: 1이면 속도도 P4b에 붙잡는다(맞음·`rec_right` 595행, SFT 행 전부). 0이면 속도를 자유롭게 배운다.

### 4.5 학습

| 항목 | 값 (`<SFT_ROOT>/dagger/runs/lonr3/args.json`) |
|---|---|
| 시작 / 붙잡기 기준 | `<SFT_ROOT>/dagger/runs/p4b/lora_final.pt` / 같은 파일 |
| 섞기 | `dagger_frac 0.5` |
| 본 손실 | 모든 행 `q3_fm` **가속도 채널만**(`main_curv_off`). 트레이너의 가속 구간 맞추기는 끔(`no_accel_balance`, `no_dagger_accel_balance`) |
| 붙잡기 | 모든 행(`keep_on all`, `dagger_keep_cols`). 곡률 채널은 늘 붙잡고(속도² 가중), 가속도 채널은 × `keep_accel`. 5배 대상 ×5 |
| 뽑기 | 12,000 = 2장 × 8 × 750 업데이트 |
| 저장 | 75마다. **R3 = `lora_final.pt` (750)** |

```bash
P4B=<SFT_ROOT>/dagger/runs/p4b/lora_final.pt; M=<SFT_ROOT>/dagger/manifest
docker run --rm --gpus '"device=0,1"' --ipc=host \
  -v <HOME>/jm/SFT/sft:/work/sft:ro -v <SFT_ROOT>:<SFT_ROOT> -w /work/sft \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python jm-a15-b858q3-route:20260923-v1 \
  -m torch.distributed.run --nproc_per_node 2 dagger/train_dagger.py \
  --init-lora $P4B --keep-ref $P4B --manifest $M/r3_sft.parquet \
  --dagger-manifest $M/r3_dag.parquet --dagger-labels $M/r3_dag.labels.npz --dagger-frac 0.50 \
  --batch 8 --objective q3_fm --curv-speed-ref 5 --curv-speed-max 25 --curv-on all --lr 2e-4 --save-every 75 \
  --main-curv-off --no-accel-balance --no-dagger-accel-balance --allow-config-mismatch \
  --keep-weight 1.0 --keep-on all --keep-channels both --keep-accel-col keep_accel --keep-boost 5 \
  --keep-boost-heading 15 --keep-boost-speed 1.944 --keep-boost-tags turn,gt_lane_change \
  --dagger-keep-cols --dagger-accel-off-bands H \
  --samples 12000 --out <SFT_ROOT>/dagger/runs/lonr3
```

- R3 DAgger 행은 모두 띠 `L`이라, `--dagger-accel-off-bands H`가 적용되는 행은 없다(명령은 실행 기록 그대로 둠).
- 실행기 원본: `<SFT_ROOT>/dagger/run_r3.sh`.
- 둘째 칸 lonr3c는 `--cap-push 0.15`로 만든 `manifest/r3c15_*`를 쓰고, 나머지는 같다. 고른 저장본은 `lora_step450.pt`다.

---

## 5. 장면별 데이터 경로 파일 (`scenes/`)

세 모델이 쓴 장면마다 원본 장면 파일과 가공 데이터가 어디 있는지 적은 CSV다. 한 줄이 장면 하나다.

| 파일 | 장면 수 | 무엇 |
|---|---:|---|
| `wk_sft_scenes.csv` | 1,810 (학습 1,628 · 검증 182) | WK의 SFT 행. P4b와 R3의 SFT 행도 같은 장면이다 |
| `p4b_dagger_scenes.csv` | 1,240 | P4b의 DAgger 행(`mini_r0_v4`, 2,927행) |
| `r3_scenes.csv` | 902 | P4b 수집 장면(`scenes/lond_902.txt`). R3의 복귀·사람 자리 행은 그중 753개 장면에서 나왔다 |

**공통 칸**

| 칸 | 뜻 |
|---|---|
| `scene_id` | AlpaSim 장면 이름 (`clipgt-<id>`) |
| `release`, `uuid` | NuRec 판(26.01 / 26.04)과 장면 파일 이름 |
| `usdz` | AlpaSim 작업 공간의 장면 파일 경로 (아래로 가는 심볼릭 링크) |
| `usdz_nurec_source` | 실제 장면 파일 위치. 26.04는 `<NUREC_ROOT>/data_2604/…`, 26.01은 `<NUREC_ROOT>/data_2601/…` |

**`wk_sft_scenes.csv`**

| 칸 | 뜻 |
|---|---|
| `split`, `n_moments` | `train` / `val182`, 그 장면의 학습 순간 수(합 62,295) |
| `gtfollow_rollout_asl` | 사진을 찍은 GT 추종 주행 기록(`<SFT_ROOT>/gtfollow_off*`) |
| `pack_dir` | 학습에 쓴 장면 묶음(사진·자차 위치·GT·nav) |
| `coc_npz` | 순간별 CoC 문장과 학습 전 계획 |
| `share_pack_dir` | 기존 팀 공유 폴더의 같은 묶음(`<SFT_ROOT>/share/SFT/packs`, 하드 링크라 내용이 같다) |

**`p4b_dagger_scenes.csv`**

| 칸 | 뜻 |
|---|---|
| `n_rows`, `rows_by_band` | 그 장면의 DAgger 행 수와 띠별 수(예: `A:1 B:2`) |
| `closedloop_rollout_asl`, `session_uuid` | 상태를 고른 학습 전 모델의 closed-loop 주행 기록(`<SFT_ROOT>/closedloop_off*`) |
| `pack_dir` | 사진·이력 묶음(`<SFT_ROOT>/dagger/packs/r0_v2/<session_uuid>`) |
| `coc_npz` | 그 주행에서 드라이버가 만든 CoC(`<SFT_ROOT>/dagger/coc/r0`) |
| `share_pack_dir` | 기존 팀 공유 폴더의 같은 묶음(`<SFT_ROOT>/share/DAgger/packs`) |

**`r3_scenes.csv`**

| 칸 | 뜻 |
|---|---|
| `heldout_val` | 검증용으로 뺀 장면(crc32(scene_id) % 10 == 0, 95개) |
| `n_recovery_train`, `n_recovery_val` | 앞뒤 복귀 행 수(합 2,872 / 327) |
| `n_ontrack_train`, `n_ontrack_val` | 사람 자리 행 수(합 1,383 / 167) |
| `collection_rollout_asl`, `session_uuid` | P4b 수집 주행 기록(`<SFT_ROOT>/lond_p4b`) |
| `recovery_pack_dir`, `ontrack_pack_dir` | 복귀 행 사진 묶음(`packs/r3`), 사람 자리 행 사진 묶음(`packs/lond`) |
| `coc_npz` | 드라이버가 만든 CoC(`<SFT_ROOT>/dagger/coc/lond/b*`) |
| `note` | 9개 장면만 적혀 있다. 6개는 모든 주행 시도가 인프라 오류, 3개는 주행은 통과했으나 순간 표에 들어가지 않았다. 9개 모두 학습 행이 없다. 이 장면들은 `collection_rollout_asl`에 시도한 기록을 `;`로 이어 적었다 |

- 순간(행) 단위 목록은 각 manifest에 있다: `<SFT_ROOT>/manifest.parquet`, `<SFT_ROOT>/dagger/manifest/mini_r0_v4.parquet`, `<SFT_ROOT>/dagger/manifest/r3_dag.parquet`(+ `r3_sft.parquet`).
- `scenes/lists/`에는 문서가 가리키는 장면 목록 원본을 그대로 넣었다: `scenes.csv`(1,923개 장면 표), `route_sanity_reject.txt`(56, 전부 제외), `eval441.txt`(평가 441, 학습에 안 씀), `val182.txt`, `train1628.txt`(P4b DAgger 상태를 고른 학습 장면), `lond_902.txt`(P4b 수집 장면).
- CSV의 `usdz` 칸은 학습 서버의 심볼릭 링크다. 다른 서버에서는 `usdz_nurec_source` 칸(실제 위치)을 쓴다.
- 이 파일들은 학습 서버에서 `python -I <HOME>/jm/SFT/sft/reproduce_scene_paths.py`로 다시 만들 수 있다(읽기만 한다).

---

## 6. 코드 사본 (`code/`)

원리를 보기 위한 사본이다. 학습 서버의 코드를 그대로 복사했고, 코드 안의 경로는 학습 서버 기준이다(맨 위 "경로 읽는 법").

- 모델 본체는 이 사본에 없다. W8 Alpamayo 1.5와 CoC-CFG Q3 런타임은 Docker 이미지 `jm-a15-b858q3-route:20260923-v1` 안(`/app/jm_fixed32`, `/app/jm_b858q3`)에 있다.
- 학습 코드는 `sft/runtime_io.py`를 거쳐 그 런타임을 그대로 불러 쓴다. 그래서 학습 입력이 실제 추론과 같다.
- 각 학습 파일의 맨 위 설명(docstring)에 그 단계의 규칙이 적혀 있다.

| 단계 (문서 장) | 파일 | 하는 일 |
|---|---|---|
| 수집 (1.1, 2.1, 3.2, 4.2) | `collect/orchestrate.py`, `run_chunk.py`, `prefetch.py`, `configs/` | AlpaSim 주행을 묶음으로 돌린다. `--mode gtfollow`(GT 추종 촬영) / `closedloop`(모델 운전), `--cache-ticks 16` |
| WK 데이터 (2.1–2.3) | `sft/pack_scenes.py` → `sft/select_states.py`, `sft/map_tags.py` → `sft/gen_coc.py` → `sft/build_manifest.py`. 실행 순서는 `sft/chain_coc2.sh` | 장면 묶음 → 학습 순간·태그 → CoC 생성(제출 모델 재현) → manifest(뽑기 무게) |
| 입력·모델·LoRA (1.2, 1.3) | `sft/runtime_io.py`, `sft/data.py`, `sft/lora.py` | 이미지 안 런타임으로 입력을 만들고 모델을 불러온다. 정답 궤적 → 가속도·곡률. LoRA |
| WK 학습 (1.4, 2.4) | `sft/train.py`(맨 위 설명에 `q3_fm` 전체), v2 실행기 `sft/sft_v2.py`, 평가 `sft/eval_openloop.py` | `q3_fm` 학습과 저장본 평가 |
| DAgger 상태 (3.3) | `sft/dagger/states.py`, `rollout_io.py` | closed-loop 기록에서 띠 A–F 상태를 고른다 |
| 복귀 정답 (3.4) | `sft/dagger/planner.py`(복귀 플래너 v3p), `sim.py`(공식 MPC로 몰아 보기), `labels.py`, `label_qa.py` | 정답 궤적을 만들고 점검한다 |
| DAgger 입력 (3.2, 4.2) | `sft/dagger/pack.py`, `coc_from_rollout.py`, `nav_conflict.py` | 사진 묶음, 드라이버가 만든 CoC, 경로 안내 충돌 제외 |
| P4b manifest (3.5) | `sft/dagger/p4b_manifest_version/build_dagger_manifest_before_lr_fix.py`(P4b 때 판), 지금 판 `sft/dagger/build_dagger_manifest.py` | 띠 몫과 무게 |
| P4b·R3 학습 (3.6, 4.5) | `sft/dagger/train_dagger.py`(맨 위 설명에 keep·채널 옵션) | SFT·DAgger 섞기, keep, 채널별 손실 |
| R3 데이터 (4.2–4.4) | `sft/dagger/lond_states.py` → `labels.py` → `build_r3_manifest.py`(공통 함수는 `build_lon_manifest.py`, `build_lond_manifest.py`) | 수집 기록의 계획 순간 재기 → 복귀 정답 → manifest(밀기 0) |
| 실행기 | `runners/run_mini_data_v4.sh`(P4b 데이터), `runners/run_p4.sh`(P4b 학습, `arm p4b` 줄), `runners/run_lond_collect.sh`(P4b 수집), `runners/r3/r3_data.sh`(R3 데이터), `runners/run_r3.sh`(R3 학습·평가) | 실제로 돌린 순서와 인자 |
| 배포 (1.6) | `deploy/Dockerfile`, `build.sh`, `overlay/entrypoint.py`, `overlay/lora.py` | 드라이버가 불러올 때 LoRA를 expert에 합치는 이미지. LoRA 파일 자체는 공유 데이터의 `runs/…/lora_final.pt` |
| 경로 파일 (5) | `sft/reproduce_scene_paths.py` | `scenes/*.csv`를 만든다 |

- 실행기에는 GPU 예약·대기열 같은 학습 서버 전용 처리가 섞여 있다. 학습 인자는 각 학습 결과 폴더의 `args.json`이 기준이다(0장 표의 LoRA 경로 옆 폴더).

