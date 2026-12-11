# 복귀 플래너 (규칙 기반) — 사용법

`../labels_r0_v4.npz`의 정답 궤적을 만든 플래너(판 **v3p**)와, 그 앞뒤로 순간을 고르고 정답을 거르는 코드다. 코드는 그 정답을 만든 판과 같다. 설명문과 주석 몇 줄, 그리고 서버 경로만 바꿨다(서버 경로는 `<…>`나 빈 값으로 두었다).

## 1. 하는 일

모델이 몰다가 사람 경로(GT)에서 벗어난 순간에서, 다시 사람 경로로 돌아오는 6.4초 궤적을 계산한다. 지도, 기록된 주변 차, 사람 경로를 모두 본다.

1. **기본 후보**: 2.5초짜리 5차 다항식 곡선으로 사람 경로에 다시 합류한다. 속도는 같은 자리에서 사람이 낸 속도를 따른다. 곡선에서는 옆 가속을 3 m/s² 이하로 맞추고, 앞차와는 ACC 모델로 간격을 둔다. 정지선, STOP 표지, 정지로 끝나는 기록에서는 선다.
2. **점검에 걸리면 정해진 순서로 다른 후보를 시험한다**: 합류 시간 3.0 → 3.5 → 4.0 → 2.0초, 1초 버틴 뒤 합류, 감속, 양보, 기다렸다 출발, 서기 순서다. 모두 걸리면 정답을 만들지 않는다.
3. **카메라로 보이지 않는 이유로는 움직이지 않는다**: 사람을 따라잡으려고 더 빨리 가지 않고, 사람이 이미 떠난 정지선에서 다시 서지 않는다.

점검 항목은 충돌(앞·옆·뒤, 여유 차 0.3 m·보행자 0.5 m), 도로 이탈(공식 규칙 + 0.3 m 여유), 통로(사람 경로에서 3.8 m 안), 움직임 한계(옆 가속, 감속·가속, 곡률)다. 끝으로 공식 MPC 제어기로 3.5초를 실제로 몰아 본 경로를 한 번 더 점검한다. 세부 기준은 `planner.py` 맨 위 설명에 있고, 기준값은 `planner.Params`에 모여 있다.

## 2. 파일

| 파일 | 역할 | 단계 |
|---|---|---|
| `states.py` | 주행 기록에서 정답을 달 순간을 고르고 띠(A–F)를 붙인다 | ① |
| `labels.py` | 고른 순간마다 플래너를 돌려 정답 궤적을 만든다 | ② |
| `label_qa.py` | 정답 → 모델 행동 → 궤적 왕복 점검 | ③ |
| `nav_conflict.py` | 경로 안내와 반대로 꺾는 교차로 정답을 지도 차로 그래프로 찾는다 | ④ |
| `planner.py` | 플래너 본체. `Teacher`(주행 기록 하나에 묶인 플래너)와 `Teacher.plan()` | ①②가 씀 |
| `sim.py` | 공식 AlpaSim 제어기·차량 모델로 궤적을 몰아 본다 (플래너의 제어기 점검) | 공통 |
| `rollout_io.py` | closed-loop 주행 기록을 읽고, 공식 채점 코드로 궤적을 채점한다 | 공통 |
| `oracle.py` | 검증용: 플래너가 직접 차를 몰아 장면 끝까지 돌아오는지 본다 | 선택 (6장) |

## 3. 준비물

- **AlpaSim** (커밋 `20235345d7ea9eed5d5156099cf219cd35b2e4dc`)의 venv에서 돌린다. 쓰는 패키지는 `alpasim_utils`, `alpasim_controller`, `alpasim_grpc`, `eval`이고, 그 밖에 `shapely`, `scipy`, `omegaconf`, `numpy`, `pandas`를 쓴다. 모든 단계가 GPU 없이 CPU로 돈다.
- **closed-loop 주행 기록**: 정답을 달 주행을 AlpaSim으로 직접 만든다. AlpaSim 출력 폴더(`--roots`로 주는 폴더) 아래에서 다음 파일을 읽는다.

  ```
  <root>/c*/                                              chunk 폴더 = run_dir
    chunk-manifest.json                                   scene별 결과 (status가 pass·fail인 주행만 쓴다)
    eval-config.yaml                                      채점 설정
    controller-config.yaml                                제어기 설정
    controller/alpasim_controller_<rollout_id>.csv        tick마다 차 상태 (timestamp_us, x, y, vx, wz, acceleration, …)
    rollouts/<scene_id>/<rollout_id>/rollout.asl          주행 기록 (사람 궤적, 주변 차, 자차, 드라이버 응답)
  ```

- **지도**: NuRec scene 파일(`<uuid>.usdz`)에서 읽는다. `rollout_io.py` 맨 위의 `SCENES_CSV`에 `scene_id`와 `usdz`(파일 경로) 칸이 있는 CSV 경로를 넣는다(지금 값 `scenes.csv`).
- **③용 환경**: `torch`와 Alpamayo 1.5 패키지(`alpamayo1_5`)가 있는 환경이 필요하다. `label_qa.py` 맨 위의 `ARTIFACT_CFG`를 Alpamayo 1.5 모델의 `config.json`(`action_space_cfg`가 들어 있는 파일) 경로로 바꾼다.

## 4. 정답 만드는 순서

모든 명령은 이 폴더에서 AlpaSim venv의 python으로 돌린다(`<AlpaSim venv>/bin/python …`).

**① 순간 고르기**

```bash
python states.py --roots <AlpaSim 출력 폴더들> --scenes scenes.txt --round r1 --out states.parquet --workers 16
```

- `--scenes`: 쓸 scene 목록 txt (한 줄에 `scene_id` 하나). **`train` scene만 넣는다**(`../split.json`의 `train`). 평가 scene의 주행으로 정답을 만들면 평가가 오염된다.
- `--round`: 아무 이름표 (`moment_id` = `<round>|<scene_id>|<t0_us>`의 앞부분).
- `--roots`를 여러 개 주면 같은 scene은 뒤 폴더가 이긴다(재실행 덮어쓰기).
- 출력 한 행 = 쓸 수 있는 후보 순간 하나. `moment_id`, `round`, `scene_id`, `session_uuid`, `asl`, `run_dir`, `t0_us`, `band`, `d`, `lag`, `psi`, `v`, `v_gt`, `ttf_s`, `is_inf`, `selected` 등. 띠의 조건과 단위는 `../../README.md` 2.3절과 같다.
- `selected`: 한 주행에서 뽑힌 순간이다. B–D는 최대 16개(한 이탈의 앞 2개 먼저), A·E는 4개, F는 6개까지 뽑는다.
- `is_inf`: 드라이버가 그 tick에 새로 계획했는가. CoC 문장은 드라이버가 계획한 tick에만 있다.
- **②에 넘길 행은 직접 고른다.** 공유 데이터는 `selected == True`이고 `is_inf == True`인 순간을 썼다. 그중 B–F는 전부(2,482개), A는 무작위 1,000개를 골라 모두 3,482개였다.

**② 정답 만들기**

```bash
python labels.py --states states.parquet --out labels.parquet --workers 16
```

입력은 ①의 출력이다. 꼭 필요한 칸은 `asl`, `run_dir`, `t0_us` 셋이고, 다른 칸은 그대로 따라간다. `t0_us`는 제어기 CSV의 `timestamp_us`에 있는 tick이어야 한다.

| 출력 칸 | 뜻 |
|---|---|
| `ok` | 정답을 만들었으면 `True` |
| `why` | 못 만든 이유: `no_csv_row`(그 tick이 CSV에 없음), `map_trap`(사람 주행 자체가 도로 이탈로 채점되는 지도 오류 구간), `no_candidate:<점검>`(모든 후보가 그 점검에 걸림), `past_stop`(사람이 아직 서 있는 정지선을 이미 지남), `crawl`(앞이 비었는데 사람 속도의 절반도 못 냄), `error` |
| `cand` | 통과한 후보: `default`(2.5초 합류), `T3`·`T3.5`·`T4`·`T2`(합류 시간), `fast<T>`(고속 긴 합류), `hold1`(1초 버틴 뒤 합류), `slow1`·`slow2`(목표 속도 −1·−2 m/s), `yield<감속>`(양보), `wait<초>`, `stop` |
| `d0`, `psi0`, `v0` | 시작 순간의 옆 거리(m, + = 경로 왼쪽), 방향 차(rad), 속도(m/s) |
| `future_xyz` | 정답 위치 64 × 3을 펼친 목록. `np.array(x).reshape(64, 3)` |
| `future_rot` | 정답 방향 64 × 3 × 3을 펼친 목록. `np.array(x).reshape(64, 3, 3)` |
| `loss_mask` | 64칸. `False` = 녹화 기록이 끝난 뒤의 칸 (기록 밖이라 만들어 낸 값) |
| `lat_acc`, `a_min`, `a_max`, `jerk_max`, `corridor_max` … | 통과한 후보의 점검 수치 |

정답의 형식은 `../labels_r0_v4.npz`와 같다. t0 + 0.1 … 6.4초를 t0 순간 차(rig) 기준 좌표(x = 앞, y = 왼쪽, z = 위)로 나타낸다.

**③ 왕복 점검** — 세 단계

```bash
python label_qa.py prep --labels labels.parquet --out qa_in.npz                       # AlpaSim venv
python label_qa.py rt --inp qa_in.npz --out qa_out.npz                                # torch + alpamayo1_5 환경, CPU
python label_qa.py merge --labels labels.parquet --qa qa_out.npz --out labels_qa.parquet   # AlpaSim venv
```

- 정답을 Alpamayo 1.5의 `traj_to_action`으로 행동(가속도·곡률)으로 바꿨다가 `action_to_traj`로 되돌린다.
- 되돌린 궤적이 1.6초에서 0.05 m, 5초에서 0.15 m 넘게 어긋나면 그 정답을 뺀다. 정규화한 행동 크기가 max(7.5, 사람 경로의 곡률 ÷ 0.026148 + 1.5)를 넘어도 뺀다. 뺀 행은 `ok = False`, `why = "check_d_image"`가 된다.
- v4에서는 3,170개 중 57개가 빠졌다.

**④ 경로 안내 판정**

```bash
python nav_conflict.py --labels labels_qa.parquet --coc <nav 폴더> --out nav_conflict.parquet --workers 8
```

- 사람이 교차로에서 경로 안내와 다른 쪽으로 돈 정답을 찾는다. 이런 정답은 카메라와 안내 문장으로는 알 수 없는 방향을 가르친다. 판정에는 지도의 차로 그래프를 쓴다. 정답의 앞 4초(최소 20 m) 안의 갈림길에서 갈래마다 방향을 본다. 다음 두 경우를 충돌로 친다. 그냥 굽은 길은 충돌이 아니다.
  - 안내가 직진인데 사람이 돌았다. 교차로 안에서 돌았거나, 더 곧은 갈래가 있었거나, 모든 갈래가 회전이었던 경우다.
  - 안내와 반대쪽으로 돌았다.
- `--coc <nav 폴더>`: 주행마다 `<session_uuid>.npz` 파일 하나. 배열 세 개가 있으면 된다. 이름은 `--coc`지만 경로 안내만 읽는다.
  - `t0_us` (int64): tick 시각
  - `nav` (문자열): 그 tick에 드라이버가 받은 경로 안내 문장
  - `ok` (bool): 이 tick을 쓸지
  
  자기 드라이버 로그에서 만들면 된다.
- 출력의 `nav_conflict == True`인 행을 뺀다. v4에서는 175행이 빠졌다.
- 알려진 빈틈: 회전교차로, 이미 반쯤 돈 회전, 한 tick만 바뀌는 안내 문장. 회전교차로 직진 2건이 잘못 걸린 적이 있다.

**⑤ 모으기**: `ok == True`이고 `nav_conflict == False`인 행의 `future_xyz`, `future_rot`, `loss_mask`가 정답이다.

## 5. 파이썬에서 부르기

```python
import sys; sys.path.insert(0, "planner")
import rollout_io as rio, planner as PL, sim as S, labels as LB

R = rio.load_rollout(asl, run_dir)          # 주행 기록 하나 (지도 포함)
T = PL.Teacher(R)                           # 이 주행에 묶인 플래너. 기준값은 PL.Params()
row = R.csv[R.csv.timestamp_us == t0].iloc[0]   # 그 tick의 차 상태
res = T.plan(t0, S.csv_pose(row), float(row.vx), float(row.acceleration),
             yaw_rate=float(row.wz), veh_row=row)    # veh_row를 주면 제어기 점검까지 한다
if res.ok:
    xyz, rot = LB.to_label(res.traj, R.ego_rig().interpolate_pose(t0))   # (64, 3), (64, 3, 3), t0 좌표
```

- `res`: `ok`, `name`(후보 이름), `traj`(65개 rig 위치, 주행 기록의 지역 좌표, 0번 = 지금), `checks`(점검 결과), `tried`(시험한 후보들).
- `labels.py`의 `label_rollout()`은 여기에 거르기 세 가지(지도 오류 구간, 정지선 통과, 기어가기)를 더한다. 같은 정답을 원하면 `label_rollout()`을 쓴다.

## 6. 플래너 검증 (`oracle.py`, 선택)

플래너 기준값(`planner.Params`)을 바꿨다면, 바뀐 플래너가 여전히 차를 돌려 놓는지 이 코드로 확인한다. 정답을 만드는 데는 필요 없다.

```bash
python oracle.py select --roots <AlpaSim 출력 폴더들> --out oracle_states.parquet --scenes scenes.txt
python oracle.py run --states oracle_states.parquet --out results.parquet --alphas 1.0,0.8,0.5 --workers 24
python oracle.py summary --results results.parquet
python oracle.py check-sim --states oracle_states.parquet --n 20     # 시뮬레이터 재현 확인: 기록된 계획을 다시 몰아 본다
```

- `select`: 주행마다 채점 구간 안에서, 사람 경로에서 0.5 / 1 / 2 / 3 m를 처음 넘는 순간을 시작점으로 고른다.
- `run`: 그 순간부터 플래너가 공식 제어기로 차를 몬다. 16 tick마다 다시 계획하고, 기록된 주변 차와 함께 장면 끝까지 간 뒤 공식 채점으로 판정한다. `alpha < 1`은 플래너 계획의 일부만 따르는 경우다(학생이 반쯤 배운 상태를 흉내 냄).
- 우리 결과(244개 순간): 플래너 실패 0.4 %(244개 중 1개), 6초 안에 0.5 m 안으로 돌아온 비율 약 89–91 %. 같은 순간에 원래 주행은 36.1 %가 실패했다.

## 7. 공유한 정답과의 차이

`../labels_r0_v4.npz`는 4장의 ①–④를 거친 뒤 두 가지가 더 적용됐다. 그 코드는 넣지 않았다.
- 지도 오류 구간이 한 번이라도 나온 장면은 행을 통째로 뺐다(11행).
- 경로 안내 판정은 이 `nav_conflict.py`와 그 이전 판 규칙의 합집합으로 뺐다. 이전 판 코드는 넣지 않았다.
