# SO101_PickPlace_RL · SO-101 단일 큐브 Pick-and-place (비대칭 PPO)

**목차**

1. [폴더 구성](#1-폴더-구성) · [의존성](#1-1-의존성)
2. [시뮬레이션에서 검증하기 (PC)](#2-시뮬레이션에서-검증하기-pc) · [설치](#2-1-설치-처음-한-번) · [시험과 평가](#2-2-시험과-평가) · [기대 결과](#2-3-기대-결과)
3. [학습하기](#3-학습하기) · [v3_ft까지의 학습 과정](#3-1-v3_ft까지의-학습-과정) · [실행](#3-2-실행)
4. [방법 요약](#4-방법-요약) · [실물 결과](#실물-결과-2026-12-18-v3_ft_policy_final)
5. [실물 시연 (Jetson · field_run.sh)](#5-실물-시연-jetson--field_runsh) · [field_run.sh로 시연](#5-1-field_runsh로-시연) · [공용 Python 환경](#5-2-공용-python-환경-처음-한-번) · [비전 패키지 빌드](#5-3-비전-패키지-빌드) · [팔 드라이버 빌드](#5-4-팔-드라이버-빌드) · [카메라 보정과 관절 영점](#5-5-카메라-보정과-관절-영점-장비가-바뀌었을-때)
6. [출처](#6-출처)

함께 보는 문서: [터미널별 실물 실행 (ONESHOT.md)](ONESHOT.md) · [01v3 모델 상세](Simulation/01v3_RobotLab_PPO/README.md)

---

무작위 위치·방향에 놓인 25 mm 큐브를 SO-101 로봇팔로 집어, 50 mm 정사각형 목표 안에 내려놓고 2초 동안 유지한다. MuJoCo 시뮬레이션에서 비대칭 PPO(Stable-Baselines3)로 팔의 행동을 학습하고, 실물에서는 탑 카메라의 YOLO 검출을 로봇 기준 좌표로 바꿔 같은 정책에 넣는다.

| 확인하려는 것 | 절 | 필요한 것 |
|---|---|---|
| 정책이 시뮬레이션에서 과제를 수행하는지 | [2](#2-시뮬레이션에서-검증하기-pc) | Linux 또는 WSL, Python 3.11 (GPU 불필요, 약 10분) |
| 같은 방법으로 다시 학습되는지 | [3](#3-학습하기) | 위 환경 (+ 전체 학습은 NVIDIA GPU 권장) |
| 실물 팔로 시연 | [5](#5-실물-시연-jetson--field_runsh) | Jetson + ROS 2, SO-101 팔, 탑 카메라 |

**결과 영상** (`v3_ft_policy_final`): [실물 시연](media/real_v3_ft.gif) ([4장](#실물-결과-2026-12-18-v3_ft_policy_final)) · 시뮬레이션 시드 0~9 [기본 조건 10/10](media/sim_v3_ft_seed0-9.gif) · [처짐 0.10 + 지연 1 step 10/10](media/sim_v3_ft_sag010_delay1_seed0-9.gif) ([2-3절](#2-3-기대-결과))

## 기술 스택

| 분야 | 기술 |
|---|---|
| **언어** | ![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![Bash](https://img.shields.io/badge/Bash-4EAA25?style=for-the-badge&logo=gnubash&logoColor=white) |
| **강화학습** | ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white) ![Stable-Baselines3 (PPO)](https://img.shields.io/badge/Stable--Baselines3%20%28PPO%29-2E7D32?style=for-the-badge&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIuNCIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBzdHJva2UtbGluZWpvaW49InJvdW5kIj48cGF0aCBkPSJNMTIgMyAyIDhsMTAgNSAxMC01ek0yIDEyLjVsMTAgNSAxMC01TTIgMTdsMTAgNSAxMC01Ii8%2BPC9zdmc%2B&logoColor=white) ![Gymnasium](https://img.shields.io/badge/Gymnasium-0081A5?style=for-the-badge&logo=openaigym&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white) ![TensorBoard](https://img.shields.io/badge/TensorBoard-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white) |
| **시뮬레이션** | ![MuJoCo](https://img.shields.io/badge/MuJoCo-4285F4?style=for-the-badge&logo=deepmind&logoColor=white) |
| **비전** | ![Ultralytics YOLO11 Pose](https://img.shields.io/badge/Ultralytics%20YOLO11%20Pose-111F68?style=for-the-badge&logo=ultralytics&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white) ![GStreamer](https://img.shields.io/badge/GStreamer-C2185B?style=for-the-badge&logo=gstreamer&logoColor=white) |
| **로봇·하드웨어** | ![ROS 2](https://img.shields.io/badge/ROS%202-22314E?style=for-the-badge&logo=ros&logoColor=white) ![NVIDIA Jetson](https://img.shields.io/badge/NVIDIA%20Jetson-76B900?style=for-the-badge&logo=nvidia&logoColor=white) ![SO-101 (Feetech STS3215)](https://img.shields.io/badge/SO--101%20%28Feetech%20STS3215%29-455A64?style=for-the-badge&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIuNCIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBzdHJva2UtbGluZWpvaW49InJvdW5kIj48cGF0aCBkPSJNMyAyMWgxME04IDIxdi01bC0yLTYgOS01IDMgNE0xNSAxMGwzLTEgMyAyIi8%2BPGNpcmNsZSBjeD0iNiIgY3k9IjEwIiByPSIxLjYiLz48Y2lyY2xlIGN4PSIxNSIgY3k9IjUiIHI9IjEuNiIvPjwvc3ZnPg%3D%3D&logoColor=white) |
| **환경·테스트** | ![Ubuntu (WSL2)](https://img.shields.io/badge/Ubuntu%20%28WSL2%29-E95420?style=for-the-badge&logo=ubuntu&logoColor=white) ![CUDA](https://img.shields.io/badge/CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white) ![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white) |

버전은 [1-1. 의존성](#1-1-의존성) 참고.

## 1. 폴더 구성

```text
SO101_PickPlace_RL/
├── README.md
├── ONESHOT.md                    실물 시연을 터미널별로 직접 실행하는 순서 (field_run.sh를 나눠 실행)
├── media/                        결과 영상(GIF)과 썸네일: 시뮬레이션 sim_* (시드 0~9, 기본 / 처짐·지연), 실물 real_*
├── Model/01v3_RobotLab_PPO/
│   ├── policies/
│   │   ├── v3_ft_policy_final.zip      채택 정책 (배포용 actor, 20M step)
│   │   ├── v3_ft_policy_best.zip       같은 학습의 검증 최고점 (6M step)
│   │   └── v3_ft_ppo_final.zip         이어 학습용 전체 PPO 모델 (actor + critic + optimizer)
│   └── results/v3_ft/            학습 설정(config_used.yaml), 진행(progress.csv), 검증(validation.csv), run.json
├── Model/01v2_RobotLab_PPO/      1단계 모델 (v3_ft의 출발점)
│   ├── policies/ppo_s1_policy_final.zip  처음부터 학습한 01v2 정책. v3_ft가 이 actor에서 시작
│   └── results/ppo_s1/           학습 설정·보상 코드 사본·진행·검증 기록과 평가 결과(eval/)
├── Simulation/01v2_RobotLab_PPO/ 1단계 학습 코드 (ppo_s1을 학습한 시점 그대로, 접근 기울기 35°)
├── Simulation/01v3_RobotLab_PPO/ 2단계·최종 시뮬레이션·학습·평가·실물 실행 코드 (모델 상세는 이 폴더의 README)
│   ├── config.yaml               과제·제어·관측·판정·무작위화·학습 설정
│   ├── models/                   MuJoCo 장면 (팔, 큐브, 작업판, STL)
│   ├── pick_place/               env, reward, judge, perception, controller, train, evaluate, robustness, record_video, ros_node, joint_check·zero_calibrate(관절 점검·영점) …
│   ├── tests/                    pytest 63개 (01v2는 49개)
│   ├── requirements.txt          PC용 패키지 버전
│   └── robot_params.yaml         실물 관절 부호·영점·그리퍼 부하 배율
├── field_run.sh                  ★ 실물 시연 한 번에 (카메라 → 드라이버 → 정책 → 기록 → 회차 메뉴)
├── field_setup.bash              Jetson 터미널 환경 선택 (ROS, .venv, 빌드 결과, 작업 폴더, 정책 경로)
├── ready_pose.py                 실물 팔을 준비 자세로 옮기는 보조 스크립트 (field_run 메뉴 r)
├── requirements-robot-jetson.txt Jetson 공용 .venv에 넣는 정책·드라이버 패키지
├── driver/so101_driver/          SO-101 서보 드라이버 ROS 2 패키지
├── yolo/                         탑 카메라 큐브 검출(yolo_vision)·좌표 변환(cube_vision) ROS 2 패키지, 가중치, 보정 도구, 학습 데이터
└── field_logs/                   v3_ft 실물 시험 기록, 그리고 01v3 가림 모델을 맞춘 ppo_s1 실물 기록(trial_01v2_1413)
```

### 1-1. 의존성

| 어디서 | 무엇 | 버전 정보 |
|---|---|---|
| PC (시뮬레이션·학습·평가) | Python 3.11 권장, torch 2.9.1, stable-baselines3 2.9.2, gymnasium 1.3.0, mujoco 3.11.0, numpy 1.26.4 … | `Simulation/01v3_RobotLab_PPO/requirements.txt` (01v2도 같음) |
| PC · 학습 당시 환경 | WSL2 Ubuntu(glibc 2.35), Python 3.10.12, torch 2.9.1+cu126(ppo_s1)·cu128(v3_ft), v3_ft는 RTX 5070·24스레드 | 각 정책 zip 안의 `system_info.txt`. 패키지 버전은 requirements.txt와 같다 |
| Jetson (실물 정책·드라이버) | ROS 2, colcon, cv_bridge, NVIDIA torch 2.4 · CUDA 12.2 (설치하지 않고 고정), stable-baselines3 2.7.1, gymnasium 1.2.3, mujoco 3.11.0 | `requirements-robot-jetson.txt`, torch 고정 예시 `yolo/jetson-constraints.example.txt` |
| Jetson (서보 통신) | vassar-feetech-servo-sdk | 버전 고정 없음 (5-2절 설치 명령) |
| Jetson (카메라 검출) | Ultralytics 8.3.253 (YOLO11 Pose), OpenCV·GStreamer | `yolo/requirements-training.txt`, [비전 설치 안내](yolo/docs/vision_training.md) |
| ROS 2 패키지 | rclpy, sensor_msgs, std_msgs, geometry_msgs, cv_bridge, launch_ros, python3-yaml·numpy·opencv | 각 `package.xml` (`driver/so101_driver`, `yolo/yolo_vision`, `yolo/cube_vision`) |
| 장비 | SO-101 팔 (Feetech STS3215 서보 6개), 탑 카메라, 25 mm 큐브, 작업판 | 직렬 포트·속도 제한: `driver/so101_driver/config/joints.yaml` |

## 2. 시뮬레이션에서 검증하기 (PC)

Ubuntu 또는 WSL의 Bash에서 실행한다. 저장소는 어느 위치에 풀어도 된다. 2·3장의 각 명령 블록은 새 터미널에서 **압축을 푼 최상위 폴더(이 README.md가 있는 곳)** 에서 시작하고, 첫 줄의 `cd`로 `Simulation/` 아래 해당 폴더(검증은 `01v3_RobotLab_PPO`)에 들어가 나머지를 실행한다. 코드와 명령 안의 경로는 모두 이 폴더 기준 상대 경로다.

### 2-1. 설치 (처음 한 번)

```bash
cd Simulation/01v3_RobotLab_PPO                 # 압축을 푼 최상위 폴더에서
python3 -m venv .bootstrap && .bootstrap/bin/python -m pip install uv       # Python 3.11이 이미 있으면 이 줄과 다음 줄 대신
.bootstrap/bin/uv python install 3.11 && .bootstrap/bin/uv venv --python 3.11 --seed .venv   #   python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu    # NVIDIA GPU로 학습하려면 .../whl/cu128
python -m pip install -r requirements.txt
```

### 2-2. 시험과 평가

```bash
cd Simulation/01v3_RobotLab_PPO && source .venv/bin/activate   # 최상위 폴더에서. 2-1에 이어 같은 터미널이면 source만
P=../../Model/01v3_RobotLab_PPO/policies

env -u PYTHONPATH python -m pytest -q                       # 63 passed

# 공식 시작 조건 시드 0~99. 회차별 결과 CSV와 요약 JSON이 outputs/check/ 에 생긴다
OMP_NUM_THREADS=1 python -m pick_place.evaluate --policy $P/v3_ft_policy_final.zip \
    --seeds 0-99 --jobs 8 --output-dir outputs/check
# 실물 수준 서보 처짐(0.10 rad/N·m)과 명령 지연 1 step(50 ms)
OMP_NUM_THREADS=1 python -m pick_place.evaluate --policy $P/v3_ft_policy_final.zip \
    --seeds 0-99 --jobs 8 --sag 0.10 --delay 1 --output-dir outputs/check_field
# 미세 섭동 시험: 매 step 관측에 표준편차 1e-6 섭동, 시드마다 10회 (약 2분). outputs/robustness/ 에 결과
OMP_NUM_THREADS=1 python -m pick_place.robustness --policy $P/v3_ft_policy_final.zip \
    --seeds 0-99 --trials 10 --jobs 8

# 영상 (창 없이 녹화). WSL에서 화면이 깨지면 MUJOCO_GL=egl 대신 LIBGL_ALWAYS_SOFTWARE=1 MUJOCO_GL=glfw
MUJOCO_GL=egl python -m pick_place.record_video --policy $P/v3_ft_policy_final.zip \
    --seeds 0-9 --no-preview --output outputs/video/v3_ft.mp4
# 처짐·지연을 넣은 영상. 결과 CSV가 영상 폴더에 생기므로 폴더를 나눈다
MUJOCO_GL=egl python -m pick_place.record_video --policy $P/v3_ft_policy_final.zip \
    --seeds 0-9 --sag 0.10 --delay 1 --no-preview --output outputs/video_field/v3_ft_sag010_delay1.mp4

# 실시간으로 보기 (녹화·평가 결과에 영향 없음). 창에서 space 일시정지, . 한 step, n 다음 seed,
# r 다시, c 카메라 전환, +/- 배속, q 종료. 회차가 끝나면 터미널에 결과가 찍힌다
python -m pick_place.view --policy $P/v3_ft_policy_final.zip --seeds 0-9
```

녹화 명령에 `--no-preview` 대신 `--preview`를 붙이면 녹화하면서 같은 장면을 WSLg 창으로 볼 수 있다. 뷰어는 `--camera top_view`(위에서 보기), `--speed 0.5`(배속), `--size 1280x960`(창 크기)을 받는다. `evaluation_episodes.csv`의 `termination_reason`은 회차가 끝난 사유(`success`, `timeout`, `cube_dragged` …)이고, `final_goal_overrun_mm`는 종료 순간 큐브가 목표 경계를 벗어난 거리다.

### 2-3. 기대 결과

2026-12-19 측정, 2026-12-20 같은 PC에서 다시 재서 표의 네 값과 평균 성공 시간이 모두 같음을 확인. 측정·녹화 환경은 이 절 끝에 있다.

| 시드 0~99 | `v3_ft_policy_final` | `v3_ft_policy_best` |
|---|---|---|
| 기본 (공식 시작 조건) | **100/100**, 평균 성공 시간 5.5 s | 97/100 |
| 처짐 0.10 + 지연 1 step | **95/100** | 95/100 |

결과 영상 (시드 0~9, `v3_ft_policy_final`, 실시간 1배속)

| 기본 (공식 시작 조건) · 10/10 | 처짐 0.10 + 지연 1 step · 10/10 |
|---|---|
| ![기본 조건 영상](media/sim_v3_ft_seed0-9.gif) | ![처짐·지연 영상](media/sim_v3_ft_sag010_delay1_seed0-9.gif) |
| 성공 시간 4.70~7.10 s | 성공 시간 5.00~7.85 s, 시드 1·2·4·6은 놓는 도중 잠깐 목표 밖으로 나갔다 다시 들어옴 |

시뮬레이션 영상은 2-2절 `record_video` 명령으로 만든 `outputs/` 결과(mp4)를 GIF로 바꿔 `media/`에 둔 것이다(`outputs/`는 저장소에 올리지 않는다).

**측정·녹화 환경** (위 표의 100/100·95/100·97/100과 영상 두 개의 10/10)

| 항목 | 값 |
|---|---|
| CPU | AMD Ryzen 5 3600 (6코어 12스레드, torch CPU 경로 AVX2) |
| 메모리 | WSL2에 할당된 11 GiB |
| GPU | NVIDIA GeForce GTX 1050 Ti (드라이버 566.14). torch가 CPU 빌드라 정책과 물리 계산에는 쓰지 않는다 |
| OS | Windows + WSL2 (커널 6.18.58.1), Ubuntu 22.04.5 LTS |
| Python·패키지 | Python 3.11.18, torch 2.9.1+cpu, mujoco 3.11.0, numpy 1.26.4, stable-baselines3 2.9.2, gymnasium 1.3.0, opencv-python 4.11.0.86 |
| 실행 | 평가는 2-2절 명령 그대로(`OMP_NUM_THREADS=1`, `--jobs 8`), 영상은 `MUJOCO_GL=egl` |

**PC에 따라 달라질 수 있는 시드**

같은 PC에서는 몇 번을 돌려도 위 숫자와 영상이 그대로 나온다. 하지만 CPU·OS·라이브러리 빌드가 다르면 부동소수점 반올림이 마지막 자리에서 달라질 수 있다. 큐브를 놓는 순간이 아슬아슬한 몇몇 시드는 그 차이만으로 결과가 바뀐다. 실제로 GPU가 없는 다른 PC에서는 기본 조건 시드 8이 실패했다. GPU 유무 자체는 원인이 아니다. 정책은 항상 CPU에서 실행되고, 이 PC에서 torch 스레드 수를 1·2·4·6·12로 바꿔도 시드 8의 결과는 같았다.

이 차이의 크기를 가늠하려고, 기본 조건에서 매 step 관측에 표준편차 1e-6의 가우스 섭동을 넣는 미세 섭동 시험을 했다(2026-12-20, 위 환경, 2-2절 `pick_place.robustness` 명령). 시드 0~99를 시드마다 섭동 난수(1000~1009)를 바꿔 10회씩 돌린 결과다. 섭동 난수가 고정돼 있어 같은 PC에서는 같은 숫자가 나온다.

| 미세 섭동 시험 (기본 조건, 시드 0~99 × 10회) | 결과 |
|---|---|
| 전체 | **989/1000** |
| 실패가 나온 시드 | 8 (6/10), 60 (7/10), 17·25·44·65 (각 9/10) |
| 나머지 94개 시드 | 10/10 |

시드 8이 실패할 때는 큐브를 목표 위로 옮기기(2.25 s)까지는 성공 회차와 같다. 그 뒤 내려놓는 도중(2.6~2.8 s) 큐브가 그리퍼 안에서 +y로 약 25 mm 미끄러져 목표 밖에 떨어진다. 이후 다시 밀어 넣다가 큐브가 더 밀려나 30 s 시간 초과로 끝난다. 4장 **알려진 한계**의 놓기 약점과 같은 현상이다. 따라서 다른 PC에서는 기본 조건 100개 중 평균 1개 안팎이 실패할 수 있다. 시드 0~9 영상에서도 시드 8이 실패해 9/10이 나와도 정상 범위다.

## 3. 학습하기

### 3-1. v3_ft까지의 학습 과정

`v3_ft`는 두 단계로 만들었다. 두 단계 모두 같은 과제·판정·보상 구조·관측(actor 144, critic 175)·행동(5개)을 쓰는 비대칭 PPO다.

```text
[1단계] 01v2 ppo_s1  ── 처음부터 학습 (무작위 초기화), 접근 기울기 35°
          │             40M step, 12.2시간
          │             시드 0~299: 282/300, 처짐 0.10+지연 1: 266/300
          │
          │  실물 시험 7회 → 그리퍼·팔이 탑 카메라를 가려 검출이 끊김
          │  → 카메라 가림 모델을 실물 기록에 맞춰 다시 만듦 (새 가림 모델에서 ppo_s1은 21/100)
          │  → 접근 기울기 35° → 45° (집는 높이에서 큐브 윗면이 보이는 비율 72% → 100%)
          ▼
[2단계] 01v3 v3_ft   ── ppo_s1의 actor 가중치만 가져와 이어 학습 (--init-actor), critic은 새로 만듦
                        처음 1M step은 actor를 고정하고 critic만 학습, 이어서 함께 학습
                        20M step, 1.7시간 → final 채택 (실물 시연 정책)
```

| | 1단계 `ppo_s1` | 2단계 `v3_ft` |
|---|---|---|
| 코드 | `Simulation/01v2_RobotLab_PPO` (커밋 `2da98da`) | `Simulation/01v3_RobotLab_PPO` (커밋 `e00c1f7`) |
| 환경 버전 | `pick_place_01v2` | `pick_place_01v3` |
| 바뀐 환경 | — | 접근 기울기 45°, 카메라 가림 판정(윗면 5×5 격자 80%)·그리퍼 근처 검출 실패·카메라 위치 무작위화 |
| 시작 | 무작위 초기화 | `ppo_s1_policy_final.zip`의 actor, critic 워밍업 1M step |
| 시작 상태 일정 (`--start-progress`) | 0.0 (커리큘럼 처음부터) | 0.3 (공식 시작 비율 약 32%에서 시작) |
| step / 학습률 | 40M / 3e-4 → 5e-5 | 20M / 1e-4 → 3e-5 |
| 병렬 환경 | 11 프로세스 · 33 환경 | 23 프로세스 · 69 환경 |
| seed / 장치 | 1 / cuda | 1 / cuda |
| 걸린 시간 | 12.2시간 | 1.7시간 |
| 고른 정책 | final (24M best보다 300회 평가와 큰 처짐 조건에서 나음) | final (6M best보다 평가 성적이 높음: 기본 99 vs 96, 처짐·지연 94 vs 92 /100, 학습 직후 기록) |
| 기록 | `Model/01v2_RobotLab_PPO/results/ppo_s1/` | `Model/01v3_RobotLab_PPO/results/v3_ft/` |

두 단계 사이의 분석(실물 가림 원인, 기울기 선택 근거)은 [01v3 README](Simulation/01v3_RobotLab_PPO/README.md)의 "왜 45°인가"와 "카메라 가림 모델" 절에 있다. 각 폴더의 코드는 그 단계를 학습한 시점 그대로다. 원본 저장소에서는 이후 두 폴더 모두 더 바뀌었다(01v2에는 새 가림 모델, 01v3에는 채택하지 않은 놓기·다시 집기 보상). 그래서 이 코드로 같은 명령을 실행하면 같은 설정으로 다시 학습된다. 다만 GPU 연산과 병렬 환경 순서 때문에 가중치까지 똑같지는 않다.

### 3-2. 실행

2-1절 설치를 각 폴더에서 한 번씩 해 `.venv`를 만든다(두 폴더의 `requirements.txt`는 같다). 학습 결과는 그 폴더의 `outputs/<run-name>/`에 생긴다(`policy_best.zip`·`policy_final.zip` = 배포용 actor, `ppo_*.zip` = 이어 학습용, `progress.csv`, `validation.csv`, `config_used.yaml`, `reward_used.py`, tensorboard).

```bash
# ── 1단계: 01v2 ppo_s1 (처음부터) ─────────────────────────────
cd Simulation/01v2_RobotLab_PPO && source .venv/bin/activate                  # 최상위 폴더에서
env -u PYTHONPATH python -m pytest -q                                          # 49 passed
python -m pick_place.train --run-name ppo_s1 --device cuda                     # 40M step (config 기본값), 약 12시간
python -m pick_place.evaluate --run ppo_s1 --model final --seeds 0-299 --jobs 8
#   저장된 ppo_s1 확인: --policy ../../Model/01v2_RobotLab_PPO/policies/ppo_s1_policy_final.zip
#   → 시드 0~99 93/100, 0~299 282/300 (이 폴더에서 다시 잰 값, 학습 당시 기록과 같음)

# ── 2단계: 01v3 v3_ft (1단계 actor에서 이어) ─────────────────
cd ../01v3_RobotLab_PPO && source .venv/bin/activate                         # 1단계에 이어서 (새 터미널이면 최상위에서 cd Simulation/01v3_RobotLab_PPO)
INIT=../../Model/01v2_RobotLab_PPO/policies/ppo_s1_policy_final.zip    # 1단계를 새로 했다면 ../01v2_RobotLab_PPO/outputs/ppo_s1/policy_final.zip
python -m pick_place.train --run-name v3_ft --init-actor $INIT \
    --start-progress 0.3 --steps 20000000 --learning-rate 0.0001 0.00003 --device cuda   # 약 1.7시간 (RTX 5070·24스레드)
python -m pick_place.evaluate --run v3_ft --model final --seeds 0-99 --jobs 8
python -m pick_place.evaluate --run v3_ft --model final --seeds 0-99 --jobs 8 --sag 0.10 --delay 1

# ── 선택: 채택 모델에서 더 학습 ──────────────────────────────
python -m pick_place.train --run-name v3_ft_more --init ../../Model/01v3_RobotLab_PPO/policies/v3_ft_ppo_final.zip \
    --start-progress 0.6 --steps 10000000 --learning-rate 0.0001 0.00003 --device cuda

# ── 동작 확인만: 작은 PC에서 각 3~4분 ───────────────────────
#   01v2: python -m pick_place.train --run-name smoke --steps 30000 --workers 4 --n-envs 12 --validation-interval 20000 --device cpu
#   01v3: python -m pick_place.train --run-name smoke --init-actor $INIT --start-progress 0.3 --steps 40000 \
#             --workers 4 --n-envs 12 --critic-warmup 15000 --validation-interval 30000 --learning-rate 0.0001 0.00003 --device cpu
```

- 학습 기본값은 1단계 config가 11 프로세스·33 환경, 2단계 config가 23 프로세스·69 환경(메모리 약 12 GB)이다. 작은 PC에서는 `--workers`, `--n-envs`를 줄인다. `batch_size`가 `n_steps × n_envs`의 약수가 아니면 경고만 나고 학습은 진행된다.
- 1단계 진행 줄에서는 끝 단계(`retreat`, `release`, `place`)부터 성공률이 오르고, 앞 단계(`grasp`, `full`)가 뒤따라 오른다. 2단계는 `carry`, `grasp`, `full`이 처음 3~5M step 안에 0보다 올라와야 한다.
- 검증 성공률은 1단계 마지막 4M step에서 공식 조건 85~97.5%, 2단계 20M step 근처에서 공식 조건 95~97.5%, 실물 수준 조건 95~100%였다.
- 두 단계 사이에는 환경 버전이 달라 `--init`(전체 PPO 모델)은 쓰지 못한다. `--init-actor`는 관측·행동 형식이 같은 01v2 actor를 받도록 만들어져 있고, 01v2 정책을 01v3 실행(`--policy`)에 그대로 넣으면 거부한다.

## 4. 방법 요약

자세한 설계와 근거는 [Simulation/01v3_RobotLab_PPO/README.md](Simulation/01v3_RobotLab_PPO/README.md)에 있다.

| 항목 | 내용 |
|---|---|
| 과제 | 큐브 중심 x 0.270~0.330 m, y −0.060~+0.060 m, yaw 임의 → 목표 (0.390, 0.000) 중심 한 변 50 mm. 들어서 옮기고(목표 위 밑면 15 mm 이상), 놓은 뒤 2초 유지하면 성공. 제한 30 s |
| 행동 (20 Hz) | 손끝 XYZ 이동(최대 8·8·6 mm/step), 손목 회전, 그리퍼 개폐의 5개 값. IK가 손끝 목표를 관절 목표로 바꾸고, 접근 기울기는 45°로 고정 |
| actor 관측 | 실물에서도 얻는 값 36개(관절각·추종 오차, 손끝 위치, 그리퍼 개폐·부하, 카메라로 본 큐브 위치·yaw, 목표까지 거리, 검출 경과 시간, 파지 추정, 직전 행동) × 최근 4주기 = 144 |
| critic 관측 | actor 관측 + 시뮬레이션 실제 상태 31개 (학습에만 사용하는 비대칭 구조) |
| 보상 | 단계 값 0~13 (접근·정렬 → 파지·들기·운반 → 내리기 → 놓기·정지 → 2초 유지 → 성공) + 작업면 누름·낮은 끌기·행동 변화 벌점 |
| 실물 차이 대비 | 카메라 지연·잡음·보정 오차·가림(광선 판정), 서보 처짐, 명령 지연 0~2 step, 관절 영점 오차, 질량·마찰·서보 이득 무작위화 |
| 학습 | 시작 상태 커리큘럼(놓기 직전 → 운반 → 파지 → 공식 시작). 1단계 01v2를 처음부터 40M step, 2단계 01v3를 그 actor에서 20M step ([3-1절](#3-1-v3_ft까지의-학습-과정)) |

### 실물 결과 (2026-12-18, `v3_ft_policy_final`)

| 기록 | 회차 | 성공 | 실패 |
|---|---|---|---|
| `field_logs/trial_v3ft_221411` (수동 실행) | 7 | 4 | 시간 초과 3 (놓을 때 큐브를 경계 밖 1.5 mm로 밀기 2, 놓은 직후 튕김 1). 파지는 7회 모두 2~5 s 안에 성공 |
| `field_logs/session_20261218_22*`, `_231621` (`field_run.sh`) | 14 | 9 | 시간 초과 4, 큐브 검출 5 s 끊김으로 정지 1 |

`session_20261218_223822`는 팔을 움직이지 않은 미리보기(`--dry-run`) 회차라 위 표에서 뺐다. 회차별 요약은 각 세션의 `summary.txt`, 전체 기록은 `node.log`와 `bag/`(ros2 bag)에 있다.

실물 시연 영상 (`v3_ft_policy_final`, 약 9초, 실시간 1배속)

![실물 시연 영상](media/real_v3_ft.gif)

**알려진 한계** · 실물 실패는 모두 놓는 단계에서 났다. 시뮬레이션에서 놓는 순간 손이 아래·앞으로 움직이는 습관이 있고, 실물 큐브가 시뮬레이션보다 잘 미끄러져 경계 근처에서 밀려 나갔다. 놓기 벌점과 마찰·지연 무작위화를 바꾼 후속 학습(`v3_release`, `v3_regrasp`)은 시뮬레이션 점수는 비슷했지만 실물에서 더 나빠(2/6, 0/4) 채택하지 않았다.

## 5. 실물 시연 (Jetson · field_run.sh)

설치가 끝난 Jetson에서는 `field_run.sh` 하나로 카메라·팔 드라이버·정책·기록을 모두 켜고 회차를 진행한다(5-1). 처음 설치하거나 장비가 바뀌었으면 5-2~5-5를 먼저 한다. 카메라·드라이버·정책을 터미널별로 따로 켜서 점검하려면 [ONESHOT.md](ONESHOT.md)를 따른다. 팔과 카메라를 켜기 전에 비상정지 수단과 주변 공간을 확인한다.

### 5-1. field_run.sh로 시연

```bash
cd ~/SO101_PickPlace_RL
./field_run.sh --dry-run    # 먼저 미리보기: 정책이 관절 목표만 계산하고 팔은 움직이지 않는다
./field_run.sh              # 실물 실행
```

스크립트가 카메라(`cube_vision`) → 팔 드라이버(`pick_place.arm_driver_load`, 그리퍼 부하 포함) → 정책 노드(`pick_place.ros_node`, `v3_ft_policy_final.zip`) → rosbag 기록 순서로 켜고, 큐브 검출과 `/joint_states`를 확인한 뒤 메뉴를 띄운다. 이미 켜져 있는 카메라·드라이버는 그대로 쓴다.

| 키 | 동작 |
|---|---|
| `r` | 준비 자세로 이동 (그리퍼 열림) |
| Enter | 회차 시작 (토크가 꺼져 있으면 먼저 켤지 묻는다) |
| `s` | 회차 정지 |
| `t` / `o` | 토크 켜기 / 끄기 (끄기 전에 팔을 받친다) |
| `q` | 종료: 정지 → 토크 해제 확인 → 기록 저장 |

드라이버는 토크를 끈 채 시작하고, 켜고 끌 때 토크가 풀리므로 팔을 받친다. 위험하면 장비의 비상정지부터 누른다. 기록은 `field_logs/session_<시각>/`(camera.log, driver.log, node.log, bag/, summary.txt)에 남는다. `--no-bag`이면 bag을 남기지 않는다. 다른 로봇과 ROS 도메인이 겹치면 `export ROBOTLAB_DOMAIN_ID=14`처럼 지정한다(기본 13).

### 5-2. 공용 Python 환경 (처음 한 번)

Jetson에 ROS 2(`~/ros2_base/install/setup.bash` 또는 `~/ros_base/install/setup.bash`, 다른 위치면 `export ROS_SETUP=...`), `colcon`, `cv_bridge`, 카메라용 OpenCV·GStreamer, CUDA 지원 NVIDIA torch 2.4가 있어야 한다. 이 폴더를 Jetson 홈에 `~/SO101_PickPlace_RL`로 복사한다.

```bash
source ~/SO101_PickPlace_RL/field_setup.bash base &&
python3 -m venv --system-site-packages .venv &&
source ~/SO101_PickPlace_RL/field_setup.bash python &&
python -c 'from importlib.metadata import version; print(*(f"{p}==={version(p)}" for p in ("torch","torchvision")), sep="\n")' > .venv/torch-constraint.txt &&
python -m pip install -c .venv/torch-constraint.txt -r requirements-robot-jetson.txt &&
(python -c 'import vassar_feetech_servo_sdk' || python -m pip install vassar-feetech-servo-sdk)
```

torchvision·Ultralytics가 없으면 [비전 설치 안내 1.1절](yolo/docs/vision_training.md)대로 설치한다. 확인:

```bash
source ~/SO101_PickPlace_RL/field_setup.bash python &&
python -c 'import rclpy, cv_bridge, cv2, torch, torchvision, ultralytics, mujoco, stable_baselines3, vassar_feetech_servo_sdk; print(torch.cuda.is_available())'
```

### 5-3. 비전 패키지 빌드

```bash
source ~/SO101_PickPlace_RL/field_setup.bash base && cd yolo &&
colcon build --base-paths yolo_vision cube_vision --symlink-install --packages-select yolo_vision cube_vision &&
source install/local_setup.bash && ros2 pkg prefix cube_vision
```

### 5-4. 팔 드라이버 빌드

```bash
source ~/SO101_PickPlace_RL/field_setup.bash base && cd driver &&
colcon build --base-paths so101_driver --symlink-install --packages-select so101_driver &&
source install/local_setup.bash && ros2 pkg prefix so101_driver
```

직렬 포트·속도 제한·관절 범위는 `driver/so101_driver/config/joints.yaml`에 있다. 설치 전체 확인은 `source ~/SO101_PickPlace_RL/field_setup.bash check`.

### 5-5. 카메라 보정과 관절 영점 (장비가 바뀌었을 때)

`yolo/cube_vision/config/top_camera_calibration.yaml`은 2026-12-18 시연 장비 기준이다. 카메라나 작업판 위치가 다르면 Jetson 데스크톱 터미널에서 다시 보정한다. 안내되는 작업판 칸 꼭짓점 9곳에 큐브 중심을 맞추고 Space를 누르며, RMS가 3 mm를 넘으면 저장하지 않는다.

```bash
source ~/SO101_PickPlace_RL/field_setup.bash yolo && python cube_calibrate.py           # 새 보정
source ~/SO101_PickPlace_RL/field_setup.bash yolo && python cube_calibrate.py --check   # 실측 위치 확인 (빨간 점 ≈ base x 0.270, y 0)
```

관절 부호·영점과 그리퍼 부하 배율은 `Simulation/01v3_RobotLab_PPO/robot_params.yaml`에 있으며, 시연 팔에서 측정한 값이다. 다른 팔이면 이 값을 다시 맞춰야 한다. 관절 부호와 그리퍼 부하는 점검 노드 `joint_check`로 확인하고, 관절 영점은 고정 jaw 끝을 작업판 칸 꼭짓점에 대는 `zero_calibrate`로 맞춘다(순서는 [ONESHOT.md 3절](ONESHOT.md)).

```bash
source ~/SO101_PickPlace_RL/field_setup.bash 01v3 && python -m pick_place.joint_check --ros-args --params-file robot_params.yaml   # 부호·부하 점검 (구독만)
source ~/SO101_PickPlace_RL/field_setup.bash 01v3 && python -m pick_place.zero_calibrate --ros-args --params-file robot_params.yaml -p verify:=true   # 확인만
source ~/SO101_PickPlace_RL/field_setup.bash 01v3 && python -m pick_place.zero_calibrate --ros-args --params-file robot_params.yaml -p params_file:="$PWD/robot_params.yaml"   # 보정·저장
```

## 6. 출처

- 장면: SO-101 부품 STL과 작업대(PhysicAI ARM Lite) 메시로 MuJoCo 장면 구성 (`Simulation/01v3_RobotLab_PPO/models/`)
- 보상 구조: ManiSkill3 StackCube·PlaceSphere의 단계형 dense reward, Isaac Lab Lift의 거리 커널과 행동·관절 속도 벌점, robosuite PickPlace의 단계 순서를 참고해 환경에 맞게 작성
- 학습: Stable-Baselines3 PPO, 검출: Ultralytics YOLO11 Pose
 