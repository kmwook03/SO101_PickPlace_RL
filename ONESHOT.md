# ONESHOT · 실물 시연을 터미널별로 직접 실행하기

`field_run.sh`가 한 번에 하는 일(카메라 → 팔 드라이버 → 정책 → 기록 → 회차 메뉴)을 터미널 네 개로 나눠 직접 실행하는 순서다. 평소 시연은 [README 5-1절](README.md#5-1-field_runsh로-시연)의 `./field_run.sh`로 하고, 이 문서는 한 부분만 따로 켜서 점검하거나 문제를 찾을 때 쓴다. 아래 명령은 `field_run.sh`가 실제로 실행하는 명령과 같다.

| 터미널 | 하는 일 | 절 |
|---|---|---|
| A | 탑 카메라 큐브 검출 (`/vision/cube/pose`) | 4 |
| B | 팔 드라이버 (`/joint_states`, `/joint_targets`) | 5 |
| D | 정책 노드 (`pick_place.ros_node`) | 6 |
| C | 점검, 준비 자세, 토크, 회차 시작·정지, 기록 | 7 |

팔과 카메라를 켜기 전에 장비의 비상정지 수단과 주변 공간을 확인한다. 정책 노드의 정지는 물리 비상정지가 아니다.

## 1. 준비 순서

처음 설치하거나 장비가 바뀌었을 때만 한다.

1. 공용 Python 환경 (2-1절)
2. ROS 2 패키지 빌드: 비전, 팔 드라이버 (2-2절)
3. 카메라 보정과 대상 색상 확인, 관절 부호·영점 맞추기 (3절)

설치 전체 확인:

```bash
source ~/SO101_PickPlace_RL/field_setup.bash check
```

## 2. 설치

### 2-1. 공용 Python 환경과 정책 패키지

[README 5-2절](README.md#5-2-공용-python-환경-처음-한-번)을 따른다. Jetson의 NVIDIA torch 2.4를 그대로 두고 `requirements-robot-jetson.txt`를 설치한다. torchvision·Ultralytics는 [비전 설치 안내 1.1절](yolo/docs/vision_training.md)을 따른다.

### 2-2. ROS 2 패키지 빌드

- 비전(`yolo_vision`, `cube_vision`): [README 5-3절](README.md#5-3-비전-패키지-빌드)
- 팔 드라이버(`so101_driver`): [README 5-4절](README.md#5-4-팔-드라이버-빌드)

## 3. 카메라 보정과 대상 색상, 관절 부호·영점

- 작업판 보정: [README 5-5절](README.md#5-5-카메라-보정과-관절-영점-장비가-바뀌었을-때). `yolo/cube_vision/config/top_camera_calibration.yaml`은 2026-12-18 시연 장비 기준이다.
- 대상 색상: `yolo/cube_vision/config/cube_pose.yaml`의 `hsv_ranges`(OpenCV HSV, H 0~179). 다른 색 큐브를 쓰면 `target_class`와 함께 바꾼다. 자세한 설명은 [yolo/README.md](yolo/README.md).
- 관절 부호·영점·그리퍼 부하 배율: `Simulation/01v3_RobotLab_PPO/robot_params.yaml`. 지금 값은 시연 팔에서 잰 것이다. 다른 팔이거나 서보를 다시 조립했으면 3-1, 3-2절로 다시 맞춘다.

### 3-1. 관절 부호 (`joint_signs`)

부호를 영점보다 먼저 맞춘다. 점검 노드 `joint_check`는 `/joint_states`를 구독만 하고(팔을 움직이지 않음), 정책 노드와 같은 파라미터·같은 변환으로 0.5초마다 다음을 출력한다.

- `q_sim`: 실물 관절값을 정책 모델 규약으로 바꾼 값 (q_sim = 부호 × 실물 값 + 영점)
- 정책이 보게 될 grasp point 위치와 jaw 방향, 그리퍼 부하(N·m, 파지 기준 1.0)
- 준비 자세와의 차이, 그리고 모델 관절 범위를 벗어난 관절

터미널 B의 드라이버(5절)를 켠 채 터미널 C에서 실행한다. 확인을 마치면 Ctrl+C.

```bash
source ~/SO101_PickPlace_RL/field_setup.bash 01v3 &&
python -m pick_place.joint_check --ros-args --params-file robot_params.yaml
```

준비 자세에서는 `grasp point x=243 y=0 mm, 작업면 위 67 mm, jaw −3°` 근처가 나와야 한다(영점이 맞을 때). `joint is missing [...]`이 나오면 `/joint_states`의 실제 관절 이름을 `joint_names`에 정책 모델 순서대로 적는다.

토크가 꺼진 팔에서 관절 하나를 + 방향으로 조금 움직이며 `q_sim`의 그 값이 커지는지, grasp point가 아래 표대로 움직이는지 본다. 반대로 움직이면 그 관절의 `joint_signs`를 `-1.0`으로 바꾼다. x는 로봇 앞쪽, y는 로봇 뒤에서 앞을 볼 때 왼쪽이 +다.

| 관절 | 준비 자세에서 +0.1 rad(약 6°) 움직이면 |
|---|---|
| shoulder_pan | 오른쪽(−y)으로 약 20 mm |
| shoulder_lift | 뒤로 약 6 mm, **아래로** 약 17 mm |
| elbow_flex | 뒤로 약 17 mm, **아래로** 약 22 mm |
| wrist_flex | 뒤로 약 12 mm, **아래로** 약 10 mm |
| wrist_roll | jaw 방향 약 +7° (위에서 볼 때 반시계) |
| gripper | 열린다 (0.60 rad = 완전 열림, 닫기 목표 −0.10 rad). `/joint_states`의 그리퍼 값으로 확인 |

표는 01v3 MuJoCo 모델의 준비 자세에서 계산한 grasp point 변화다. `joint_check`에 `모델 관절 범위 밖`이 나오면 부호나 영점이 틀린 것이다.

### 3-2. 관절 영점 (`joint_offsets`): `zero_calibrate`

각도를 사람이 재지 않는다. 고정 jaw 끝을 작업판 칸 꼭짓점(네 칸이 만나는 점, 한 칸 60 mm, 빨간 점 = base_link x 0.270 m)에 대고 Enter만 누르면 도구가 영점을 최소제곱으로 풀어 `robot_params.yaml`에 쓴다. 이 노드는 `/joint_states`를 구독만 하고 팔을 움직이지 않는다.

터미널 B의 드라이버(5절)만 켜 두고 정책 노드는 끈다. 드라이버는 토크를 끈 채 시작하므로 팔을 손으로 움직일 수 있다. 팔을 받친다.

먼저 터미널 C에서 저장된 값이 맞는지 확인한다. 꼭짓점 3곳(가까운 곳·먼 곳·옆)을 차례로 터치해 모두 3 mm 이하면 `ZERO_VERIFY PASS`가 나온다.

```bash
source ~/SO101_PickPlace_RL/field_setup.bash 01v3 &&
python -m pick_place.zero_calibrate --ros-args --params-file robot_params.yaml -p verify:=true
```

`ZERO_VERIFY FAIL`이면 보정 모드로 다시 맞춘다.

```bash
source ~/SO101_PickPlace_RL/field_setup.bash 01v3 &&
python -m pick_place.zero_calibrate --ros-args --params-file robot_params.yaml -p params_file:="$PWD/robot_params.yaml"
```

1. **고정 jaw 끝**(움직이지 않는 쪽 jaw의 끝)을 칸 꼭짓점에 대고 Enter. 그리퍼는 수직에 가깝게 세운다.
2. 도구가 어느 꼭짓점인지 표시한다(`터치 1 기록: 지금 영점으로는 빨간 점 앞으로 1칸 꼭짓점`). 실제와 다르면 `u` + Enter로 지운다. **왼쪽·오른쪽이 반대로 나오면 shoulder_pan 부호가 틀린 것**이다. 이 경우는 오차 값으로 드러나지 않는다.
3. 가까운 곳·먼 곳·좌우로 자세를 바꿔 **6~8곳**을 터치한다(예: 빨간 점, 앞 2칸, 뒤 1칸, 좌우 1~2칸). 4곳부터 매번 결과가 나온다. RMS 2 mm 이하면 좋다. `<- 다시 확인`이 붙은 터치는 `u`로 지우고 다시 댄다. RMS가 계속 크면 shoulder_lift·elbow_flex·wrist_flex 부호를 의심한다(3-1절).
4. **wrist_roll:** 위에서 볼 때 jaw의 평평한 면을 칸 선과 나란히 두고 `r` + Enter.
5. `s` + Enter로 저장한다. `joint_offsets` 줄만 바뀌고 원본은 `robot_params.yaml.bak`으로 남는다. 저장 뒤 표시는 새 영점 기준이므로, jaw 끝을 꼭짓점에 대 보며 `앞 ±1~2 mm, 작업면 위 0 mm` 근처인지 본다.
6. `q` + Enter로 끝낸다. 정책 노드와 `ready_pose.py`도 같은 `robot_params.yaml`을 읽는다.

**그리퍼 영점은 실제 구동 전에 꼭 정한다.** 실물 그리퍼가 시뮬레이션보다 열린 각도에서 큐브에 닿으면 닫기 목표(−0.10 rad)가 접촉보다 너무 조여 STS3215 과부하가 날 수 있다.
- 같은 보정 모드에서, 토크가 꺼진 그리퍼로 25 mm 큐브를 jaw 사이에 끼워 양쪽이 막 닿게 닫고 `g` + Enter. 바로 저장된다(`ZERO_GRIPPER_SAVED`).
- 큐브 접촉 각도가 시뮬레이션 −0.05 rad가 되게 맞춘다. 그래서 닫기 목표가 접촉보다 0.05 rad 더 닫힌다. 계산값이 ±0.6 rad를 넘으면 저장하지 않는다(큐브를 끼우지 않았거나 그리퍼 부호가 틀림).
- 팔 영점을 저장하는 `s`는 그리퍼 영점을 바꾸지 않는다. 그리퍼를 완전히 열었을 때 그리퍼 값이 0.5 rad 이상이어야 정책 노드가 회차를 시작한다.

**그리퍼 부하 배율 (`gripper_load_scale`).** 정책은 그리퍼 서보 부하로 파지를 추정한다(1.0 N·m를 3 step 넘으면 쥠, 0.3 N·m 아래면 놓음). `joint_check`를 켜고 큐브를 쥐었을 때와 빈 그리퍼일 때의 `gripper load`를 비교한다. 쥐었을 때 1.0 N·m를 넘고 빈 그리퍼에서 0.3 N·m보다 작아야 한다. 시연 팔은 `/joint_states` 그리퍼 effort가 각각 +192, −36이었고(2026-12-09), 배율 −0.01에서 `gripper load`는 +1.92, −0.36 N·m가 된다. 다른 팔이면 같은 방법으로 재서 배율을 정한다.

## 4. 터미널 A · 카메라

```bash
source ~/SO101_PickPlace_RL/field_setup.bash vision &&
env -u DISPLAY ros2 launch cube_vision cube_vision.launch.py \
  python_executable:="$(command -v python3)" \
  config_path:="$PWD/yolo_vision/config/vision.yaml" \
  model_path:="$PWD/yolo_vision/models/vision_pose_best.pt" \
  cube_config_path:="$PWD/cube_vision/config/cube_pose.yaml" \
  calibration_path:="$PWD/cube_vision/config/top_camera_calibration.yaml"
```

큐브가 안 보이거나 색상 영역이 없으면 pose를 보내지 않는다. 확인은 7절의 점검 명령으로 한다.

## 5. 터미널 B · 팔 드라이버

팔을 받친 뒤 실행한다. 드라이버는 토크를 끈 채 시작하고, 켜고 끌 때 토크가 풀린다. 기본 `so101_driver arm_driver`와 함께 켜지 않는다.

```bash
source ~/SO101_PickPlace_RL/field_setup.bash 01v3 &&
python -m pick_place.arm_driver_load
```

`arm_driver_load`는 기본 드라이버에 그리퍼 서보 부하(`/joint_states` effort)를 더한 것이다. 정책은 이 부하로 파지를 추정한다.

## 6. 터미널 D · 정책 노드

`field_setup.bash 01v3`이 작업 폴더를 `Simulation/01v3_RobotLab_PPO`로 옮기고 `policy` 변수에 최종 정책 `v3_ft_policy_final.zip`의 경로를 넣는다.

먼저 미리보기로 실행한다. 관절 목표가 `/policy_runner/joint_targets_preview`로만 나가고 팔은 움직이지 않는다.

```bash
source ~/SO101_PickPlace_RL/field_setup.bash 01v3 &&
python -m pick_place.ros_node --ros-args \
  --params-file robot_params.yaml -p policy:="$policy" -p dry_run:=true
```

센서 연결·관절 순서·좌표가 맞는 것을 확인한 뒤 Ctrl+C로 끄고 실제로 실행한다.

```bash
source ~/SO101_PickPlace_RL/field_setup.bash 01v3 &&
python -m pick_place.ros_node --ros-args \
  --params-file robot_params.yaml -p policy:="$policy" -p dry_run:=false
```

## 7. 터미널 C · 점검과 회차 진행

```bash
source ~/SO101_PickPlace_RL/field_setup.bash check
```

점검:

```bash
ros2 topic echo --once /vision/cube/pose        # 큐브 검출 (frame base_link, m)
ros2 topic echo --once /joint_states            # 관절 6개, 그리퍼 effort 포함
ros2 topic echo /policy_runner/status           # idle | running | success | timeout | stopped: <이유>
```

준비 자세(그리퍼 열림). 토크가 켜져 있어야 움직인다.

```bash
source ~/SO101_PickPlace_RL/field_setup.bash 01v3 && python ~/SO101_PickPlace_RL/ready_pose.py
```

토크와 회차:

```bash
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool "{data: true}"    # 토크 켜기 (팔을 받친다)
ros2 topic pub --once /policy_runner/enable std_msgs/msg/Bool "{data: true}"    # 회차 시작
ros2 topic pub --once /policy_runner/enable std_msgs/msg/Bool "{data: false}"   # 회차 정지
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool "{data: false}"   # 토크 끄기 (팔을 받친다)
```

회차 시작 조건은 관절·카메라 메시지가 신선하고, 그리퍼가 열려 있고, 큐브 검출이 있는 것이다. 회차는 인식상 성공(카메라로 본 큐브가 목표 안, 그리퍼 열림, 2초 유지) 또는 30초 시간 초과로 끝나고, 끝나면 마지막 관절 목표를 유지한다.

기록(선택). `field_run.sh`가 남기는 것과 같은 토픽이다.

```bash
ros2 bag record -o ~/SO101_PickPlace_RL/field_logs/session_$(date +%Y%m%d_%H%M%S)/bag \
  /vision/cube/pose /joint_states /joint_targets /policy_runner/status /policy_runner/action /policy_runner/joint_targets_preview
```

## 8. 끝내기

1. 회차 정지 (`/policy_runner/enable false`)
2. 팔을 받치고 토크 끄기 (`/safety/torque_enable false`)
3. 기록, 정책 노드(D), 팔 드라이버(B), 카메라(A) 순서로 Ctrl+C

다른 로봇과 ROS 도메인이 겹치면 모든 터미널에서 `export ROBOTLAB_DOMAIN_ID=14`처럼 정한 뒤 `field_setup.bash`를 불러온다(기본 13).
