"""미세 섭동 시험: PC마다 다른 부동소수점 반올림에 결과가 얼마나 흔들리는지 잰다.

    python -m pick_place.robustness --policy path/to/policy.zip --seeds 0-99 --trials 10 --jobs 8
    python -m pick_place.robustness --policy ... --seeds 8 --trials 20          # 한 시드만 자세히

같은 PC에서는 평가가 항상 같은 결과를 낸다. 하지만 CPU·OS·라이브러리 빌드가 다르면 계산 결과가
마지막 자리에서 달라지고, 놓는 순간이 아슬아슬한 시드는 그 차이만으로 성공·실패가 바뀐다.
이 시험은 매 step 정책 관측에 표준편차 --noise(기본 1e-6)의 가우스 섭동을 넣어 그런 차이를 흉내 낸다.
회차 k(0부터)의 섭동 난수 시드는 --noise-seed + k라서, 같은 옵션이면 결과가 그대로 재현된다.

결과: robustness_episodes.csv (시드·회차·섭동 시드·성공 여부·종료 원인·시간),
      robustness_summary.json (전체 성공 수, 시드별 성공 수, 실패가 나온 시드)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Optional

import numpy as np

from . import ENVIRONMENT_VERSION
from .env import PickPlaceEnv
from .evaluate import Policy, model_policy, outputs_directory, run_episode, seeds_from_args

_worker: dict = {}


def noisy_policy(policy: Policy, noise_std: float, noise_seed: int) -> Policy:
    """관측에 N(0, noise_std) 섭동을 더해 policy에 넘긴다. noise_std가 0이면 policy 그대로다."""
    if noise_std <= 0:
        return policy
    rng = np.random.default_rng(noise_seed)

    def act(observation: np.ndarray) -> np.ndarray:
        noise = rng.normal(0.0, noise_std, observation.shape).astype(observation.dtype)
        return policy(observation + noise)
    return act


def _init_worker(policy_path: str, dynamics: dict) -> None:
    import torch

    from .policy import load_actor
    torch.set_num_threads(1)
    env = PickPlaceEnv()
    env.set_fixed_dynamics(**dynamics)
    _worker.update(env=env, policy=model_policy(load_actor(policy_path)))


def _run_trial(job: tuple[int, int, float, int]) -> dict:
    seed, trial, noise_std, noise_seed = job
    act = noisy_policy(_worker["policy"], noise_std, noise_seed)
    row = run_episode(_worker["env"], act, seed)
    return {"seed": seed, "trial": trial, "noise_seed": noise_seed,
            "success": row["success"], "termination_reason": row["termination_reason"],
            "stage_reached": row["stage_reached"], "sim_time_s": row["sim_time_s"],
            "final_goal_overrun_mm": row["final_goal_overrun_mm"],
            "final_cube_x_m": row["final_cube_x_m"], "final_cube_y_m": row["final_cube_y_m"]}


def run(policy_path: str | Path, seeds: list[int], trials: int, noise_std: float,
        noise_seed: int = 1000, dynamics: Optional[dict] = None, jobs: int = 1) -> tuple[dict, list[dict]]:
    """시드마다 trials회 섭동 회차를 돌려 (요약, 회차별 행)을 돌려준다."""
    dynamics = dynamics or {}
    tasks = [(seed, k + 1, noise_std, noise_seed + k) for seed in seeds for k in range(trials)]
    jobs = max(1, min(int(jobs), len(tasks)))
    if jobs == 1:
        _init_worker(str(policy_path), dynamics)
        try:
            rows = [_run_trial(task) for task in tasks]
        finally:
            _worker.pop("env").close()
    else:
        from .vec_env import shared_context
        with shared_context().Pool(jobs, initializer=_init_worker, initargs=(str(policy_path), dynamics)) as pool:
            rows = pool.map(_run_trial, tasks, chunksize=max(1, len(tasks) // (4 * jobs)))
    return summarize(rows, trials, noise_std, noise_seed, dynamics, policy_path), rows


def summarize(rows: list[dict], trials: int, noise_std: float, noise_seed: int,
              dynamics: dict, policy_path: str | Path) -> dict:
    per_seed: dict[int, int] = {}
    for row in rows:
        per_seed[row["seed"]] = per_seed.get(row["seed"], 0) + int(row["success"])
    successes = sum(per_seed.values())
    return {
        "policy": str(policy_path),
        "episodes": len(rows),
        "successes": successes,
        "success_rate": successes / max(1, len(rows)),
        "trials_per_seed": trials,
        "noise_std": noise_std,
        "noise_seeds": [noise_seed, noise_seed + trials - 1],
        "dynamics": dynamics,
        "fragile_seeds": {str(seed): f"{count}/{trials}"
                          for seed, count in sorted(per_seed.items(), key=lambda item: (item[1], item[0]))
                          if count < trials},
        "reasons": {r: sum(row["termination_reason"] == r for row in rows)
                    for r in sorted({row["termination_reason"] for row in rows})},
        "environment_version": ENVIRONMENT_VERSION,
    }


def write_results(summary: dict, rows: list[dict], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "robustness_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (directory / "robustness_episodes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", required=True, help="배포용 policy_*.zip")
    parser.add_argument("--seeds", default="0-99", help="e.g. 0-99 or 8,60")
    parser.add_argument("--trials", type=int, default=10, help="시드마다 섭동 회차 수")
    parser.add_argument("--noise", type=float, default=1e-6, help="관측 섭동 표준편차")
    parser.add_argument("--noise-seed", type=int, default=1000, help="회차 k의 섭동 난수 시드 = 이 값 + k")
    parser.add_argument("--sag", type=float, default=0.0, help="서보 처짐 rad/N·m (evaluate와 같음)")
    parser.add_argument("--delay", type=int, default=0, help="명령 지연 step (50 ms씩)")
    parser.add_argument("--jobs", type=int, default=1, help="병렬 프로세스 수")
    parser.add_argument("--output-dir", type=Path, default=None, help="기본 outputs/robustness")
    args = parser.parse_args()

    path = Path(args.policy).expanduser().resolve()
    dynamics = {k: v for k, v in {"sag_rad_per_nm": args.sag, "command_delay_steps": args.delay}.items() if v}
    seeds = seeds_from_args(args.seeds)
    print(f"Policy: {path}\n{len(seeds)} seeds × {args.trials} trials, noise {args.noise:g}, dynamics {dynamics or 'nominal'}")
    summary, rows = run(path, seeds, args.trials, args.noise, args.noise_seed, dynamics, args.jobs)

    for seed, result in summary["fragile_seeds"].items():
        failures = [r for r in rows if r["seed"] == int(seed) and not r["success"]]
        reasons = ", ".join(sorted({r["termination_reason"] for r in failures}))
        print(f"seed {int(seed):5d}: success {result}  ({reasons})")
    print(f"other seeds: {len(seeds) - len(summary['fragile_seeds'])}/{len(seeds)} all {args.trials}/{args.trials}")
    print(f"success {summary['successes']}/{summary['episodes']} ({100 * summary['success_rate']:.1f}%)")
    out = args.output_dir or outputs_directory() / "robustness"
    write_results(summary, rows, out)
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
