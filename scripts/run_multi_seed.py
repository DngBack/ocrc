from __future__ import annotations

import argparse
import copy
import subprocess
import sys
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def main() -> None:
    ap = argparse.ArgumentParser(description="Run train_base + run_stream for multiple seeds with per-seed experiment dirs.")
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--seeds", type=str, required=True, help="Comma-separated seeds, e.g. 0,1,2,3,4")
    ap.add_argument("--skip_train", action="store_true", help="Skip training (reuse existing model dirs if present)")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    base = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    exp_base = str(base.get("experiment_name", "exp"))
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    for seed in seeds:
        cfg = copy.deepcopy(base)
        cfg["seed"] = int(seed)
        cfg["experiment_name"] = f"{exp_base}_seed{seed}"
        tmp = _REPO / "outputs" / "_tmp_configs" / f"{exp_base}_seed{seed}.yaml"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        env = dict(**__import__("os").environ)
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        if not args.skip_train:
            subprocess.check_call([sys.executable, str(_REPO / "scripts" / "train_base.py"), "--config", str(tmp)], cwd=str(_REPO), env=env)
        subprocess.check_call([sys.executable, str(_REPO / "scripts" / "run_stream.py"), "--config", str(tmp), "--method", "all"], cwd=str(_REPO), env=env)
        print(f"Done seed={seed} -> experiment {cfg['experiment_name']}")


if __name__ == "__main__":
    main()
