"""Master orchestrator: runs Blocks B1-B7 in order as subprocesses.

Usage:
    python run_pipeline.py --mode smoke --device auto
    python run_pipeline.py --mode full --device auto

``--mode smoke`` uses 12 storms, 2-epoch training, 4-member / 8-step ensembles and 8
Integrated Gradients steps. With the default config it works in ``outputs/smoke`` and
leaves full results untouched. A failing stage stops the pipeline with its exit code.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"
SMOKE_ROOT = PROJECT_ROOT / "outputs" / "smoke"


def build_stages(smoke: bool, device: str) -> list[tuple[str, str, list[str]]]:
    """``(block, module, extra args)`` for every stage of the pipeline."""
    smk = ["--smoke-test"] if smoke else []
    dev = ["--device", device]
    return [
        ("B1", "src.data.download_data", []),
        ("B1", "src.data.exposure", []),
        ("B2", "src.data.build_dataset", smk + dev),
        ("B3", "src.training.train_unet", smk + dev),
        ("B4", "src.training.train_diffusion", smk + dev + ["--use-physics-loss"]),
        ("B4", "src.training.train_diffusion", smk + dev + ["--no-physics-loss"]),
        ("B5", "src.evaluation.run_uq_counterfactual", smk + dev),
        ("B6", "src.evaluation.run_risk_optimizer", []),
        ("B7", "src.evaluation.xai_attribution", smk + dev),
        ("B7", "src.evaluation.generate_paper_artifacts", []),
    ]


def run_pipeline(mode: str, device: str, config: Path) -> float:
    """Run every stage; return total wall time in seconds. Exits on the first failure."""
    t_all = time.perf_counter()
    if mode == "smoke" and config == DEFAULT_CONFIG:
        # Config paths are relative to the config's folder, so a copy redirects every stage.
        SMOKE_ROOT.mkdir(parents=True, exist_ok=True)
        config = Path(shutil.copy(DEFAULT_CONFIG, SMOKE_ROOT / "config.yaml"))
    stages = build_stages(mode == "smoke", device)
    for i, (block, module, extra) in enumerate(stages, start=1):
        cmd = [sys.executable, "-m", module, "--config", str(config), *extra]
        print(f"[{i}/{len(stages)}] {block} {module} {' '.join(extra)}", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=PROJECT_ROOT)
        if proc.returncode != 0:
            print(f"Stage {module} failed with exit code {proc.returncode}", flush=True)
            sys.exit(proc.returncode)
        print(f"      done in {time.perf_counter() - t0:.1f} s", flush=True)
    total = time.perf_counter() - t_all
    print(f"Pipeline ({mode}) finished in {total / 60:.2f} min", flush=True)
    return total


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Run the full GeoAI digital-twin pipeline (B1-B7).")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    run_pipeline(args.mode, args.device, args.config.resolve())


if __name__ == "__main__":
    main()
