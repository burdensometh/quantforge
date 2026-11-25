
"""Exercise the installed CLI and the original v1 writers."""
from pathlib import Path
import subprocess
import sys


def main() -> None:
    destination = Path(sys.argv[1] if len(sys.argv) > 1 else "out/demo").resolve()
    destination.mkdir(parents=True, exist_ok=True)
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    graph = fixtures / "branch.json"
    calibration = destination / "calibration.qf"
    model = destination / "model.qf"
    report = destination / "report.qf"
    execution = destination / "execution.qf"
    evaluation = fixtures / "evaluation.jsonl"
    stages = (
        ("calibrate", graph, fixtures / "calibration.jsonl", "-o", calibration),
        ("compile", graph, calibration, "-o", model),
        ("run", model, evaluation, "-o", execution),
        ("compare", graph, model, evaluation, "--calibration", calibration, "-o", report),
        ("audit-integer", model, evaluation),
        ("check-chain", graph, model, "--calibration", calibration, "--execution", execution,
         "--report", report, "--recompile"),
        ("inspect", "model", model),
    )
    for command in stages:
        print(f"$ quantforge {' '.join(map(str, command))}", flush=True)
        subprocess.run([sys.executable, "-m", "quantforge", *map(str, command)], check=True)


if __name__ == "__main__":
    main()
