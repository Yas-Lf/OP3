"""Run OP3 studies from the repository root while retaining checkpoint module names."""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GROUPS = ("environment", "experiments/v1", "experiments/v2", "experiments/expert", "experiments/forecasting",
          "experiments/dynamics", "experiments/controls")


def source(name):
    """Resolve a source snapshot entry using its historical filename."""
    for directory in ("", *GROUPS):
        path = ROOT / directory / name
        if path.is_file():
            return path
    raise FileNotFoundError(name)


def configure():
    for directory in GROUPS:
        path = str(ROOT / directory)
        if path not in sys.path:
            sys.path.insert(0, path)


def main():
    commands = {
        "environment": ["op3_baseline"],
        "experiments/v1": ["train", "compare", "phase1", "phase1_charts", "phase2"],
        "experiments/v2": ["train_v2", "preliminary", "hedge_replay", "hold_experiment",
                           "hold_report", "hold_sampling", "long_e5", "long_e5_report",
                           "resume_e5", "lower_lambda", "lower_lambda_report"],
        "experiments/forecasting": ["profit_periods", "forecast_features", "forecast_train", "forecast_replay",
                                    "forecast_finance", "forecast_audit", "forecast_report"],
        "experiments/controls": ["control_study", "execution_stress", "control_report"],
        "experiments/dynamics": ["switch_replay", "market_dynamics"],
        "experiments/expert": ["benchmark_v3", "forecast_oracle", "v4_ablation"],
    }
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: python op3.py COMMAND [arguments]")
        for group in GROUPS:
            print(group, " ".join(commands[group]))
        return
    command = sys.argv.pop(1)
    if not any(command in names for names in commands.values()):
        raise SystemExit("Unknown command. Run python op3.py --help")
    configure()
    runpy.run_module(command, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
