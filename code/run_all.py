"""Run the whole pipeline in order."""
import runpy, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for step in ["01_build_communes", "02_features", "03_super_learner", "04_robustness",
             "05_interpretation", "06_trend", "07_figures", "08_map"]:
    print(f"\n=== {step} ===")
    runpy.run_path(str(HERE / f"{step}.py"), run_name="__main__")
