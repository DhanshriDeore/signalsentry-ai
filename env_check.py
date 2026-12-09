"""
env_check.py  --  SignalSentry AI, Phase 1: environment verification.

WHAT IT DOES
    Looks at which Python libraries are installed in the interpreter that is
    running this file, and checks that your project folders exist.
    It prints ONE install command containing only what is missing.

WHAT IT DOES NOT DO
    It installs nothing and changes nothing. It is read-only.
"""

import platform
import sys
from importlib import metadata
from pathlib import Path

# (pip package name, what we use it for in SignalSentry AI)
REQUIRED = [
    ("numpy", "fast arrays - signals are stored as arrays"),
    ("pandas", "tables - labels, metadata, features"),
    ("matplotlib", "plotting waveforms and results"),
    ("scipy", "filters, Fourier analysis, statistics"),
    ("scikit-learn", "baseline machine-learning models"),
    ("jupyter", "notebooks"),
    ("ipykernel", "lets VS Code run notebook cells"),
    ("seaborn", "nicer statistical plots"),
    ("statsmodels", "statistical tests, confidence intervals"),
    ("shap", "explainable AI (Week 9)"),
    ("streamlit", "dashboard (Week 11)"),
    ("joblib", "saving trained models"),
    ("imbalanced-learn", "handling unequal class sizes"),
    ("wfdb", "reading PhysioNet signal files"),
]

# Folders and files your project should already have (relative to project root).
EXPECTED_DIRS = [
    "data/raw", "data/processed", "data/simulated",
    "notebooks", "src", "models",
    "results/figures", "results/metrics", "results/reports",
    "dashboard", "research",
]
EXPECTED_FILES = [
    "notebooks/02_numpy_and_pandas.ipynb",
    "src/preprocessing.py", "src/features.py", "src/fusion.py",
    "src/anomaly.py", "src/evaluation.py", "src/visualization.py",
    "dashboard/app.py",
    "research/research_questions.md", "research/literature_review.md",
    "research/experiment_log.md",
    "README.md", "requirements.txt", ".gitignore",
]


def project_root() -> Path:
    """This file lives in SIGNALSENTRY_AI/scripts/, so the root is one level up."""
    return Path(__file__).resolve().parent.parent


def main() -> int:
    print("=" * 66)
    print("SignalSentry AI - environment check")
    print("=" * 66)

    # ---- 1. Which Python is running this? ---------------------------------
    print("\n[1] Python interpreter")
    print(f"    version    : {platform.python_version()}")
    print(f"    location   : {sys.executable}")
    if "signalsentry" in sys.executable.lower():
        print("    -> GOOD: this is your 'signalsentry' Conda environment.")
    else:
        print("    -> WARNING: the path does not contain 'signalsentry'.")
        print("       In VS Code press Ctrl+Shift+P, type 'Python: Select Interpreter',")
        print("       and choose the one named signalsentry.")
    if not platform.python_version().startswith("3.11"):
        print("    -> NOTE: you planned to use Python 3.11; this is different.")

    # ---- 2. Libraries ------------------------------------------------------
    print("\n[2] Libraries")
    missing = []
    for pip_name, purpose in REQUIRED:
        try:
            version = metadata.version(pip_name)
            print(f"    OK       {pip_name:<17} {version:<10} {purpose}")
        except metadata.PackageNotFoundError:
            print(f"    MISSING  {pip_name:<17} {'-':<10} {purpose}")
            missing.append(pip_name)

    # ---- 3. Project folders ------------------------------------------------
    root = project_root()
    print(f"\n[3] Project folders (root = {root})")
    problems = 0
    for d in EXPECTED_DIRS:
        if not (root / d).is_dir():
            print(f"    MISSING folder: {d}")
            problems += 1
    for f in EXPECTED_FILES:
        if not (root / f).is_file():
            print(f"    MISSING file  : {f}")
            problems += 1
    if problems == 0:
        print("    All expected folders and files are present.")

    # ---- 4. Verdict --------------------------------------------------------
    print("\n[4] Verdict")
    if missing:
        print("    Install ONLY the missing libraries with this one command")
        print("    (run it in the VS Code terminal, see the instructions):\n")
        print(f"    python -m pip install {' '.join(missing)}\n")
    else:
        print("    All required libraries are installed.")
    if problems:
        print(f"    {problems} project item(s) missing - create them or tell me.")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
