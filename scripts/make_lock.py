# Run from the repository root:  python scripts/make_lock.py
"""Write requirements-lock.txt: the exact installed versions of FairCKD's packages and all their dependencies."""
import re
from importlib.metadata import PackageNotFoundError, distribution

from packaging.requirements import Requirement

TOP = ["numpy", "pandas", "scikit-learn", "xgboost", "fairlearn", "shap", "matplotlib", "seaborn", "plotly", "streamlit",
       "reportlab", "pillow", "openpyxl", "joblib", "pytest", "scipy", "optuna", "fastapi", "uvicorn", "sqlalchemy",
       "httpx", "nbformat", "nbclient", "ipykernel", "imbalanced-learn", "requests", "packaging"]

if __name__ == "__main__":
    seen, stack = {}, list(TOP)
    while stack:
        n = stack.pop()
        k = re.sub(r"[-_.]+", "-", n).lower()
        if k in seen:
            continue
        try:
            d = distribution(n)
        except PackageNotFoundError:
            continue
        seen[k] = (d.metadata["Name"], d.version)
        for r in d.requires or []:
            req = Requirement(r)
            if req.marker and not req.marker.evaluate({"extra": ""}):
                continue
            stack.append(req.name)
    lines = ["# Exact versions tested on the development laptop (Python 3.13, Windows 64-bit).",
             "# Used by setup_new_laptop.bat so saved .joblib models load identically on another laptop.",
             "# Regenerate: python scripts/make_lock.py"] + \
            [f"{a}=={v}" for a, v in sorted(seen.values(), key=lambda x: x[0].lower())]
    open("requirements-lock.txt", "w").write("\n".join(lines) + "\n")
    print(len(seen), "packages")
