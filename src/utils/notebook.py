"""
notebook.py: shared environment bootstrap for the analysis notebooks.

Every notebook's first code cell reduces to:

    from src.utils.notebook import setup_notebook
    cfg = setup_notebook()

which anchors the working directory at the project root, applies the project
plotting style, silences known-noisy FutureWarnings, and wires up LaTeX
rendering when LATEX_BIN_DIR is set (see .env.example).
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

from src.config import AppConfig, load_config
from src.utils.plotting import apply_style


def setup_notebook() -> AppConfig:
    """Anchor cwd at the project root, apply styling, and load the config."""
    warnings.filterwarnings("ignore", category=FutureWarning, module="mlflow")
    warnings.filterwarnings("ignore", category=FutureWarning, module="shap")

    project_root = next(
        p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists()
    )
    os.chdir(project_root)

    latex_bin_dir = os.environ.get("LATEX_BIN_DIR")
    if latex_bin_dir:
        os.environ["PATH"] = latex_bin_dir + ":" + os.environ["PATH"]

    apply_style()
    return load_config()
