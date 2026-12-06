"""Where the repository keeps its inputs."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAN_DIR = ROOT / "stan"
VENDOR = ROOT / "vendor"
CATALOGUE = VENDOR / "pymc-model-catalogue"
CATALOGUE_MODELS = CATALOGUE / "models"
CATALOGUE_DATA = CATALOGUE_MODELS / "data"
BRIDGESTAN = VENDOR / "bridgestan"
RESULTS = ROOT / "results"
