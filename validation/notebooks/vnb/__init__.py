"""Shared code for the validation notebooks (see validation/notebooks/PROTOCOL.md)."""
from . import core  # noqa: F401
from . import script  # noqa: F401
from . import runplan, runqueue  # noqa: F401
from .core import collect, read_input, root, run_records, save_executed_notebook, write_inputs  # noqa: F401

STUDIES = {"S02": "s02", "W04": "w04", "W04C": "w04c", "C02": "c02", "C03": "c03", "R01": "r01", "S08": "s08", "S09": "s09", "R05": "r05", "S05": "s05", "S03W": "s03w", "N01": "n01", "S19": "s19", "N08": "n08", "C01": "c01"}


def study(name):
    """The module of one study (for example study('S02'))."""
    import importlib
    return importlib.import_module(f".{STUDIES[name]}", __name__)
