"""Smoke tests that the runtime dependencies import correctly in this environment."""

from __future__ import annotations

import importlib


def test_core_scientific_stack_imports() -> None:
    for module_name in ("numpy", "scipy", "matplotlib", "brian2"):
        module = importlib.import_module(module_name)
        assert getattr(module, "__version__", ""), f"{module_name} has no __version__"


def test_src_modules_import_without_side_effects() -> None:
    for module_name in (
        "src",
        "src.config",
        "src.network",
        "src.lesion",
        "src.plasticity",
        "src.metrics",
        "src.plotting",
    ):
        importlib.import_module(module_name)
