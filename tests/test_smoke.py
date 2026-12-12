import importlib

import pytest

SUBPACKAGES = [
    "ingestion",
    "extraction",
    "retrieval",
    "classify",
    "risk",
    "agents",
    "guardrails",
    "cost",
    "api",
    "ui",
]


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name: str) -> None:
    importlib.import_module(f"lexguard.{name}")
