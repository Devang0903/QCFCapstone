import pytest

from macrotones.utils.seed import DEFAULT_SEED, set_global_seed


@pytest.fixture(autouse=True)
def _reset_seed() -> None:
    """Ensure deterministic seeds for every test."""

    set_global_seed(DEFAULT_SEED)
