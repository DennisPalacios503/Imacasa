from tests.test_api import client  # noqa: F401 -- fixture compartida, registrada por pytest


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def geometric_localizer_by_default(monkeypatch, request):
    """Las pruebas heredadas usan el localizador geométrico; las del entrenado piden la marca `learned`."""
    from pathlib import Path

    from app import localization
    if request.node.get_closest_marker('learned') is None:
        monkeypatch.setattr(localization, 'LOCALIZER_PATH', Path('/nonexistent/localizador_hoja.pt'))
        localization.load_localizer.cache_clear()
    yield
    localization.load_localizer.cache_clear()
