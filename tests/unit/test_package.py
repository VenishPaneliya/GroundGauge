from importlib.metadata import version
from importlib.resources import files

import groundgauge


def test_version_matches_installed_metadata() -> None:
    assert groundgauge.__version__ == version("groundgauge")


def test_package_ships_type_marker() -> None:
    assert files("groundgauge").joinpath("py.typed").is_file()
