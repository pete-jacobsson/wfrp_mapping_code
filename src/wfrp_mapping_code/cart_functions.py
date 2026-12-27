"""Cartographic functions for the WFRP physical geography mapping pipeline."""


### IMPORTS
from pathlib import Path
from typing import Any

from pyproj import CRS
from pyproj.exceptions import CRSError


def test_crs(crs: Any) -> bool:
    """Test if a CRS is valid."""
    try:
        CRS.from_user_input(crs)
        return True
    except CRSError:
        return False


def load_crs(crs_file_path: str | Path) -> CRS:
    """Read a CRS from a file."""
    crs_wkt = Path(crs_file_path).read_text(encoding="utf-8")
    return CRS.from_wkt(crs_wkt)


def read_crs(crs_file_path: str | Path) -> CRS:
    """Reads CRS from a file, checks if valid and then either returns error or the CRS object. """
    crs_wkt = Path(crs_file_path).read_text(encoding="utf-8")
    if not test_crs(crs_wkt):
        raise ValueError("Invalid CRS")
    return load_crs(crs_file_path)


def cross_check_crs(crs_file_path_1, crs_file_path_2):
    """
    Takes the crs from two files and confirms whether they are the same

    RETURNS:
        is_same: bool
    """
    if crs_file_path_1 is None or crs_file_path_2 is None:
        return False
    try:
        return CRS.from_user_input(crs_file_path_1) == CRS.from_user_input(
            crs_file_path_2
        )
    except (CRSError, TypeError, ValueError):
        return False