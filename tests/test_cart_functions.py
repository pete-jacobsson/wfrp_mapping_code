"""Tests for cart_functions."""

from pathlib import Path

import pytest
from pyproj import CRS

from wfrp_mapping_code.cart_functions import read_crs

FIXTURES = Path(__file__).resolve().parent / "fixtures"
VALID_CRS_FILE = FIXTURES / "wfrp_lambert_conical.wkt"
INVALID_CRS_FILE = FIXTURES / "invalid_crs.wkt"


def test_read_crs_valid_file_returns_crs() -> None:
    """Valid CRS WKT on disk is loaded and returned as a CRS instance."""
    result = read_crs(VALID_CRS_FILE)

    assert isinstance(result, CRS)
    assert result.is_bound
    assert result.name == "WFRP_Big_World_Lambert"


def test_read_crs_invalid_crs_raises_value_error() -> None:
    """Invalid CRS definition in an otherwise readable WKT file is rejected."""
    with pytest.raises(ValueError, match="Invalid CRS"):
        read_crs(INVALID_CRS_FILE)
