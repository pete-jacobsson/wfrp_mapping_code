"""Cartographic functions for the WFRP physical geography mapping pipeline."""


### IMPORTS

def test_crs(crs):
    """Test if a CRS is valid."""
    from pyproj import CRS

    try:
        CRS.from_user_input(crs)
        return True
    except Exception:
        return False

def load_crs(crs_file_path):
    """Read a CRS from a file."""
    import json
    from pyproj import CRS

    with open(crs_file_path, 'r') as f:
        crs_dict = json.load(f)
    return CRS.from_dict(crs_dict)

def read_crs(crs_file_path):
    """Reads CRS from a file, checks if valid and then either returns error or the CRS object. """
    import json

    with open(crs_file_path, "r") as f:
        crs_dict = json.load(f)
    if not test_crs(crs_dict):
        raise ValueError("Invalid CRS")
    return load_crs(crs_file_path)