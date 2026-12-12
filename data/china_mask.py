"""Rasterize the bundled Natural Earth administrative boundary on a data grid."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np


BOUNDARY_FILE = Path(__file__).with_name("natural_earth_admin0_110m.geojson")


@lru_cache(maxsize=1)
def _polygons():
    with BOUNDARY_FILE.open(encoding="utf-8") as stream:
        features = json.load(stream)["features"]
    polygons = []
    for feature in features:
        if feature["properties"].get("ADMIN") not in ("China", "Taiwan"):
            continue
        geometry = feature["geometry"]
        groups = (geometry["coordinates"] if geometry["type"] == "MultiPolygon"
                  else [geometry["coordinates"]])
        polygons.extend(groups)
    if not polygons:
        raise ValueError(f"China boundary missing from {BOUNDARY_FILE}")
    return polygons


def _inside_ring(lon, lat, ring):
    inside = np.zeros(lon.shape, dtype=bool)
    points = np.asarray(ring, dtype=np.float64)
    for first, second in zip(points, np.roll(points, -1, axis=0)):
        x1, y1 = first
        x2, y2 = second
        crossing = ((y1 > lat) != (y2 > lat))
        x_intersection = (x2-x1)*(lat-y1)/(y2-y1+1e-12)+x1
        inside ^= crossing & (lon < x_intersection)
    return inside


def china_mask(lats, lons):
    """Return inclusion of grid-cell centers in the China boundary."""
    lon, lat = np.meshgrid(np.asarray(lons, dtype=np.float64),
                           np.asarray(lats, dtype=np.float64))
    result = np.zeros(lon.shape, dtype=bool)
    for polygon in _polygons():
        included = _inside_ring(lon, lat, polygon[0])
        for hole in polygon[1:]:
            included &= ~_inside_ring(lon, lat, hole)
        result |= included
    return result
