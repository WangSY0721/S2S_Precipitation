"""Read verification-only 2 m temperature without altering precipitation inputs."""
import glob
import os
import re
from pathlib import Path

import netCDF4 as nc
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from data.datasets.precipitation import get_lat_lon_vars


TEMPERATURE_NAMES = ('2t', 't2m', 'tas', 'temperature', 'T2M')
DEFAULT_TEMPERATURE_TRUTH_DIR = '/home/bingxing2/home/scx7exf/CRA_Truth/data/CRA/2t'


def forecast_temperature_valid_dates(path, expected_leads):
    """Return ECMWF 2t dates from its CF time axis, preserving lead order."""
    with nc.Dataset(path) as ds:
        if 'time' not in ds.variables or '2t' not in ds.variables:
            raise KeyError(f'{path}: expected time and deterministic 2t variables')
        coordinate = ds['time']
        if not hasattr(coordinate, 'units') or len(coordinate) < expected_leads:
            raise ValueError(f'{path}: invalid or short temperature time coordinate')
        valid_times = nc.num2date(
            coordinate[:expected_leads], coordinate.units,
            calendar=getattr(coordinate, 'calendar', 'standard'))
        if any((right - left).total_seconds() != 86400
               for left, right in zip(valid_times[:-1], valid_times[1:])):
            raise ValueError(f'{path}: 2t lead times are not consecutive 24-hour steps')
        return tuple(value.strftime('%Y%m%d') for value in valid_times)


def kelvin_to_celsius(values, units, source):
    normalized = str(units).strip().lower().replace(' ', '')
    if normalized in ('k', 'kelvin', 'degrees_kelvin', 'degree_kelvin'):
        return values - 273.15
    if normalized in ('c', '°c', 'degc', 'deg_c', 'degreec',
                      'celsius', 'degree_celsius', 'degrees_celsius'):
        return values
    raise ValueError(f'{source}: temperature units {units!r} are not K or Celsius')


def align_temperature_grid(values, source_lats, source_lons, target_lats, target_lons):
    """Coordinate-aware bilinear interpolation; preserve missing values."""
    source_lats = np.asarray(source_lats, dtype=float)
    source_lons = np.asarray(source_lons, dtype=float)
    target_lats = np.asarray(target_lats, dtype=float)
    target_lons = np.asarray(target_lons, dtype=float)
    if source_lats[0] > source_lats[-1]:
        values, source_lats = values[..., ::-1, :], source_lats[::-1]
    if source_lons[0] > source_lons[-1]:
        values, source_lons = values[..., :, ::-1], source_lons[::-1]
    if (values.shape[-2:] == (len(target_lats), len(target_lons))
            and np.allclose(source_lats, target_lats)
            and np.allclose(source_lons, target_lons)):
        return values.astype(np.float32)
    target_lats = np.clip(target_lats, source_lats[0], source_lats[-1])
    if source_lons[-1] - source_lons[0] >= 350.0:
        # A 0.25-degree CRA cell-centre grid starts at 0.125 degrees. ECMWF
        # can include longitude 0; interpolate across the cyclic seam.
        spacing = np.median(np.diff(source_lons))
        if abs((source_lons[-1] - source_lons[0] + spacing) - 360.0) < spacing:
            values = np.concatenate((values[..., -1:], values, values[..., :1]), axis=-1)
            source_lons = np.concatenate((source_lons[-1:] - 360.0,
                                          source_lons,
                                          source_lons[:1] + 360.0))
            target_lons = (target_lons - source_lons[1]) % 360.0 + source_lons[1]
    grid = np.stack(np.meshgrid(target_lats, target_lons, indexing='ij'), axis=-1)
    interpolator = RegularGridInterpolator((source_lats, source_lons), values,
                                            bounds_error=False, fill_value=np.nan)
    return interpolator(grid).astype(np.float32)


def _signed_magnitude(raw):
    value = int.from_bytes(raw, 'big')
    sign = 1 << (8 * len(raw) - 1)
    return -(value & ~sign) if value & sign else value


def read_grib1_temperature(path):
    """Read GRIB1 parameter 11 at 2 m, as found in CRA40LAND daily files.

    This small decoder accepts regular lat/lon simple packing and validates
    the exact message/grid profile. Unsupported GRIB variants fail explicitly.
    """
    data = Path(path).read_bytes()
    offset = 0
    while offset < len(data):
        if data[offset:offset + 4] != b'GRIB':
            raise ValueError(f'{path}: GRIB message marker missing at {offset}')
        length = int.from_bytes(data[offset + 4:offset + 7], 'big')
        if length < 16 or offset + length > len(data):
            raise ValueError(f'{path}: invalid GRIB message length {length}')
        if data[offset + 7] != 1:
            raise ValueError(f'{path}: only GRIB edition 1 is supported')
        if data[offset + length - 4:offset + length] != b'7777':
            raise ValueError(f'{path}: GRIB end marker missing')
        pds_start = offset + 8
        pds_length = int.from_bytes(data[pds_start:pds_start + 3], 'big')
        pds = data[pds_start:pds_start + pds_length]
        if len(pds) < 28:
            raise ValueError(f'{path}: short GRIB product definition')
        section = pds_start + pds_length
        if not pds[7] & 0x80:
            raise ValueError(f'{path}: GRIB grid definition absent')
        gds_length = int.from_bytes(data[section:section + 3], 'big')
        gds = data[section:section + gds_length]
        section += gds_length
        bitmap = None
        if pds[7] & 0x40:
            bms_length = int.from_bytes(data[section:section + 3], 'big')
            bms = data[section:section + bms_length]
            if int.from_bytes(bms[4:6], 'big') != 0:
                raise ValueError(f'{path}: predefined GRIB bitmap unsupported')
            bitmap = np.unpackbits(np.frombuffer(bms[6:], dtype=np.uint8))
            section += bms_length
        if pds[8] == 11 and pds[9] == 105 and int.from_bytes(pds[10:12], 'big') == 2:
            if gds[5] != 0 or gds[27] != 0:
                raise ValueError(f'{path}: unsupported 2m temperature grid/scanning mode')
            nx = int.from_bytes(gds[6:8], 'big')
            ny = int.from_bytes(gds[8:10], 'big')
            if nx <= 0 or ny <= 0:
                raise ValueError(f'{path}: invalid GRIB grid {nx}x{ny}')
            lat0 = _signed_magnitude(gds[10:13]) / 1000.0
            lon0 = _signed_magnitude(gds[13:16]) / 1000.0
            dlon = int.from_bytes(gds[23:25], 'big') / 1000.0
            dlat = int.from_bytes(gds[25:27], 'big') / 1000.0
            lats = lat0 - np.arange(ny, dtype=np.float64) * dlat
            lons = lon0 + np.arange(nx, dtype=np.float64) * dlon
            lat_end = _signed_magnitude(gds[17:20]) / 1000.0
            lon_end = _signed_magnitude(gds[20:23]) / 1000.0
            if abs(lats[-1] - lat_end) > .002 or abs(lons[-1] - lon_end) > .002:
                raise ValueError(f'{path}: GRIB coordinate endpoints inconsistent')
            bds_length = int.from_bytes(data[section:section + 3], 'big')
            bds = data[section:section + bds_length]
            if len(bds) != bds_length or bds[3] & 0xF0:
                raise ValueError(f'{path}: unsupported GRIB packing')
            if bitmap is not None:
                bitmap = bitmap[:nx * ny].astype(bool)
                n_values = int(bitmap.sum())
            else:
                n_values = nx * ny
            width = bds[10]
            if width == 0:
                integers = np.zeros(n_values, dtype=np.float64)
            else:
                packed_bytes = (n_values * width + 7) // 8
                if len(bds) < 11 + packed_bytes:
                    raise ValueError(f'{path}: truncated packed temperature')
                bits = np.unpackbits(np.frombuffer(bds[11:11 + packed_bytes], dtype=np.uint8))
                bits = bits[:n_values * width].reshape(n_values, width)
                integers = bits @ (1 << np.arange(width - 1, -1, -1, dtype=np.uint64))
            ibm = bds[6:10]
            reference = ((-1 if ibm[0] & 0x80 else 1)
                         * 16.0 ** ((ibm[0] & 0x7F) - 64)
                         * int.from_bytes(ibm[1:], 'big') / 2 ** 24)
            binary_scale = _signed_magnitude(bds[4:6])
            decimal_scale = _signed_magnitude(pds[26:28])
            values = (reference + integers * 2.0 ** binary_scale) * 10.0 ** (-decimal_scale)
            if bitmap is not None:
                full = np.full(nx * ny, np.nan, dtype=np.float32)
                full[bitmap] = values
                values = full
            field = values.reshape(ny, nx).astype(np.float32) - 273.15
            filename_date = re.search(r'(?:19|20)\d{6}', os.path.basename(path))
            if filename_date:
                year = (pds[24] - 1) * 100 + pds[12]
                grib_date = f'{year:04d}{pds[13]:02d}{pds[14]:02d}'
                if grib_date != filename_date.group(0):
                    raise ValueError(f'{path}: GRIB date {grib_date} disagrees with filename')
            return field, lats, lons
        offset += length
    raise KeyError(f'{path}: GRIB parameter 11, level 105/2m absent')


def truth_temperature(path, target_lats, target_lons):
    # The index supplies (file, time index) for multi-day files.
    path, time_index = path if isinstance(path, tuple) else (path, 0)
    if str(path).lower().endswith(('.grib', '.grb', '.grib1')):
        field, lats, lons = read_grib1_temperature(path)
        return align_temperature_grid(field, lats, lons, target_lats, target_lons)
    with nc.Dataset(path) as ds:
        name = next((key for key in TEMPERATURE_NAMES if key in ds.variables), None)
        if name is None:
            raise KeyError(f'{path}: no 2 m temperature variable')
        variable = ds[name]
        lats, lons, lat_name, lon_name = get_lat_lon_vars(ds)
        if lats is None or lons is None:
            raise KeyError(f'{path}: latitude/longitude missing')
        dims = variable.dimensions
        lat_axis = next((i for i, dim in enumerate(dims)
                         if dim.lower() in ('lat', 'latitude') or dim == lat_name), None)
        lon_axis = next((i for i, dim in enumerate(dims)
                         if dim.lower() in ('lon', 'longitude') or dim == lon_name), None)
        if lat_axis is None or lon_axis is None:
            raise ValueError(f'{path}: cannot locate spatial axes in {dims}')
        slices = []
        for axis, length in enumerate(variable.shape):
            if axis in (lat_axis, lon_axis):
                slices.append(slice(None))
            elif dims[axis].lower() in ('time', 'valid_time', 'date'):
                if time_index >= length:
                    raise IndexError(f'{path}: time index {time_index} exceeds {length}')
                slices.append(time_index)
            elif length == 1:
                slices.append(0)
            else:
                raise ValueError(f'{path}: unsupported non-singleton axis {dims[axis]}={length}')
        field = np.ma.filled(variable[tuple(slices)], np.nan).astype(np.float32)
        remaining = [axis for axis, selection in enumerate(slices) if isinstance(selection, slice)]
        field = np.moveaxis(field, (remaining.index(lat_axis), remaining.index(lon_axis)), (0, 1))
        field = kelvin_to_celsius(field, getattr(variable, 'units', ''), path)
    return align_temperature_grid(field, lats, lons, target_lats, target_lons)


def temperature_truth_index(directory):
    """Index daily or CF-time multi-day 2t files by valid date."""
    if not directory:
        return {}
    paths = sorted(path for pattern in ('*.nc', '*.grib', '*.grb', '*.grib1')
                   for path in glob.glob(os.path.join(directory, '**', pattern), recursive=True))
    result = {}
    for path in paths:
        if path.lower().endswith(('.grib', '.grb', '.grib1')):
            match = re.search(r'(?:19|20)\d{6}', os.path.basename(path))
            if match is None:
                raise ValueError(f'{path}: daily GRIB filename has no YYYYMMDD date')
            date = match.group(0)
            if date in result:
                raise ValueError(f'Duplicate temperature truth date {date}: {path}')
            result[date] = path
            continue
        with nc.Dataset(path) as ds:
            name = next((key for key in TEMPERATURE_NAMES if key in ds.variables), None)
            if name is None:
                continue
            variable = ds[name]
            time_name = next((dim for dim in variable.dimensions
                              if dim.lower() in ('time', 'valid_time', 'date')), None)
            time_length = len(ds.dimensions[time_name]) if time_name else 1
            if time_name in ds.variables and hasattr(ds[time_name], 'units'):
                coordinate = ds[time_name]
                times = nc.num2date(coordinate[:], coordinate.units,
                                    calendar=getattr(coordinate, 'calendar', 'standard'))
                dated = [(value.strftime('%Y%m%d'), index)
                         for index, value in enumerate(times)]
            else:
                if time_length > 1:
                    raise ValueError(f'{path}: multi-day 2t has no CF time coordinate')
                match = re.search(r'(?:19|20)\d{6}', os.path.basename(path))
                if match is None:
                    raise ValueError(f'{path}: daily 2t filename has no YYYYMMDD date')
                dated = [(match.group(0), 0)]
            for date, index in dated:
                if date in result:
                    raise ValueError(f'Duplicate temperature truth date {date}: {path}')
                result[date] = (path, index)
    return result
