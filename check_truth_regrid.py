"""Check that ocean NaNs do not dilute adjacent land rainfall."""
import numpy as np

from data.datasets.precipitation import PrecipitationDataset


def main():
    dataset = object.__new__(PrecipitationDataset)
    dataset.truth_lats_region = np.array([1., 0.])
    dataset.truth_lons_region = np.array([0., 1.])
    dataset.forecast_lats_region = np.array([.5])
    dataset.forecast_lons_region = np.array([.25])
    source = np.array([[[20., np.nan], [20., np.nan]]], dtype=np.float32)
    output = dataset._regrid_truth_to_forecast_grid(source)
    assert output.shape == (1, 1, 1)
    np.testing.assert_allclose(output[0, 0, 0], 20., atol=1e-5)
    # A north-south gradient verifies validity normalization, not just zero
    # avoidance when all available source values are equal.
    gradient = np.array([[[10., np.nan], [20., np.nan]]], dtype=np.float32)
    mixed = dataset._regrid_truth_to_forecast_grid(gradient)
    assert 10. < mixed[0, 0, 0] < 20.
    assert mixed[0, 0, 0] > 14., mixed
    dataset.truth_lats_region = np.array([0., 1.])
    dataset.truth_lons_region = np.array([1., 0.])
    dataset.forecast_lats_region = np.array([.5])
    dataset.forecast_lons_region = np.array([.25])
    longitude_gradient = np.array([[[np.nan, 10.], [np.nan, 20.]]],
                                  dtype=np.float32)
    longitude_result = dataset._regrid_truth_to_forecast_grid(longitude_gradient)
    assert 10. < longitude_result[0, 0, 0] < 20., longitude_result
    dataset.truth_lons_region = np.array([0., 1.])
    dataset.forecast_lats_region = np.array([0.])
    dataset.forecast_lons_region = np.array([0.])
    boundary = np.array([[[17., np.nan], [20., np.nan]]], dtype=np.float32)
    edge = dataset._regrid_truth_to_forecast_grid(boundary)
    np.testing.assert_allclose(edge[0, 0, 0], 17., atol=1e-5)
    dataset.forecast_lats_region = np.array([2.])
    outside = dataset._regrid_truth_to_forecast_grid(gradient)
    assert outside[0, 0, 0] == 0., outside
    print('Truth regridding checks passed')


if __name__ == '__main__':
    main()
