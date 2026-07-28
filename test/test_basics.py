from importlib.resources import as_file, files

import numpy as np
import pytest

from elliptical.ellipse import inside_ellipse
from elliptical.measure import measureEllipse
from elliptical.trace import map_ellipses, map_ellipses_image


@pytest.fixture(scope="module")
def galaxy_image():
    resource = files("elliptical").joinpath("data", "galaxy2.dat")
    with as_file(resource) as path:
        dimensions = np.genfromtxt(path, max_rows=1).astype(int)
        model = np.genfromtxt(path, skip_header=1)

    shape = tuple(dimensions)
    return tuple(model[:, column].reshape(shape) for column in range(3))


@pytest.fixture(scope="module")
def ellipse_map(galaxy_image):
    x, y, density = galaxy_image
    return map_ellipses(x, y, density, -6.5, -4.0, numZ=64)


def test_galaxy_image_is_loaded_from_package_data(galaxy_image):
    x, y, density = galaxy_image

    assert x.shape == y.shape == density.shape == (256, 256)
    assert np.all(np.isfinite(x))
    assert np.all(np.isfinite(y))
    assert np.all(np.isfinite(density))


def test_map_ellipses_fits_valid_contours(ellipse_map):
    assert len(ellipse_map) > 0

    for ellipse in ellipse_map.values():
        assert ellipse.keys() >= {"x", "y", "a", "b", "e", "p", "l", "xc", "yc"}
        assert ellipse["x"].shape == ellipse["y"].shape
        assert np.all(np.isfinite(ellipse["x"]))
        assert np.all(np.isfinite(ellipse["y"]))
        assert ellipse["a"] >= ellipse["b"] > 0
        assert ellipse["e"] == pytest.approx(1.0 - ellipse["b"] / ellipse["a"])


def test_map_ellipses_infers_contour_levels(galaxy_image):
    x, y, density = galaxy_image
    ellipse_map = map_ellipses(x, y, density)
    levels = np.array([ellipse["l"] for ellipse in ellipse_map.values()])

    assert len(ellipse_map) > 0
    assert levels.min() >= np.percentile(density, 50.)
    assert levels.max() <= np.percentile(density, 99.5)


def test_map_ellipses_allows_one_inferred_bound(galaxy_image):
    x, y, density = galaxy_image
    ellipse_map = map_ellipses(x, y, density, maxZ=-4.0)

    assert len(ellipse_map) > 0
    assert max(ellipse["l"] for ellipse in ellipse_map.values()) <= -4.0


def test_map_ellipses_image_builds_centered_pixel_coordinates(galaxy_image):
    _, _, density = galaxy_image
    ellipse_map = map_ellipses_image(density)

    assert len(ellipse_map) > 0
    assert all(abs(ellipse["xc"]) < 0.05 * density.shape[1]
               for ellipse in ellipse_map.values())
    assert all(abs(ellipse["yc"]) < 0.05 * density.shape[0]
               for ellipse in ellipse_map.values())


@pytest.mark.parametrize("shape", [(8,), (1, 8), (8, 1)])
def test_map_ellipses_image_requires_a_two_dimensional_image(shape):
    with pytest.raises(ValueError, match="Z must"):
        map_ellipses_image(np.ones(shape))


@pytest.mark.parametrize(
    "density, match",
    [
        (np.full((2, 2), np.nan), "at least one finite value"),
        (np.ones((2, 2)), "minZ must be less than maxZ"),
    ],
)
def test_map_ellipses_rejects_images_without_a_contour_range(density, match):
    coordinates = np.indices(density.shape)

    with pytest.raises(ValueError, match=match):
        map_ellipses(coordinates[0], coordinates[1], density)


def test_measure_ellipse_selects_a_fitted_ellipse(ellipse_map):
    measurement = measureEllipse(ellipse_map)

    assert len(measurement.sma) == len(ellipse_map)
    assert np.all(np.isfinite(measurement.sma))
    assert measurement.maxellip in measurement.sma
    assert any(measurement.bestellipse is ellipse for ellipse in ellipse_map.values())


def test_optimal_map_returns_the_best_fitted_ellipse(galaxy_image):
    x, y, density = galaxy_image
    best = map_ellipses(
        x, y, density, -6.5, -4.0, numZ=64, optimal=True, method="pachange"
    )

    assert best["a"] >= best["b"] > 0
    assert best["e"] == pytest.approx(1.0 - best["b"] / best["a"])
    assert np.all(np.isfinite(best["x"]))
    assert np.all(np.isfinite(best["y"]))


def test_inside_ellipse_returns_a_binary_mask(galaxy_image, ellipse_map):
    x, y, _ = galaxy_image
    best = measureEllipse(ellipse_map).bestellipse

    mask = inside_ellipse(
        best["a"],
        best["b"],
        best["p"],
        best["xc"],
        best["yc"],
        x.copy(),
        y.copy(),
    )

    assert mask.shape == x.shape
    assert set(np.unique(mask)) == {0.0, 1.0}
    assert 0 < np.count_nonzero(mask) < mask.size
