import math

import pytest

from shieldair.geo import (LocalFrame, bearing, contains, destination, distance_to_polygon, haversine_m, inset,
                           perimeter_length, point_along, segment_hits_polygon)
from tests.conftest import rect


def test_frame_round_trip_and_scale():
    f = LocalFrame(30.0, -97.0)
    lat, lon = f.to_latlon(300.0, -200.0)
    x, y = f.to_xy(lat, lon)
    assert x == pytest.approx(300.0, abs=1e-6) and y == pytest.approx(-200.0, abs=1e-6)
    assert haversine_m(30.0, -97.0, lat, lon) == pytest.approx(math.hypot(300, 200), rel=1e-3)


def test_destination_matches_haversine():
    lat, lon = destination(30.0, -97.0, 45.0, 1000.0)
    assert haversine_m(30.0, -97.0, lat, lon) == pytest.approx(1000.0, rel=1e-6)


def test_polygon_helpers():
    sq = rect(0, 0, 100, 100)
    assert contains(sq, (50, 50)) and not contains(sq, (150, 50))
    assert distance_to_polygon(sq, (50, 50)) == 0.0
    assert distance_to_polygon(sq, (130, 50)) == pytest.approx(30.0)
    assert perimeter_length(sq) == pytest.approx(400.0)
    assert point_along(sq, 150.0) == pytest.approx((100.0, 50.0))
    assert bearing((0, 0), (10, 0)) == pytest.approx(90.0)


def test_segment_hits_polygon():
    sq = rect(0, 0, 10, 10)
    assert segment_hits_polygon((-5, 5), (15, 5), sq)
    assert not segment_hits_polygon((-5, 20), (15, 20), sq)
    assert segment_hits_polygon((-5, 12), (15, 12), sq, buffer_m=3)


def test_inset_shrinks():
    ring = inset(rect(-100, -100, 100, 100), 10)
    assert all(abs(x) < 100 and abs(y) < 100 for x, y in ring)
