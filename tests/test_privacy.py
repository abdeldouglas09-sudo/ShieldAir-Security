import numpy as np
import pytest

from shieldair.privacy.airspace import Airspace, Zone
from shieldair.privacy.masking import CameraPose, FacadeMask, PrivacyMasker, project_polygon
from tests.conftest import rect


def corridor_site():
    # Square site; flying allowed only in a band along the south and east edges.
    return Airspace(
        geofence=rect(-200, -200, 200, 200), min_alt_m=30, corridor_required=True,
        zones=[Zone("south", "corridor", rect(-200, -200, 200, -150)),
               Zone("east", "corridor", rect(150, -200, 200, 200)),
               Zone("block", "privacy", rect(-50, -50, 50, 50), standoff_m=30, min_alt_m=90)],
        transit_nodes=[(175, -175)],
    )


def test_corridor_required_needs_corridors():
    with pytest.raises(ValueError):
        Airspace(geofence=rect(0, 0, 10, 10), corridor_required=True)


def test_off_corridor_and_privacy_rules():
    a = corridor_site()
    assert not a.check_point((0, -175), 40)
    assert {v.rule for v in a.check_point((0, 0), 40)} == {"privacy", "off_corridor"}
    # High enough to overfly the residential block, but still off-corridor.
    assert {v.rule for v in a.check_point((0, 0), 95)} == {"off_corridor"}


def test_plan_route_uses_transit_nodes():
    a = corridor_site()
    route = a.plan_route((-150, -175), (175, 150), 40)
    assert route == [(175, -175), (175, 150)]
    assert a.plan_route((-150, -175), (0, 0), 40) is None          # target is illegal


def test_plan_route_lets_a_drifted_drone_out():
    a = corridor_site()
    route = a.plan_route((0, -140), (0, -175), 40)                 # start just off-corridor
    assert route == [(0, -175)]


def test_quiet_hours_wrap_midnight_and_station_rule():
    z = Zone("q", "quiet", rect(0, 0, 10, 10), min_alt_m=60, quiet_hours=(22, 7))
    assert z.quiet_now(23) and z.quiet_now(3) and not z.quiet_now(12)
    a = Airspace(geofence=rect(-50, -50, 50, 50), zones=[z])
    assert a.check_point((5, 5), 40, hour=23)
    assert not a.check_point((5, 5), 40, hour=12)
    assert a.min_alt_at((5, 5), 23) == 60
    assert not a.station_allowed((5, 5), 23) and a.station_allowed((5, 5), 12)


# ── Masking ───────────────────────────────────────────────────────────────────

POSE = CameraPose(x=0, y=0, alt_m=40, heading_deg=0, pitch_down_deg=20, hfov_deg=70, vfov_deg=45)


def test_facade_ahead_is_masked_and_behind_is_not():
    ahead = FacadeMask("north-wall", (-20, 120), (20, 120), 0, 30)
    behind = FacadeMask("south-wall", (-20, -120), (20, -120), 0, 30)
    m = PrivacyMasker([ahead], margin_px=0).mask(POSE, 320, 240)
    assert 0.02 < m.mean() < 0.5
    assert m[:, 160].any() and not m[:, 0].any()                   # centred wall, frame edges clear
    assert not PrivacyMasker([behind]).mask(POSE, 320, 240).any()


def test_wall_crossing_the_camera_plane_is_clipped_not_inverted():
    side = FacadeMask("side", (30, -50), (30, 200), 0, 30)       # runs from behind to ahead of the camera
    poly = project_polygon(POSE, side.corners(), 320, 240)
    assert len(poly) >= 3 and np.isfinite(poly).all()
    m = PrivacyMasker([side], margin_px=0).mask(POSE, 320, 240)
    assert m[:, -1].any() and not m[:, 0].any()                  # wall is on the right, never the left


def test_apply_zeroes_pixels_and_detections_are_dropped():
    masker = PrivacyMasker([FacadeMask("w", (-20, 120), (20, 120), 0, 30)], margin_px=0)
    m = masker.mask(POSE, 320, 240)
    frame = np.full((240, 320, 3), 200, dtype=np.uint8)
    out = masker.apply(frame, m)
    assert (out[m] == 0).all() and (out[~m] == 200).all() and (frame == 200).all()
    ys, xs = np.nonzero(m)
    box = (xs.min() / 320, ys.min() / 240, xs.max() / 320, ys.max() / 240)
    assert masker.should_drop(m, box)
    assert not masker.should_drop(m, (0.0, 0.9, 0.05, 1.0))
    with pytest.raises(ValueError):
        masker.apply(np.zeros((10, 10)), m)
