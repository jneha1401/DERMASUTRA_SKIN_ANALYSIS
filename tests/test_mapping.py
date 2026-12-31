"""Placing a finding on the face: perspective, sides, and what a view can see."""

from __future__ import annotations

import math

import pytest

from skin.regions import (
    EAR_AZIMUTH_DEG,
    MIDLINE_TOLERANCE,
    MIN_VISIBILITY,
    anchor_image_point,
    assign_point,
    face_frame,
    load_region_map,
    visibility,
)


def test_a_turned_head_is_measured_at_its_true_width(frontal_landmarks):
    """Perspective makes a turned face narrower; the frame has to undo that.

    Without the correction the same lesion measures as a larger fraction of
    face width on a profile than it does head on, and every anchor drifts
    outward with it.
    """
    straight = face_frame(frontal_landmarks)
    turned = face_frame(frontal_landmarks, yaw_deg=50.0)
    assert turned.width > straight.width
    assert turned.width / straight.width == pytest.approx(
        1.0 / math.cos(math.radians(50.0)), rel=1e-6
    )


def test_the_correction_stops_before_it_amplifies_noise(frontal_landmarks):
    extreme = face_frame(frontal_landmarks, yaw_deg=89.0)
    at_the_cap = face_frame(frontal_landmarks, yaw_deg=70.0)
    assert extreme.width == pytest.approx(at_the_cap.width, rel=0.03)


def test_skin_facing_the_camera_is_seen_better_than_skin_at_the_edge():
    assert visibility(0.0, 0.0) == pytest.approx(1.0)
    assert visibility(1.0, 0.0) == pytest.approx(math.cos(math.radians(EAR_AZIMUTH_DEG)))
    # Turning towards the camera brings that side round to face it.
    assert visibility(0.8, 50.0) > visibility(0.8, 0.0)
    # ...and takes the other side away.
    assert visibility(-0.8, 50.0) < visibility(-0.8, 0.0)


def test_skin_the_camera_sees_edge_on_is_not_placed(frontal_landmarks):
    """Measured, but not turned into a located finding.

    A sliver of far cheek in a profile shot is a handful of pixels at a grazing
    angle. Reporting a finding there with ordinary confidence would be the
    detector's worst input dressed as its best. The invariant is stated against
    the model itself rather than one hand-picked coordinate: wherever the head
    turns that skin away, nothing is placed there.
    """
    region_map = load_region_map()
    frame = face_frame(frontal_landmarks, yaw_deg=55.0)
    hidden = 0
    for step in range(60):
        point = frame.to_image((-1.4 + step * 0.045, 0.45))
        u, _ = frame.to_face_surface(point)
        if visibility(u, frame.yaw_deg) >= MIN_VISIBILITY:
            continue
        hidden += 1
        assert assign_point(point, "front", frontal_landmarks, frame, region_map) is None
    assert hidden > 0, "the sweep never reached skin this view cannot see"


def test_a_point_on_one_side_is_never_given_to_the_other(frontal_landmarks):
    """The midline gate.

    Nearest-anchor alone will hand a lesion just left of the chin's midline to
    a right-side subregion whenever the right anchor happens to sit closer.
    """
    region_map = load_region_map()
    frame = face_frame(frontal_landmarks)
    for subregion_id in ("left_central_cheek", "left_jawline", "left_chin"):
        sub = region_map.subregion(subregion_id)
        point = anchor_image_point(sub, frontal_landmarks, frame)
        assignment = assign_point(point, "front", frontal_landmarks, frame, region_map)
        assert assignment is not None
        assert region_map.subregion(assignment.subregion_id).side in ("left", "center")


def test_the_midline_is_a_seam_not_a_wall(frontal_landmarks):
    """A point a hair's breadth across the midline still has somewhere to go."""
    region_map = load_region_map()
    frame = face_frame(frontal_landmarks)
    just_across = frame.to_image((MIDLINE_TOLERANCE * 0.5, 0.12))
    assert assign_point(just_across, "front", frontal_landmarks, frame, region_map) is not None


def test_a_profile_does_not_apply_the_midline_gate(frontal_landmarks):
    """At 60 degrees the horizontal axis is too compressed for the gate to mean
    anything, so the visibility test does that work instead."""
    region_map = load_region_map()
    frame = face_frame(frontal_landmarks, yaw_deg=60.0)
    sub = region_map.subregion("left_central_cheek")
    point = anchor_image_point(sub, frontal_landmarks, frame)
    assignment = assign_point(point, "front", frontal_landmarks, frame, region_map)
    assert assignment is not None
    assert assignment.visibility > MIN_VISIBILITY
