"""The anatomical region map, and placing a point in the face into a subregion.

Reads ``web/data/regions.json`` — the same file the dashboard reads — so a
finding assigned to ``left_central_cheek`` here is drawn on the left central
cheek there.

Everything in this module works in the **face frame**: u runs -1 (subject's right
ear) to +1 (subject's left ear), v runs 0 (chin) to 1 (top of the forehead). The
frame is built from four landmarks, so it follows the face regardless of where
the face sits in the photograph or how large it is. Left and right are always the
subject's own.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .paths import REGIONS_JSON

#: Face-frame landmarks: right tragion, left tragion, forehead top, chin bottom.
RIGHT_EDGE, LEFT_EDGE, TOP, CHIN = 234, 454, 10, 152

#: The face-oval ring, used to test whether a point is on the face at all.
FACE_OVAL = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
    378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
    162, 21, 54, 103, 67, 109,
)

#: Rings that are not skin and must be excluded from every detector.
LEFT_EYE_RING = (362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382)
RIGHT_EYE_RING = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
LIPS_RING = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)
LEFT_BROW_RING = (336, 296, 334, 293, 300, 276, 283, 282, 295, 285)
RIGHT_BROW_RING = (107, 66, 105, 63, 70, 46, 53, 52, 65, 55)

EXCLUDED_RINGS: tuple[tuple[int, ...], ...] = (
    LEFT_EYE_RING, RIGHT_EYE_RING, LIPS_RING, LEFT_BROW_RING, RIGHT_BROW_RING,
)


@dataclass(frozen=True)
class Subregion:
    id: str
    name: str
    region_id: str
    region_name: str
    side: str
    anchors: tuple[int, ...]
    nudge: tuple[float, float]
    radius: float
    views: tuple[str, ...]
    assessable: bool
    note: str | None

    def visible_in(self, view_id: str) -> bool:
        return view_id in self.views


@dataclass(frozen=True)
class RegionMap:
    version: str
    landmark_convention: str
    regions: tuple[tuple[str, str], ...]          # (id, name)
    subregions: tuple[Subregion, ...]

    def subregion(self, subregion_id: str) -> Subregion | None:
        return self._by_id.get(subregion_id)

    def for_view(self, view_id: str) -> tuple[Subregion, ...]:
        return tuple(s for s in self.subregions if s.visible_in(view_id) and s.assessable)

    @property
    def _by_id(self) -> dict[str, Subregion]:
        return {s.id: s for s in self.subregions}


@lru_cache(maxsize=4)
def load_region_map(path: Path | str = REGIONS_JSON) -> RegionMap:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    subregions: list[Subregion] = []
    regions: list[tuple[str, str]] = []
    for region in raw["regions"]:
        regions.append((region["id"], region["name"]))
        for sub in region["subregions"]:
            nudge = sub.get("nudge") or [0.0, 0.0]
            subregions.append(
                Subregion(
                    id=sub["id"],
                    name=sub["name"],
                    region_id=region["id"],
                    region_name=region["name"],
                    side=sub["side"],
                    anchors=tuple(sub["anchors"]),
                    nudge=(float(nudge[0]), float(nudge[1])),
                    radius=float(sub["radius"]),
                    views=tuple(sub.get("views") or ()),
                    assessable=bool(sub.get("assessable", True)),
                    note=sub.get("note"),
                )
            )
    return RegionMap(
        version=raw["region_map_version"],
        landmark_convention=raw["landmark_convention"],
        regions=tuple(regions),
        subregions=tuple(subregions),
    )


# ------------------------------------------------------------------ the frame

Point = tuple[float, float]


@dataclass(frozen=True)
class FaceFrame:
    """Maps between a view's normalized image coordinates and the face frame.

    Image coordinates are x right, y **down** (the image convention). The face
    frame is u right, v **up** (the anatomical convention), so v flips sign.
    """

    centre_x: float
    chin_y: float
    half_width: float
    height: float
    #: How far the head is turned in this view, degrees, positive when the
    #: subject's left cheek faces the camera. Used to undo foreshortening and
    #: to work out which parts of the face this view can actually see.
    yaw_deg: float = 0.0

    @property
    def width(self) -> float:
        return self.half_width * 2.0

    def to_face(self, point: Point) -> Point:
        x, y = point
        return ((x - self.centre_x) / self.half_width, (self.chin_y - y) / self.height)

    def to_image(self, uv: Point) -> Point:
        u, v = uv
        return (self.centre_x + u * self.half_width, self.chin_y - v * self.height)

    def image_distance_to_face_widths(self, distance: float) -> float:
        return distance / self.width

    def to_face_surface(self, point: Point) -> Point:
        """(u, v) with this view's perspective taken out of the horizontal.

        ``to_face`` divides by the measured half width, which is linear in the
        image. A face is not flat, so that is wrong twice over: in a frontal
        photograph the sides are foreshortened, and in a profile the whole face
        slides sideways in the frame. Both show up as marks drawn too far out
        towards the ear, or on the wrong part of the cheek entirely.

        Model the head as a cylinder whose surface runs from -EAR_AZIMUTH_DEG at
        the subject's right ear to +EAR_AZIMUTH_DEG at their left - the same
        model ``visibility`` already uses. A point at azimuth p, seen from yaw t,
        lands at R*sin(p - t); the ear landmarks give a measured half width of
        R*sin(E)*cos(t) and a centre offset by -R*cos(E)*sin(t). Undoing those
        two leaves the azimuth, and u is that azimuth as a fraction of E.

        Only the horizontal is corrected. Pitch is reported but not modelled
        here, so v stays linear and a strongly tilted view places marks slightly
        high or low.
        """
        u_linear, v = self.to_face(point)
        ear = math.radians(EAR_AZIMUTH_DEG)
        yaw = math.radians(self.yaw_deg)
        projected = u_linear * math.sin(ear) - math.cos(ear) * math.sin(yaw)
        azimuth = yaw + math.asin(max(-1.0, min(1.0, projected)))
        return (azimuth / ear, v)


#: Never divide the measured width by less than this. At 70 degrees of yaw the
#: correction is already a factor of three, and past that the far half of the
#: face is not in the photograph at all, so a larger correction would only
#: stretch noise.
MIN_YAW_COSINE = 0.34


def face_frame(landmarks: list[Point], yaw_deg: float = 0.0) -> FaceFrame:
    """Build the frame from the four edge landmarks of one view.

    A turned head is narrower in the photograph than a frontal one by roughly
    ``cos(yaw)``, purely from perspective. Without undoing that, the same lesion
    measures as a larger fraction of face width on a profile than it does head
    on, and every subregion anchor drifts outward. The width is therefore
    divided by the cosine, so ``u`` means the same thing in all three views.
    """
    right_x = landmarks[RIGHT_EDGE][0]
    left_x = landmarks[LEFT_EDGE][0]
    half_width = (left_x - right_x) / 2.0
    if half_width <= 0:
        # A profile view can collapse or invert the width; fall back to the eye
        # span so the frame stays usable rather than dividing by zero.
        half_width = max(abs(landmarks[263][0] - landmarks[33][0]), 1e-6)
    half_width /= max(MIN_YAW_COSINE, math.cos(math.radians(yaw_deg)))
    chin_y = landmarks[CHIN][1]
    height = chin_y - landmarks[TOP][1]
    if height <= 0:
        height = 1e-6
    return FaceFrame(
        centre_x=(left_x + right_x) / 2.0,
        chin_y=chin_y,
        half_width=half_width,
        height=height,
        yaw_deg=yaw_deg,
    )


#: How far round the head a subregion's own surface faces, at the ear, in
#: degrees from straight ahead. A point at u = 0.5 therefore faces 35 degrees
#: away from the camera on a frontal photograph.
EAR_AZIMUTH_DEG = 70.0

#: Below this, the surface is too close to edge-on for a measurement taken
#: there to mean anything, and the view is treated as not showing it.
MIN_VISIBILITY = 0.25


def visibility(u: float, yaw_deg: float) -> float:
    """How squarely this view sees the skin at face-frame position ``u``.

    1.0 is straight on, 0.0 is edge-on or hidden round the side of the head.
    Multiplying a localization confidence by this is what stops a grazing-angle
    sliver of cheek from being reported with the same certainty as the cheek
    the camera is pointed at.
    """
    angle = math.radians(u * EAR_AZIMUTH_DEG - yaw_deg)
    return max(0.0, math.cos(angle))


def anchor_image_point(sub: Subregion, landmarks: list[Point], frame: FaceFrame) -> Point:
    """Where this subregion's centre falls in the view, in normalized image units."""
    xs = [landmarks[i][0] for i in sub.anchors]
    ys = [landmarks[i][1] for i in sub.anchors]
    x = sum(xs) / len(xs) + sub.nudge[0] * frame.width
    y = sum(ys) / len(ys) - sub.nudge[1] * frame.width      # nudge v is up, image y is down
    return (x, y)


@dataclass(frozen=True)
class Assignment:
    subregion_id: str
    region_id: str
    #: Distance from the subregion centre, as a fraction of its own radius.
    normalized_distance: float
    #: 1.0 at the centre, falling to 0 at the edge of the search radius, then
    #: scaled by how squarely this view sees that part of the face.
    localization_confidence: float
    #: The visibility factor on its own, kept so the report can say *why* a
    #: placement is uncertain rather than only that it is.
    visibility: float = 1.0


#: A point this much further out than the subregion's own radius is not assigned.
SEARCH_SLACK = 1.4

#: How far across the midline a point may sit and still be assigned to a
#: subregion of the other side, in face widths. Anatomical sides meet at a seam,
#: not a wall, and landmark jitter is a few thousandths of a face width; but a
#: lesion a tenth of a face width into the left cheek is not a right-cheek
#: lesion, and before this gate existed the nearest-anchor rule would sometimes
#: say it was.
MIDLINE_TOLERANCE = 0.07

#: Past this much yaw the horizontal axis is too compressed for the midline
#: gate to mean anything, and the per-view visibility test does the work.
MIDLINE_GATE_MAX_YAW = 35.0


def assign_point(
    point: Point,
    view_id: str,
    landmarks: list[Point],
    frame: FaceFrame,
    region_map: RegionMap | None = None,
) -> Assignment | None:
    """Place a point in the view into the subregion whose extent best contains it.

    Only subregions that this view can actually show are considered, so a lesion
    found in the right profile is never assigned to a left-side subregion.
    Returns ``None`` when nothing is near enough — the caller reports that as an
    unlocalized observation rather than inventing a location.
    """
    region_map = region_map or load_region_map()
    # The perspective-corrected u, because both the side gate and the visibility
    # model are about where the skin sits on the head, not where it lands in the
    # frame. visibility() reads u as an azimuth fraction, which is exactly what
    # to_face_surface returns.
    u, _ = frame.to_face_surface(point)
    seen = visibility(u, frame.yaw_deg)
    if seen < MIN_VISIBILITY:
        return None                               # edge-on skin: measured, not placed
    gate_sides = abs(frame.yaw_deg) <= MIDLINE_GATE_MAX_YAW

    best: Assignment | None = None
    for sub in region_map.for_view(view_id):
        if gate_sides and _wrong_side(sub.side, u):
            continue
        centre = anchor_image_point(sub, landmarks, frame)
        distance = math.dist(point, centre)
        extent = sub.radius * frame.width          # radius is the extent across
        if extent <= 0:
            continue
        normalized = distance / (extent / 2.0)
        if normalized > SEARCH_SLACK:
            continue
        confidence = max(0.0, min(1.0, 1.0 - normalized / SEARCH_SLACK)) * seen
        if best is None or normalized < best.normalized_distance:
            best = Assignment(
                subregion_id=sub.id,
                region_id=sub.region_id,
                normalized_distance=normalized,
                localization_confidence=round(confidence, 3),
                visibility=round(seen, 3),
            )
    return best


def _wrong_side(side: str, u: float) -> bool:
    """True when the point is plainly on the other half of the face.

    ``u`` is positive on the subject's left. A centre subregion accepts both.
    """
    if side == "left":
        return u < -MIDLINE_TOLERANCE
    if side == "right":
        return u > MIDLINE_TOLERANCE
    return False


def polygon(indices: tuple[int, ...], landmarks: list[Point]) -> list[Point]:
    return [landmarks[i] for i in indices]
