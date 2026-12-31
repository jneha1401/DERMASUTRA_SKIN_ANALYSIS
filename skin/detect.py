"""Skin-finding detectors, version `heuristic_v0`.

These are **classical colour and texture detectors**, not trained models. That
choice drives what they are allowed to claim, and the limits are enforced here
rather than left to the report writer:

* They can measure *where* skin differs from the skin around it, *how much*, and
  in *which direction* (darker, redder, rougher, shinier). Those are real,
  reproducible measurements from an RGB photograph.
* They cannot measure elevation, firmness or contents. So this module never
  emits ``pustule_like`` or ``nodule_like``: a pustule's bright centre and a
  specular highlight on oily skin are the same pixels, which the ontology itself
  lists as the confounder. A trained detector may add those labels later; a
  colour threshold may not.
* Where the evidence supports a lesion but no label, ``unclassified_lesion`` is
  emitted, so something visible is never silently dropped.

Confidences are derived from the measurements that produced the observation
(contrast against the local surround, size, sharpness of the view) and are
**uncalibrated by construction**. They are comparable within a run; they are not
probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .imaging import ViewImage, skin_mask
from .regions import FaceFrame, RegionMap, Subregion, anchor_image_point, assign_point, face_frame
from .schemas import Distribution, Observation, Spot

DETECTOR_VERSION = "heuristic_v0"

Point = tuple[float, float]

# ----------------------------------------------------------------- thresholds
# Engineering defaults, tuned by eye on the sample photographs. Not validated
# cut-offs, and every one of them is reported in the observation's measures so a
# later calibration pass has something to work with.

#: A blob must be at least this much darker than its surround, in L* units.
#: Read against the difference-of-Gaussians response, which runs lower than the
#: mark's true contrast. It used to be 6.5, chosen when hair and stubble were
#: still inside the mask and every loosening of it brought in more of them. With
#: those removed the floor can sit where real marks are instead of where the
#: contamination was, and the marks a person would point at on a cheek are in
#: the 5-15 range. Below about 4 the response is skin texture and compression.
DARK_CONTRAST_MIN = 4.5
#: ...and at most this large, as a fraction of face width, to count as localized.
#: About 8 mm on a face 140 mm wide. Anything bigger is an area, and the regional
#: detectors below report it as a diffuse finding instead.
BLOB_MAX_DIAMETER = 0.06
#: Below this diameter a dark follicular blob reads as a comedone rather than a
#: macule. An open comedone is roughly 1-2 mm across on a face about 140 mm wide.
COMEDONE_MAX_DIAMETER = 0.014
#: ...and at least this large, so a two-pixel speck of sensor noise is not a
#: lesion. About 1 mm on a face 140 mm wide. This is also roughly where the inner
#: blur attenuates a blob faster than the threshold can keep up, so it is a real
#: sensitivity floor, not only a filter: at a typical capture, where the face is
#: 500-600 px wide, lesions under about 1% of face width are not resolved at all.
BLOB_MIN_DIAMETER = 0.007
#: A floor in pixels as well, for small images.
BLOB_MIN_PIXELS = 8

#: A blob must be at least this much redder than its surround, in a* units.
#: Same reasoning as the dark threshold: lips, nostril rims and warm shading
#: produce small a* differences everywhere.
BLOB_RED_CONTRAST_MIN = 4.5

#: ...and this much LIGHTER than its surround, in L* units, to count as a pale
#: mark. These thresholds are read against the difference-of-Gaussians response,
#: which is always lower than the mark's true contrast - a 13 L* disc measures
#: about 11 here - so a threshold set at a plausible-looking contrast would
#: exclude most real pale marks. Hypopigmentation is also a quieter signal than
#: hyperpigmentation to begin with. What keeps the highlights out is the glare
#: test below, not this number; powder and sunscreen are not excluded at all,
#: and the finding says so.
LIGHT_CONTRAST_MIN = 5.5

#: Above BLOB_MAX_DIAMETER a dark area is no longer one lesion. Up to this
#: size, and if it is compact rather than a lighting gradient, it is reported
#: as a patch instead of being thrown away. 0.3 of a face width is about 4 cm.
PATCH_MAX_DIAMETER = 0.30
#: Filled fraction of its own bounding box. A real patch is a blob; a shading
#: artefact is a thin crescent that happens to span a large box.
PATCH_MIN_SOLIDITY = 0.45

#: Longer than this, relative to its width, and a component is a line not a spot.
STREAK_ELONGATION = 3.2
#: A line of redness this fine, and at least this long, may be a surface vessel.
#: A vessel is 0.1-0.3 mm wide on a face 140 mm across - well under one pixel at
#: a typical capture - so its width is not measurable here at all: anything
#: thinner than the inner blur measures as about the blur width (0.005 of face
#: width, or 0.013 at half peak). This cut-off is therefore set at roughly twice
#: that floor. It excludes things that are plainly too thick to be a vessel and
#: nothing finer, which is why the label stays "-like" and the confidence low.
VESSEL_MAX_WIDTH = 0.018
VESSEL_MIN_LENGTH = 0.030

#: Follicular openings: black-hat response at pore scale, as a fraction of a
#: subregion, and how far above the rest of the face it has to sit.
PORE_BLACKHAT_MIN = 2.5
PORE_AREA_MIN = 0.045

#: a* elevation over the face median that counts as redness, in a* units, for the
#: regional detector. Lower than the blob threshold because it is averaged over a
#: whole subregion rather than a handful of pixels.
RED_DELTA_MIN = 3.5
#: Fraction of a subregion that must be red before diffuse erythema is reported.
DIFFUSE_AREA_MIN = 0.20

#: Local L* standard deviation ratio over the face baseline for uneven pigment.
UNEVEN_RATIO_MIN = 1.35

#: High-frequency energy ratio over the face baseline for scaling.
SCALING_RATIO_MIN = 1.45

#: ...and the value at which a subregion is reported whatever the rest of the
#: face is doing. Measured over 159 subregions across the six sample faces: the
#: median subregion sits at 1.29 and the 90th percentile at 2.10, so this marks
#: roughly the top tenth of ordinary skin. It exists because the alternative -
#: reporting only what stands out from this face - cannot see a condition that
#: covers a whole forehead evenly. See `_standouts`.
TEXTURE_RATIO_STRONG = 2.2

#: And how much of that a neighbour needs. Skin conditions do not stop at the
#: boundaries of a map someone drew: a forehead covered in something covers the
#: upper forehead and the central forehead, and reporting only the one that
#: cleared the bar draws a mark over part of the area and calls it the whole.
#: So a subregion in the same anatomical region as a reported one, already most
#: of the way to the bar itself, is reported with it. Measured on the sample
#: face this was written for: the upper forehead reads 3.33 over 855 px of
#: visible skin, while the central forehead below it - 3147 px, the part a
#: person actually looks at - reads 2.09 and was being left out.
SUPPORT_FRACTION = 0.8

#: Specular highlight: very light and almost colourless.
SHINE_L_MIN = 86.0
SHINE_CHROMA_MAX = 10.0
SHINE_AREA_MIN = 0.18

#: How far above the rest of this face a subregion must sit before a regional
#: finding is reported, in robust standard deviations. See `_standouts`.
STANDOUT_SIGMA = 2.5

#: Under-eye darkening against the cheek baseline, in L* units.
PERIORBITAL_DELTA_MIN = 4.0


def masked_blur(channel: np.ndarray, sigma: float, mask: np.ndarray) -> np.ndarray:
    """Gaussian blur that only sees pixels inside the mask (normalized convolution).

    A plain blur drags the background in across the face outline: hair, a dark
    room or a bright window all sit a few pixels from the jaw and the temples,
    and the blurred step then reads as a large colour difference *inside* the
    face. Dividing by the blurred mask removes that step, so a lesion near the
    jawline is compared with jaw skin rather than with whatever was behind the
    head.
    """
    weights = (mask > 0).astype(np.float32)
    numerator = cv2.GaussianBlur(channel * weights, (0, 0), sigma)
    denominator = cv2.GaussianBlur(weights, (0, 0), sigma)
    return numerator / np.maximum(denominator, 1e-6)


@dataclass
class DetectionContext:
    image: ViewImage
    landmarks: list[Point]
    frame: FaceFrame
    region_map: RegionMap
    mask: np.ndarray                  # uint8 skin mask
    lab: np.ndarray                   # float32 H x W x 3
    #: From the quality pass, so a blurred or shadowed view damps confidence
    #: instead of producing confident nonsense.
    quality_factor: float
    shadowed: bool


def build_context(
    image: ViewImage,
    landmarks: list[Point],
    region_map: RegionMap,
    *,
    quality_factor: float = 1.0,
    shadowed: bool = False,
    yaw_deg: float = 0.0,
) -> DetectionContext:
    context = DetectionContext(
        image=image,
        landmarks=landmarks,
        frame=face_frame(landmarks, yaw_deg),
        region_map=region_map,
        mask=skin_mask(image, landmarks),
        lab=image.lab(),
        quality_factor=max(0.2, min(1.0, quality_factor)),
        shadowed=shadowed,
    )
    # The geometric mask is the face outline with the eyes, brows and lips cut
    # out. Hair over a forehead, a beard and a brow the ring missed are all
    # inside that outline, and every one of them reads as dark "lesions".
    context.mask[_hair_bearing(context)] = 0
    # Any boundary of the mask is a step in brightness, and a difference-of
    # -Gaussians reads a step as a dark line. The face outline is already pulled
    # in for that reason; what hair removal carves out needs the same margin, or
    # the edge of it comes back as a long "patch" down the side of a face.
    face_px = context.frame.width * image.width
    inset = max(3, int(round(face_px * 0.02)))
    context.mask = cv2.erode(
        context.mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (inset * 2 + 1,) * 2)
    )
    return context


#: Reference skin: subregions that are never hair, brow, lip or eye in any view.
#: The whole mask cannot be the reference, because hair inside it is exactly what
#: is being looked for, and it drags the reference towards itself.
REFERENCE_SKIN = frozenset({
    "left_central_cheek", "right_central_cheek", "left_upper_cheek", "right_upper_cheek",
    "left_lower_cheek", "right_lower_cheek",
    "nasal_bridge", "nasal_tip", "left_nasal_sidewall", "right_nasal_sidewall",
})

#: How far below the face's own skin a pixel must be to count as "not skin at
#: all", in L* units: the larger of a fixed drop and a multiple of this face's
#: own spread. A dark macule sits 5-20 below its surroundings; hair sits 30-60.
NON_SKIN_DROP = 18.0
NON_SKIN_SIGMAS = 3.5
#: ...or this far from the face's own colour, which catches background and
#: clothing inside the outline. Measured against *this* face's median, never
#: against a fixed idea of what skin looks like.
NON_SKIN_CHROMA = 26.0
#: A lesion is one dark thing in clear skin. Hair and stubble are many dark
#: things close together, so what is removed is the dense field, not each speck.
HAIR_DENSITY = 0.12
HAIR_SCALE = 0.045
#: Stubble: this far below the face's own skin, over this much of a window.
STUBBLE_DROP = 11.0
STUBBLE_DENSITY = 0.30
STUBBLE_SCALE = 0.040

#: Where hair is never looked for. A dense dark field on a forehead is probably
#: a fringe; the same field on a cheek is a birthmark, a bruise or a patch of
#: pigmentation, and losing those would be a worse failure than keeping the odd
#: strand. So the question is only asked where hair actually grows or falls:
#: the forehead and temples, the brows, the jaw, chin and mouth, the sides of
#: the face. A dark patch *there* can still be read as hair, and the report says
#: so in its limitations rather than pretending the two are separable.
NEVER_HAIR = frozenset({
    "left_upper_cheek", "left_central_cheek", "left_lower_cheek", "left_malar",
    "right_upper_cheek", "right_central_cheek", "right_lower_cheek", "right_malar",
    "nasal_bridge", "nasal_tip", "left_nasal_ala", "right_nasal_ala",
    "left_nasal_sidewall", "right_nasal_sidewall", "columella",
    "left_upper_eyelid", "right_upper_eyelid", "left_lower_eyelid", "right_lower_eyelid",
    "left_under_eye", "right_under_eye",
    "left_nasolabial_fold", "right_nasolabial_fold",
})


def _hair_bearing(context: DetectionContext) -> np.ndarray:
    """Pixels inside the face outline that are hair, beard or not skin at all.

    Threshold, then ask about density. Thresholding alone would eat a dark
    macule; the density test keeps anything that is dark on its own and removes
    only what is dark in company, which is what hair is.
    """
    lab = context.lab
    mask = context.mask > 0
    if int(mask.sum()) < 500:
        return np.zeros(mask.shape, dtype=bool)

    reference = np.zeros(mask.shape, dtype=bool)
    for sub, disc in _subregion_masks(context):
        if sub.id in REFERENCE_SKIN:
            reference |= disc
    reference &= mask
    if int(reference.sum()) < 400:
        reference = mask                       # a profile may show little of it

    lightness, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    skin_l = float(np.median(lightness[reference]))
    spread = float(np.median(np.abs(lightness[reference] - skin_l))) or 1.0
    skin_a = float(np.median(a[reference]))
    skin_b = float(np.median(b[reference]))

    face_px = context.frame.width * context.image.width
    chroma_off = np.sqrt((a - skin_a) ** 2 + (b - skin_b) ** 2) > NON_SKIN_CHROMA
    hair = (lightness < skin_l - max(NON_SKIN_DROP, NON_SKIN_SIGMAS * spread)) | chroma_off
    stubble = lightness < skin_l - max(STUBBLE_DROP, 2.0 * spread)

    def dense(candidate: np.ndarray, scale: float, threshold: float) -> np.ndarray:
        sigma = max(2.0, face_px * scale)
        return cv2.GaussianBlur((candidate & mask).astype(np.float32), (0, 0), sigma) > threshold

    found = dense(hair, HAIR_SCALE, HAIR_DENSITY) | dense(stubble, STUBBLE_SCALE, STUBBLE_DENSITY)

    # Hair thins out at its edge, where the density falls below the threshold
    # while the pixels are still hair. Grow the answer to cover that fringe, and
    # then some: a difference-of-Gaussians reads the boundary of any excluded
    # area as a dark line, so the boundary has to sit in hair, not on skin.
    grow = max(3, int(round(face_px * 0.022)))
    found = cv2.dilate(
        found.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow * 2 + 1,) * 2)
    ) > 0

    safe = np.zeros(mask.shape, dtype=bool)
    for sub, disc in _subregion_masks(context):
        if sub.id in NEVER_HAIR:
            safe |= disc
    return found & mask & ~safe


def detect_all(context: DetectionContext) -> list[Observation]:
    """Every detector, in one pass over one view."""
    observations: list[Observation] = []
    observations += detect_localized_lesions(context)
    observations += detect_regional_colour(context)
    observations += detect_regional_texture(context)
    observations += detect_periorbital_darkening(context)
    return observations


# ------------------------------------------------------------ localized blobs


#: How many measured positions one finding carries. A subregion with more marks
#: than this is a density, not a list of places, and the count still says so.
MAX_SPOTS = 24


def _spot(context: DetectionContext, centre: Point, diameter: float, assignment) -> Spot:
    """One measured mark, in the face frame rather than in this view's pixels."""
    u, v = context.frame.to_face_surface(centre)
    return Spot(
        u=round(max(-1.6, min(1.6, u)), 4),
        v=round(max(-0.3, min(1.4, v)), 4),
        diameter=round(min(1.0, diameter), 4),
        view_id=context.image.view_id,
        visibility=assignment.visibility,
    )


def detect_localized_lesions(context: DetectionContext) -> list[Observation]:
    """Discrete spots that differ from the skin immediately around them.

    Difference-of-Gaussians on L* finds things darker than their surround, and on
    a* finds things redder than their surround. The surround is local, a few
    lesion-widths across, so slow shading across the face does not register and
    uneven lighting produces far fewer false blobs than a global threshold would.
    """
    image = context.image
    face_px = context.frame.width * image.width
    if face_px < 80:
        return []

    skin = context.mask > 0
    lightness = context.lab[..., 0]
    redness = context.lab[..., 1]

    # The band has to span the whole lesion size range: the outer blur must be
    # wider than the largest lesion the detector will accept, or a lesion at the
    # top of that range blurs into its own surround and the response collapses.
    small = max(1.0, face_px * 0.005)
    large = max(small * 3.0, face_px * (BLOB_MAX_DIAMETER + 0.01))

    def dog(channel: np.ndarray) -> np.ndarray:
        return masked_blur(channel, small, context.mask) - masked_blur(channel, large, context.mask)

    chroma = np.sqrt(context.lab[..., 1] ** 2 + context.lab[..., 2] ** 2)
    #: A specular highlight is lighter than everything around it and almost
    #: colourless. Without cutting those out, every shiny nose becomes a field
    #: of "lighter marks", so the light detector never looks at them.
    glare = (lightness > SHINE_L_MIN) & (chroma < SHINE_CHROMA_MAX)

    dark = -dog(lightness)          # positive where darker than the surround
    light = dog(lightness)          # positive where lighter than the surround
    red = dog(redness)              # positive where redder than the surround
    dark[~skin] = 0
    red[~skin] = 0
    light[~skin | glare] = 0

    found: list[tuple[str, Point, float, float, float, tuple[float, float, float, float]]] = []
    patches: list[tuple[Point, float, float, float, tuple[float, float, float, float]]] = []
    streaks: list[tuple[Point, float, float, float, tuple[float, float, float, float]]] = []
    for kind, response, threshold in (
        ("dark", dark, DARK_CONTRAST_MIN),
        ("red", red, BLOB_RED_CONTRAST_MIN),
        ("light", light, LIGHT_CONTRAST_MIN),
    ):
        binary = (response > threshold).astype(np.uint8)
        if binary.sum() == 0:
            continue
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            if area < BLOB_MIN_PIXELS:
                continue
            component = labels[y:y + h, x:x + w] == index
            window = response[y:y + h, x:x + w]
            contrast = float(window[component].mean())
            # Measure the extent where the response is half its own peak, not
            # where it crosses the detection threshold. A blurred edge crosses
            # half its height at the true edge whatever the contrast, while the
            # threshold crossing sits outside a strong lesion and inside a faint
            # one - which silently shrank every faint mark below the size floor.
            peak = float(window[component].max())
            inner_y, inner_x = np.nonzero((window >= peak / 2.0) & component)
            if inner_x.size == 0:
                continue
            inner_w = int(inner_x.max() - inner_x.min()) + 1
            inner_h = int(inner_y.max() - inner_y.min()) + 1
            diameter = max(inner_w, inner_h) / face_px
            if diameter < BLOB_MIN_DIAMETER:
                continue                      # too small to be anything but noise
            cx, cy = centroids[index]
            centre = (cx / image.width, cy / image.height)
            box = (
                x / image.width, y / image.height,
                (x + w) / image.width, (y + h) / image.height,
            )
            # Shape is read from the same half-peak extent as the size, for the
            # same reason: a 3 px line measures 9 px wide at the threshold.
            elongation = max(inner_w, inner_h) / max(min(inner_w, inner_h), 1)
            solidity = float(area) / float(max(w * h, 1))

            if min(w, h) == 0 or elongation > STREAK_ELONGATION:
                # Long and thin. Hair and eyelashes look like this, and so do
                # surface vessels; only a red one that is also fine enough to be
                # a vessel is kept, and it is kept as a separate, weaker claim.
                if (
                    kind == "red"
                    and min(inner_w, inner_h) / face_px <= VESSEL_MAX_WIDTH
                    and max(inner_w, inner_h) / face_px >= VESSEL_MIN_LENGTH
                ):
                    streaks.append((centre, diameter, contrast, float(area), box))
                continue
            if diameter > BLOB_MAX_DIAMETER:
                # Too big to be one lesion, but a compact dark area that stands
                # out from the skin around it is a finding in its own right -
                # and dropping it, as this detector used to, lost exactly the
                # confluent patches that matter most.
                if (
                    kind == "dark"
                    and diameter <= PATCH_MAX_DIAMETER
                    and solidity >= PATCH_MIN_SOLIDITY
                    and elongation <= 3.0
                ):
                    patches.append((centre, diameter, contrast, float(area), box))
                continue

            found.append((kind, centre, diameter, contrast, float(area), box))

    # Group into (subregion, label) buckets. Counting per subregion is what the
    # report carries; individual blob identities are not stable enough to publish.
    buckets: dict[tuple[str, str], dict] = {}
    for kind, centre, diameter, contrast, area, box in found:
        assignment = assign_point(
            centre, image.view_id, context.landmarks, context.frame, context.region_map
        )
        if assignment is None:
            continue                          # on the face but in no subregion: not placed
        ontology_id, classification = _label_blob(kind, diameter, contrast, assignment.subregion_id)
        key = (assignment.subregion_id, ontology_id)
        bucket = buckets.setdefault(
            key,
            {
                "count": 0, "boxes": [], "contrast": [], "diameter": [],
                "localization": [], "spots": [], "classification": classification,
            },
        )
        bucket["count"] += 1
        if len(bucket["boxes"]) < 12:
            bucket["boxes"].append(box)
        bucket["contrast"].append(abs(contrast))
        bucket["diameter"].append(diameter)
        bucket["localization"].append(assignment.localization_confidence)
        bucket["spots"].append(_spot(context, centre, diameter, assignment))

    observations: list[Observation] = []
    for (subregion_id, ontology_id), bucket in buckets.items():
        mean_contrast = float(np.mean(bucket["contrast"]))
        mean_diameter = float(np.mean(bucket["diameter"]))
        # More contrast and more lesions agreeing raises detection confidence;
        # a poor view lowers it. Capped well below 1: this is a heuristic.
        detection = _squash(mean_contrast / 9.0) * context.quality_factor
        detection = min(0.82, detection * (1.0 + min(bucket["count"], 6) * 0.03))
        observations.append(
            Observation(
                view_id=image.view_id,
                ontology_id=ontology_id,
                subregion_id=subregion_id,
                distribution=Distribution.LOCALIZED,
                count=bucket["count"],
                boxes=bucket["boxes"],
                spots=bucket["spots"][:MAX_SPOTS],
                detection_confidence=round(detection, 3),
                segmentation_confidence=round(min(0.7, detection * 0.85), 3),
                classification_confidence=round(bucket["classification"] * context.quality_factor, 3),
                localization_confidence=round(float(np.mean(bucket["localization"])), 3),
                measures={
                    "mean_contrast": round(mean_contrast, 2),
                    "mean_diameter_face_widths": round(mean_diameter, 4),
                },
                notes=[],
            )
        )

    skin_px = float(skin.sum()) or 1.0
    observations += _patch_observations(context, patches, skin_px)
    observations += _vessel_observations(context, streaks)
    return observations


def _patch_observations(context: DetectionContext, patches: list, skin_px: float) -> list[Observation]:
    """Compact dark areas too large to be one lesion.

    ``skin_px`` is the whole face, and is only the fallback denominator. The area
    is reported as a fraction of the subregion the patch sits in, because that is
    what every other area in this report means and what the severity bands were
    written against. Measured against the whole face a patch covering half a
    cheek reads as 2%, which is both wrong to a reader and permanently "minimal".
    """
    image = context.image
    skin = context.mask > 0
    subregion_px = {
        sub.id: float((mask & skin).sum()) for sub, mask in _subregion_masks(context)
    }
    grouped: dict[str, dict] = {}
    for centre, diameter, contrast, area, box in patches:
        assignment = assign_point(
            centre, image.view_id, context.landmarks, context.frame, context.region_map
        )
        if assignment is None:
            continue
        bucket = grouped.setdefault(
            assignment.subregion_id,
            {"area": 0.0, "contrast": [], "diameter": [], "boxes": [],
             "localization": [], "spots": []},
        )
        bucket["area"] += area
        bucket["contrast"].append(abs(contrast))
        bucket["diameter"].append(diameter)
        bucket["localization"].append(assignment.localization_confidence)
        bucket["spots"].append(_spot(context, centre, diameter, assignment))
        if len(bucket["boxes"]) < 4:
            bucket["boxes"].append(box)

    observations = []
    for subregion_id, bucket in grouped.items():
        contrast = float(np.mean(bucket["contrast"]))
        detection = min(0.74, _squash(contrast / 9.0) * context.quality_factor)
        observations.append(
            Observation(
                view_id=image.view_id,
                ontology_id="pigmented_patch",
                subregion_id=subregion_id,
                distribution=Distribution.DIFFUSE,
                area_fraction=round(
                    min(1.0, bucket["area"] / max(subregion_px.get(subregion_id, 0.0), skin_px * 0.01)),
                    4,
                ),
                boxes=bucket["boxes"],
                spots=bucket["spots"][:MAX_SPOTS],
                detection_confidence=round(detection, 3),
                segmentation_confidence=round(detection * 0.8, 3),
                classification_confidence=round(0.4 * context.quality_factor, 3),
                localization_confidence=round(float(np.mean(bucket["localization"])), 3),
                measures={
                    "mean_contrast": round(contrast, 2),
                    "mean_diameter_face_widths": round(float(np.mean(bucket["diameter"])), 4),
                },
            )
        )
    return observations


def _vessel_observations(context: DetectionContext, streaks: list) -> list[Observation]:
    """Fine red lines: possibly surface vessels, possibly a crease or a hair."""
    image = context.image
    grouped: dict[str, dict] = {}
    for centre, length, contrast, _area, box in streaks:
        assignment = assign_point(
            centre, image.view_id, context.landmarks, context.frame, context.region_map
        )
        if assignment is None:
            continue
        bucket = grouped.setdefault(
            assignment.subregion_id,
            {"count": 0, "contrast": [], "boxes": [], "localization": [], "spots": []},
        )
        bucket["count"] += 1
        bucket["contrast"].append(abs(contrast))
        bucket["localization"].append(assignment.localization_confidence)
        # For a line the measured extent is its length, which is what should be
        # drawn: a vessel marked as a dot would understate it.
        bucket["spots"].append(_spot(context, centre, length, assignment))
        if len(bucket["boxes"]) < 8:
            bucket["boxes"].append(box)

    observations = []
    for subregion_id, bucket in grouped.items():
        contrast = float(np.mean(bucket["contrast"]))
        # Deliberately capped low. At this resolution a vessel and a fine
        # crease catching warm light are the same few pixels.
        detection = min(0.5, _squash(contrast / 12.0) * context.quality_factor)
        observations.append(
            Observation(
                view_id=image.view_id,
                ontology_id="telangiectasia_like",
                subregion_id=subregion_id,
                distribution=Distribution.LOCALIZED,
                count=bucket["count"],
                boxes=bucket["boxes"],
                spots=bucket["spots"][:MAX_SPOTS],
                detection_confidence=round(detection, 3),
                segmentation_confidence=round(detection * 0.6, 3),
                classification_confidence=round(0.24 * context.quality_factor, 3),
                localization_confidence=round(float(np.mean(bucket["localization"])), 3),
                measures={"mean_contrast": round(contrast, 2)},
                notes=["Measured as a fine red line. A vessel is below this resolution; "
                       "a crease or a stray hair can look the same."],
            )
        )
    return observations


def _label_blob(kind: str, diameter: float, contrast: float, subregion_id: str) -> tuple[str, float]:
    """Pick the most specific ontology id the measurement actually supports.

    Returns (ontology_id, classification confidence). The confidences are low on
    purpose: colour and size separate these groups only weakly.
    """
    sebaceous = subregion_id.startswith(("nasal", "left_nasal", "right_nasal")) or subregion_id in {
        "central_forehead", "upper_forehead", "left_forehead", "right_forehead",
        "central_chin", "left_chin", "right_chin", "glabella",
    }
    if kind == "dark":
        if diameter <= COMEDONE_MAX_DIAMETER and sebaceous:
            return ("open_comedone_like", 0.42)
        # A photograph cannot say why a mark is dark, so the neutral label is the
        # honest one and post-inflammatory pigment is one differential among several.
        return ("pigmented_macule", 0.5)
    if kind == "light":
        # Likewise for pale marks: lighter than the skin around it is the
        # measurement; why it is lighter is not in the photograph.
        return ("hypopigmented_macule", 0.34)
    # kind == "red"
    if contrast >= BLOB_RED_CONTRAST_MIN * 1.6:
        return ("papule_like", 0.44)
    return ("post_inflammatory_erythema", 0.38)


# ------------------------------------------------------- per-subregion colour


def detect_regional_colour(context: DetectionContext) -> list[Observation]:
    """Diffuse redness and uneven pigmentation, one subregion at a time.

    Measured everywhere first, reported only where a subregion stands out from
    the rest of this face.
    """
    observations: list[Observation] = []
    lightness = context.lab[..., 0]
    redness = context.lab[..., 1]
    skin = context.mask > 0
    if skin.sum() < 500:
        return []
    baseline_red = float(np.median(redness[skin]))
    baseline_sd = float(np.std(lightness[skin])) or 1.0

    measured: dict[str, tuple] = {}
    red_values: dict[str, float] = {}
    uneven_values: dict[str, float] = {}
    for sub, region_mask in _subregion_masks(context):
        pixels = region_mask & skin
        if int(pixels.sum()) < 150:
            continue
        delta = redness[pixels] - baseline_red
        red_fraction = float((delta > RED_DELTA_MIN).mean())
        intensity = float(delta[delta > RED_DELTA_MIN].mean()) if red_fraction > 0 else 0.0
        ratio = float(np.std(lightness[pixels])) / baseline_sd
        measured[sub.id] = (pixels, red_fraction, intensity, ratio)
        red_values[sub.id] = red_fraction
        uneven_values[sub.id] = ratio

    red_standouts = _standouts(red_values, DIFFUSE_AREA_MIN)
    uneven_standouts = _standouts(uneven_values, UNEVEN_RATIO_MIN)

    for subregion_id, (pixels, red_fraction, intensity, ratio) in measured.items():
        sub = context.region_map.subregion(subregion_id)

        # --- diffuse erythema ---
        if subregion_id in red_standouts:
            detection = min(0.78, _squash(intensity / 8.0) * context.quality_factor)
            observations.append(
                Observation(
                    view_id=context.image.view_id,
                    ontology_id="diffuse_erythema",
                    subregion_id=sub.id,
                    distribution=Distribution.DIFFUSE,
                    area_fraction=round(red_fraction, 3),
                    boxes=[_mask_box(pixels, context.image)],
                    detection_confidence=round(detection, 3),
                    segmentation_confidence=round(detection * 0.8, 3),
                    classification_confidence=round(0.52 * context.quality_factor, 3),
                    localization_confidence=0.9,
                    measures={
                        "red_delta": round(intensity, 2),
                        "area_fraction": round(red_fraction, 3),
                    },
                )
            )

        # --- uneven pigmentation: local variation above the face's own baseline ---
        if subregion_id in uneven_standouts:
            detection = min(0.7, _squash((ratio - 1.0) / 0.9) * context.quality_factor)
            observations.append(
                Observation(
                    view_id=context.image.view_id,
                    ontology_id="uneven_pigmentation",
                    subregion_id=sub.id,
                    distribution=Distribution.DIFFUSE,
                    area_fraction=round(min(1.0, (ratio - 1.0) / 1.5), 3),
                    boxes=[_mask_box(pixels, context.image)],
                    detection_confidence=round(detection, 3),
                    segmentation_confidence=round(detection * 0.7, 3),
                    classification_confidence=round(0.4 * context.quality_factor, 3),
                    localization_confidence=0.9,
                    measures={"lightness_sd_ratio": round(ratio, 3)},
                )
            )
    return observations


# ------------------------------------------------------ per-subregion texture


#: Lashes and brow hair dominate the high-frequency signal in these subregions,
#: so "scaling" measured there is hair, not skin. They stay valid targets for
#: colour findings; only the texture detector skips them.
HAIR_PRONE_SUBREGIONS = frozenset({
    "left_upper_eyelid", "right_upper_eyelid", "left_lower_eyelid", "right_lower_eyelid",
    "left_eyebrow_region", "right_eyebrow_region",
})


def detect_regional_texture(context: DetectionContext) -> list[Observation]:
    """Scaling and surface shine.

    Both are reported as observations about the photograph's surface, which is
    what they are. Scaling cannot be told from powder or product residue, and
    shine cannot be told from a reflection; the ontology entries say so and the
    report carries those limitations through.
    """
    observations: list[Observation] = []
    lightness = context.lab[..., 0]
    chroma = np.sqrt(context.lab[..., 1] ** 2 + context.lab[..., 2] ** 2)
    skin = context.mask > 0
    if skin.sum() < 500:
        return []

    # High-frequency energy: the residual after a small blur.
    face_px = context.frame.width * context.image.width
    sigma = max(1.0, face_px * 0.004)
    high_frequency = np.abs(lightness - masked_blur(lightness, sigma, context.mask))
    baseline_hf = float(np.median(high_frequency[skin])) or 1e-6

    # A second scale, recorded but not thresholded. The fine measure above is
    # the one that is calibrated, and it is the one that decides; this band -
    # roughly a follicle wide - says whether what raised it is at the scale of a
    # flake or at the scale of a bump. It is a hint for a reader, never a claim:
    # a photograph lit from the front cannot tell a raised bump from a flat
    # rough patch, and the ontology entry says exactly that.
    relief = np.abs(
        masked_blur(lightness, sigma, context.mask)
        - masked_blur(lightness, max(2.0, face_px * 0.014), context.mask)
    )
    baseline_relief = float(np.median(relief[skin])) or 1e-6

    # Follicular openings: a black-hat at pore scale keeps small dark dips and
    # ignores everything larger, so a pore-dense nose separates from a smooth
    # cheek. One opening is at or below the resolution of a normal photograph,
    # which is why this is reported as a density over an area and never as a
    # count of pores.
    pore_px = max(2, int(round(face_px * 0.006)) | 1)
    blackhat = cv2.morphologyEx(
        lightness, cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pore_px, pore_px)),
    )

    measured: dict[str, tuple] = {}
    scaling_values: dict[str, float] = {}
    shine_values: dict[str, float] = {}
    pore_values: dict[str, float] = {}
    for sub, region_mask in _subregion_masks(context):
        if sub.id in HAIR_PRONE_SUBREGIONS:
            continue
        pixels = region_mask & skin
        if int(pixels.sum()) < 150:
            continue
        ratio = float(np.mean(high_frequency[pixels])) / baseline_hf
        relief_ratio = float(np.mean(relief[pixels])) / baseline_relief
        shine = (lightness > SHINE_L_MIN) & (chroma < SHINE_CHROMA_MAX) & pixels
        shine_fraction = float(shine.sum()) / float(pixels.sum())
        pores = (blackhat > PORE_BLACKHAT_MIN) & pixels
        pore_fraction = float(pores.sum()) / float(pixels.sum())
        measured[sub.id] = (pixels, ratio, relief_ratio, shine, shine_fraction, pores, pore_fraction)
        scaling_values[sub.id] = ratio
        shine_values[sub.id] = shine_fraction
        pore_values[sub.id] = pore_fraction

    scaling_standouts = _with_neighbours(
        _standouts(scaling_values, SCALING_RATIO_MIN, TEXTURE_RATIO_STRONG),
        scaling_values,
        context.region_map,
        TEXTURE_RATIO_STRONG * SUPPORT_FRACTION,
    )
    shine_standouts = _standouts(shine_values, SHINE_AREA_MIN)
    pore_standouts = _standouts(pore_values, PORE_AREA_MIN)

    for subregion_id, (
        pixels, ratio, relief_ratio, shine, shine_fraction, pores, pore_fraction
    ) in measured.items():
        sub = context.region_map.subregion(subregion_id)

        if subregion_id in pore_standouts:
            detection = min(0.66, _squash(pore_fraction / 0.12) * context.quality_factor)
            observations.append(
                Observation(
                    view_id=context.image.view_id,
                    ontology_id="enlarged_pores",
                    subregion_id=sub.id,
                    distribution=Distribution.DIFFUSE,
                    area_fraction=round(pore_fraction, 3),
                    boxes=[_mask_box(pixels, context.image)],
                    detection_confidence=round(detection, 3),
                    segmentation_confidence=round(detection * 0.6, 3),
                    classification_confidence=round(0.3 * context.quality_factor, 3),
                    localization_confidence=0.9,
                    measures={"pore_area_fraction": round(pore_fraction, 4)},
                    notes=["A density over an area, not a count. One opening is at or below "
                           "the resolution of a normal photograph."],
                )
            )

        if subregion_id in scaling_standouts:
            detection = min(0.72, _squash((ratio - 1.0) / 1.1) * context.quality_factor)
            observations.append(
                Observation(
                    view_id=context.image.view_id,
                    ontology_id="uneven_surface_texture",
                    subregion_id=sub.id,
                    distribution=Distribution.DIFFUSE,
                    area_fraction=round(min(1.0, (ratio - 1.0) / 1.8), 3),
                    boxes=[_mask_box(pixels, context.image)],
                    detection_confidence=round(detection, 3),
                    segmentation_confidence=round(detection * 0.7, 3),
                    classification_confidence=round(0.36 * context.quality_factor, 3),
                    localization_confidence=0.9,
                    measures={
                        "high_frequency_ratio": round(ratio, 3),
                        "follicular_relief_ratio": round(relief_ratio, 3),
                    },
                )
            )

        if subregion_id in shine_standouts:
            detection = min(0.75, _squash(shine_fraction / 0.45) * context.quality_factor)
            observations.append(
                Observation(
                    view_id=context.image.view_id,
                    ontology_id="sebum_shine",
                    subregion_id=sub.id,
                    distribution=Distribution.DIFFUSE,
                    area_fraction=round(shine_fraction, 3),
                    boxes=[_mask_box(shine, context.image)],
                    detection_confidence=round(detection, 3),
                    segmentation_confidence=round(detection * 0.85, 3),
                    classification_confidence=round(0.5 * context.quality_factor, 3),
                    localization_confidence=0.92,
                    measures={"shine_area_fraction": round(shine_fraction, 3)},
                )
            )
    return observations


# ------------------------------------------------------------- under the eyes


def detect_periorbital_darkening(context: DetectionContext) -> list[Observation]:
    """Under-eye darkening against that side's own cheek.

    Compared with the cheek on the same side, not with the whole face, so uneven
    side-to-side lighting does not create the finding. When the quality pass
    flagged strong shadows the observation is still emitted, with a note, and the
    report turns it into "could not assess reliably" rather than dropping it.
    """
    observations: list[Observation] = []
    lightness = context.lab[..., 0]
    skin = context.mask > 0
    masks = dict(_subregion_masks(context, as_dict=True))

    for side in ("left", "right"):
        under = masks.get(f"{side}_under_eye")
        cheek = masks.get(f"{side}_upper_cheek")
        if under is None or cheek is None:
            continue
        under_pixels = under & skin
        cheek_pixels = cheek & skin
        if int(under_pixels.sum()) < 100 or int(cheek_pixels.sum()) < 150:
            continue
        delta = float(np.median(lightness[cheek_pixels]) - np.median(lightness[under_pixels]))
        if delta < PERIORBITAL_DELTA_MIN:
            continue
        detection = min(0.68, _squash(delta / 10.0) * context.quality_factor)
        notes = []
        if context.shadowed:
            notes.append(
                "Strong shadows were flagged in this view. Orbital-rim shadow and pigment cannot be "
                "separated here."
            )
        observations.append(
            Observation(
                view_id=context.image.view_id,
                ontology_id="periorbital_hyperpigmentation",
                subregion_id=f"{side}_under_eye",
                distribution=Distribution.DIFFUSE,
                area_fraction=None,
                boxes=[_mask_box(under_pixels, context.image)],
                detection_confidence=round(detection, 3),
                segmentation_confidence=None,
                classification_confidence=round(0.3 * context.quality_factor, 3),
                localization_confidence=0.9,
                measures={"lightness_delta_vs_cheek": round(delta, 2)},
                notes=notes,
            )
        )
    return observations


# ------------------------------------------------------------------- helpers


def _subregion_masks(context: DetectionContext, as_dict: bool = False):
    """A disc mask per subregion visible in this view."""
    shape = context.image.rgb.shape[:2]
    face_px = context.frame.width * context.image.width
    for sub in context.region_map.for_view(context.image.view_id):
        centre = anchor_image_point(sub, context.landmarks, context.frame)
        centre_px = context.image.to_pixels(centre)
        radius_px = sub.radius * face_px / 2.0
        mask = np.zeros(shape, dtype=np.uint8)
        cv2.circle(mask, centre_px, max(2, int(round(radius_px))), 255, -1)
        boolean = mask > 0
        yield (sub.id, boolean) if as_dict else (sub, boolean)


def _mask_box(mask: np.ndarray, image: ViewImage) -> tuple[float, float, float, float]:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return (0.0, 0.0, 0.0, 0.0)
    return (
        float(xs.min()) / image.width,
        float(ys.min()) / image.height,
        float(xs.max() + 1) / image.width,
        float(ys.max() + 1) / image.height,
    )


def _standouts(
    values: dict[str, float], absolute_minimum: float, strong: float | None = None
) -> set[str]:
    """Which subregions stand out from the rest of *this* face.

    A regional detector measures the same quantity in every subregion, and on a
    real photograph almost all of them clear a fixed threshold: skin has texture,
    faces have colour, and compression adds both. Reporting every subregion that
    crosses a constant is how a prototype ends up announcing seventy findings and
    saying nothing.

    So a subregion has to clear the fixed floor *and* sit well above the rest of
    this face, measured with a median and a median absolute deviation so that a
    few genuinely affected subregions cannot drag the baseline up after
    themselves. That is the same "differs from the skin around it" principle the
    lesion detector uses, applied one level up.

    And one way out of it, because that principle has a blind spot worth naming:
    a face affected *evenly* stands out from nothing. A forehead covered in
    bumps from the brows to the hairline raises every forehead subregion
    together, so each one looks ordinary beside the others and the whole thing
    goes unreported - the one failure a reader would call obvious. `strong` is
    the way out: a measurement that high is reported whatever the rest of the
    face does. It has to be set from faces, not from this face, so only a
    detector with that calibration behind it passes one.
    """
    strongly = {k for k, v in values.items() if strong is not None and v >= strong}
    if len(values) < 6:
        return strongly | {k for k, v in values.items() if v >= absolute_minimum}
    series = np.array(list(values.values()), dtype=np.float64)
    median = float(np.median(series))
    # 1.4826 puts the MAD on the same scale as a standard deviation for normal data.
    mad = float(np.median(np.abs(series - median))) * 1.4826
    # When most subregions measure zero the MAD collapses to zero and the fixed
    # floor would pass every remaining subregion, which is how a whole lower face
    # gets reported as erythema. The percentile term keeps the cutoff meaningful
    # in that case: a regional finding marks where this face is *most* affected,
    # not everywhere it is affected at all, and the report says so.
    cutoff = max(absolute_minimum, median + STANDOUT_SIGMA * mad, float(np.percentile(series, 85)))
    return strongly | {key for key, value in values.items() if value >= cutoff}


#: The fewest visible skin pixels a subregion can have and still be measured.
#: The regional detectors have always skipped below this; what is new is that
#: the report is told, so a subregion hair was covering is reported as not
#: assessed rather than quietly as clear.
MIN_MEASURABLE_PIXELS = 150


def measurable_subregions(context: DetectionContext) -> set[str]:
    """Which subregions this view actually sees enough skin in to judge.

    Not the same question as "does this view face that subregion", which is
    geometry and was the only test before. A forehead is facing the camera with
    a fringe over it, and the difference between those two questions is the
    difference between "nothing was found there" and "nothing was looked at".
    """
    skin = context.mask > 0
    return {
        sub.id
        for sub, region_mask in _subregion_masks(context)
        if int((region_mask & skin).sum()) >= MIN_MEASURABLE_PIXELS
    }


def _with_neighbours(
    chosen: set[str], values: dict[str, float], region_map: RegionMap, floor: float
) -> set[str]:
    """Extend a set of reported subregions over the ones beside them.

    Only within the same anatomical region - a forehead spreads across the
    forehead, never onto a cheek - and only to a subregion that is already most
    of the way to being reported on its own. One pass, not a flood fill: this is
    "the rest of the area that looks like this", not "everywhere the condition
    might have reached".
    """
    if not chosen:
        return chosen
    region_of = {sub.id: sub.region_id for sub in region_map.subregions}
    regions = {region_of.get(subregion_id) for subregion_id in chosen}
    return chosen | {
        subregion_id
        for subregion_id, value in values.items()
        if value >= floor and region_of.get(subregion_id) in regions
    }


def _squash(value: float) -> float:
    """Map a non-negative measurement onto (0, 1) without ever reaching 1."""
    return float(1.0 - np.exp(-max(0.0, value)))


def subregion_of(region_map: RegionMap, subregion_id: str) -> Subregion | None:
    return region_map.subregion(subregion_id)
