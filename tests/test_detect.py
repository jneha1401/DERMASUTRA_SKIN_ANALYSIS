"""The detectors, against synthetic faces whose ground truth is known."""

from __future__ import annotations

import cv2
import numpy as np

from skin.detect import (
    build_context,
    detect_all,
    detect_localized_lesions,
    detect_regional_colour,
    detect_regional_texture,
)
from skin.report import DIFFERENTIALS
from skin.regions import anchor_image_point, face_frame, load_region_map
from skin.schemas import Distribution


def context_for(image, landmarks, **kwargs):
    return build_context(image, landmarks, load_region_map(), **kwargs)


def anchor_of(subregion_id: str, landmarks):
    region_map = load_region_map()
    frame = face_frame(landmarks)
    return anchor_image_point(region_map.subregion(subregion_id), landmarks, frame)


def test_plain_skin_produces_no_lesions(synthetic_face, frontal_landmarks):
    """The most important negative: an even face must not invent findings."""
    image = synthetic_face()
    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    assert observations == []


def test_a_dark_spot_is_found_in_the_subregion_it_was_painted_in(
    synthetic_face, frontal_landmarks, paint
):
    image = synthetic_face()
    paint(image, anchor_of("left_central_cheek", frontal_landmarks), 0.006, (120, 86, 74))

    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    assert len(observations) == 1
    found = observations[0]
    assert found.subregion_id == "left_central_cheek"
    assert found.distribution is Distribution.LOCALIZED
    assert found.count == 1
    assert 0.0 < found.detection_confidence < 1.0


def test_sides_are_not_mirrored(synthetic_face, frontal_landmarks, paint):
    """A spot painted on the subject's right must not be reported on their left."""
    image = synthetic_face()
    paint(image, anchor_of("right_central_cheek", frontal_landmarks), 0.006, (120, 86, 74))
    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    assert [o.subregion_id for o in observations] == ["right_central_cheek"]


def test_several_spots_in_one_subregion_are_counted(synthetic_face, frontal_landmarks, paint):
    image = synthetic_face()
    centre = anchor_of("central_forehead", frontal_landmarks)
    for offset in (-0.025, 0.0, 0.025):
        paint(image, (centre[0] + offset, centre[1]), 0.005, (120, 86, 74))
    observations = [
        o for o in detect_localized_lesions(context_for(image, frontal_landmarks))
        if o.subregion_id == "central_forehead"
    ]
    assert len(observations) == 1
    assert observations[0].count == 3


def test_a_tiny_dark_speck_in_a_sebaceous_site_reads_as_a_comedone(
    synthetic_face, frontal_landmarks, paint
):
    image = synthetic_face()
    # The face spans about 550 px of this 900 px frame, so a 0.0035 radius is a
    # 6 px speck: about 1.6 mm on a 140 mm face, which is comedone-sized. Much
    # below this is unresolvable, and much above it is a macule, not a comedone.
    paint(image, anchor_of("nasal_tip", frontal_landmarks), 0.0035, (96, 70, 60))
    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    here = [o for o in observations if o.subregion_id == "nasal_tip"]
    assert here
    assert here[0].ontology_id == "open_comedone_like"


def test_a_larger_flat_dark_mark_reads_as_pigmentation_not_a_comedone(
    synthetic_face, frontal_landmarks, paint
):
    image = synthetic_face()
    paint(image, anchor_of("left_lower_cheek", frontal_landmarks), 0.012, (150, 110, 95))
    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    here = [o for o in observations if o.subregion_id == "left_lower_cheek"]
    assert here
    # Neutral by design: a photograph cannot say why a mark is dark.
    assert "pigmented_macule" in {o.ontology_id for o in here}
    assert "open_comedone_like" not in {o.ontology_id for o in here}


def test_a_red_spot_is_labelled_from_the_red_channel(synthetic_face, frontal_landmarks, paint):
    image = synthetic_face()
    paint(image, anchor_of("left_jawline", frontal_landmarks), 0.007, (214, 108, 96))
    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    here = [o for o in observations if o.subregion_id == "left_jawline"]
    assert here
    assert {"papule_like", "post_inflammatory_erythema"} & {o.ontology_id for o in here}


def test_eyes_and_lips_are_not_reported_as_lesions(synthetic_face, frontal_landmarks):
    """Dark eyes and red lips are in every face. Left in, they are "findings" in
    every single photograph, so the skin mask must cut them out."""
    import cv2

    from skin.regions import LEFT_EYE_RING, LIPS_RING, polygon

    image = synthetic_face()
    for ring, colour in ((LEFT_EYE_RING, (30, 26, 24)), (LIPS_RING, (190, 70, 80))):
        points = np.array(
            [image.to_pixels(p) for p in polygon(ring, frontal_landmarks)], dtype=np.int32
        )
        cv2.fillPoly(image.rgb, [points], colour)

    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    reported = {o.subregion_id for o in observations}
    assert not (reported & {"left_upper_eyelid", "left_lower_eyelid", "upper_lip_area", "lower_lip_area"})


def test_a_red_patch_becomes_diffuse_erythema_not_a_lesion(
    synthetic_face, frontal_landmarks, paint
):
    image = synthetic_face()
    paint(image, anchor_of("left_malar", frontal_landmarks), 0.055, (224, 150, 140))

    colour = detect_regional_colour(context_for(image, frontal_landmarks))
    erythema = [o for o in colour if o.ontology_id == "diffuse_erythema"]
    assert erythema
    # Subregions overlap by design, so a patch can register in more than one.
    # What matters is that it is on the correct side and reported as an area.
    hit = {o.subregion_id for o in erythema}
    assert "left_malar" in hit or hit <= {"left_malar", "left_upper_cheek", "left_central_cheek"}
    assert all(not s.startswith("right_") for s in hit)
    assert all(o.distribution is Distribution.DIFFUSE for o in erythema)
    assert max(o.area_fraction for o in erythema) > 0.1


def test_a_poor_view_lowers_confidence_without_hiding_the_finding(
    synthetic_face, frontal_landmarks, paint
):
    image = synthetic_face()
    paint(image, anchor_of("left_central_cheek", frontal_landmarks), 0.006, (120, 86, 74))

    pick = lambda obs: next(o for o in obs if o.subregion_id == "left_central_cheek")
    good = pick(detect_localized_lesions(context_for(image, frontal_landmarks, quality_factor=1.0)))
    poor = pick(detect_localized_lesions(context_for(image, frontal_landmarks, quality_factor=0.4)))
    assert poor.count == good.count
    assert poor.detection_confidence < good.detection_confidence


def test_shadow_flag_attaches_a_note_to_under_eye_darkening(
    synthetic_face, frontal_landmarks, paint
):
    image = synthetic_face()
    paint(image, anchor_of("left_under_eye", frontal_landmarks), 0.035, (150, 118, 104))

    flagged = detect_all(context_for(image, frontal_landmarks, shadowed=True))
    periorbital = [o for o in flagged if o.ontology_id == "periorbital_hyperpigmentation"]
    assert periorbital
    assert any("shadow" in note.lower() for note in periorbital[0].notes)


def test_no_confidence_ever_reaches_one(synthetic_face, frontal_landmarks, paint):
    """These are heuristics. Certainty is not available to them."""
    image = synthetic_face()
    paint(image, anchor_of("left_central_cheek", frontal_landmarks), 0.008, (20, 14, 12))
    for observation in detect_all(context_for(image, frontal_landmarks)):
        for value in (
            observation.detection_confidence,
            observation.classification_confidence,
            observation.segmentation_confidence,
        ):
            assert value is None or value < 1.0


# ------------------------------------------------- what the detectors now cover


def test_a_lighter_mark_is_reported_as_one(synthetic_face, frontal_landmarks, paint):
    """A pale spot used to be invisible to every detector here."""
    image = synthetic_face()
    paint(image, anchor_of("left_central_cheek", frontal_landmarks), 0.006, (236, 206, 190))

    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    assert [(o.ontology_id, o.subregion_id) for o in observations] == [
        ("hypopigmented_macule", "left_central_cheek")
    ]


def test_a_specular_highlight_is_not_a_lighter_mark(synthetic_face, frontal_landmarks, paint):
    """Glare is near-white and almost colourless. Skin is not.

    Without this test the light detector would turn every shiny nose into a
    field of pale marks, which is exactly the failure the ontology warns about.
    """
    image = synthetic_face()
    paint(image, anchor_of("nasal_tip", frontal_landmarks), 0.006, (252, 251, 250))

    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    assert [o.ontology_id for o in observations] == []


def test_a_large_dark_area_becomes_a_patch_rather_than_being_dropped(
    synthetic_face, frontal_landmarks, paint
):
    image = synthetic_face()
    paint(image, anchor_of("left_upper_cheek", frontal_landmarks), 0.045, (150, 112, 96))

    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    patches = [o for o in observations if o.ontology_id == "pigmented_patch"]
    assert len(patches) == 1
    assert patches[0].distribution is Distribution.DIFFUSE
    assert patches[0].area_fraction and patches[0].area_fraction > 0.0


def test_a_fine_red_line_is_kept_as_a_vessel_like_finding(
    synthetic_face, frontal_landmarks, paint
):
    """Elongated components used to be discarded wholesale as hair."""
    import cv2

    image = synthetic_face()
    centre = anchor_of("left_upper_cheek", frontal_landmarks)
    start = image.to_pixels((centre[0] - 0.02, centre[1]))
    end = image.to_pixels((centre[0] + 0.02, centre[1]))
    cv2.line(image.rgb, start, end, (214, 118, 110), 3)

    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    vessels = [o for o in observations if o.ontology_id == "telangiectasia_like"]
    assert len(vessels) == 1
    assert vessels[0].detection_confidence <= 0.5
    assert "below this resolution" in " ".join(vessels[0].notes)


def test_a_dark_hair_is_still_not_a_finding(synthetic_face, frontal_landmarks):
    """The vessel rule must not readmit every strand of hair."""
    import cv2

    image = synthetic_face()
    centre = anchor_of("left_upper_cheek", frontal_landmarks)
    cv2.line(
        image.rgb,
        image.to_pixels((centre[0] - 0.03, centre[1] - 0.02)),
        image.to_pixels((centre[0] + 0.03, centre[1] + 0.02)),
        (46, 38, 34), 3,
    )
    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    assert [o.ontology_id for o in observations] == []


# ------------------------------------------------ what is skin and what is not


def hair_field(image, centre, spread, count=70, seed=3):
    """Many dark strands close together: what a fringe or a beard looks like."""
    import cv2
    rng = np.random.default_rng(seed)
    for _ in range(count):
        dx, dy = rng.normal(0, spread, 2)
        start = image.to_pixels((centre[0] + dx, centre[1] + dy))
        end = (start[0] + int(rng.normal(0, 14)), start[1] + int(rng.normal(0, 14)))
        cv2.line(image.rgb, start, end, (38, 30, 26), 2)
    return image


def test_hair_over_a_forehead_is_not_a_field_of_lesions(
    synthetic_face, frontal_landmarks, paint
):
    """The failure this was written for: a fringe read as dozens of dark marks,
    and the whole hairline as a 'pigmented patch'."""
    image = synthetic_face()
    hair_field(image, anchor_of("upper_forehead", frontal_landmarks), 0.035)

    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    on_forehead = [o for o in observations if o.subregion_id and "forehead" in o.subregion_id]
    # Not a promise of zero: strands at the edge of the field thin out, and one
    # or two of them can still read as a mark. What is being guarded against is
    # the field itself coming back as findings.
    assert sum(o.count or 0 for o in on_forehead) <= 2
    assert not [o for o in on_forehead if o.ontology_id == "pigmented_patch"]


def test_a_dark_patch_on_a_cheek_survives_that_rule(synthetic_face, frontal_landmarks, paint):
    """Hair is only looked for where hair grows. A birthmark on a cheek is the
    finding most worth keeping, so the cheek is never tested for it."""
    image = synthetic_face()
    paint(image, anchor_of("left_central_cheek", frontal_landmarks), 0.04, (150, 112, 96))

    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    assert [o.ontology_id for o in observations if o.subregion_id == "left_central_cheek"]


def test_the_exclusion_is_recorded_as_a_limit_not_hidden(synthetic_face, frontal_landmarks):
    """Removing hair removes real skin with it. A reader has to be told."""
    from skin.report import PIPELINE_BLIND_SPOTS

    joined = " ".join(PIPELINE_BLIND_SPOTS).lower()
    assert "hair" in joined and "beard" in joined


# ------------------------------------------- a condition that covers everything


def test_a_forehead_covered_edge_to_edge_is_reported_across_it(
    synthetic_face, frontal_landmarks
):
    """Not at one end of it. The complaint this was written for was a forehead
    covered in bumps that came back as a single finding on the top strip."""
    rng = np.random.default_rng(11)
    image = synthetic_face()
    frame = face_frame(frontal_landmarks)
    region_map = load_region_map()
    for sub_id in ("upper_forehead", "central_forehead", "left_forehead", "right_forehead"):
        centre = anchor_of(sub_id, frontal_landmarks)
        for _ in range(240):
            u = centre[0] + rng.normal(0, 0.055)
            v = centre[1] + rng.normal(0, 0.035)
            px = image.to_pixels((u, v))
            # A bump reads as a small change in shading, not as a dark mark.
            cv2.circle(image.rgb, px, 3, (196, 158, 137), -1)

    observations = detect_regional_texture(context_for(image, frontal_landmarks))
    texture = {
        o.subregion_id for o in observations if o.ontology_id == "uneven_surface_texture"
    }
    assert len([s for s in texture if "forehead" in s]) >= 3


def test_what_the_texture_finding_claims_stays_within_what_was_measured(
    synthetic_face, frontal_landmarks
):
    """It says the surface is not smooth. It must not say why."""
    from skin.ontology import load_ontology

    entry = load_ontology().entries["uneven_surface_texture"]
    assert entry.requires_specialist_confirmation
    assert "Elevation is not measured" in entry.limitations
    # Raised, flaking and rough are differentials of each other here, not a verdict.
    assert {"closed_comedone_like", "surface_scaling"} <= {
        d for d, _ in DIFFERENTIALS["uneven_surface_texture"]
    }



def test_the_absolute_arm_reports_what_standing_out_cannot(synthetic_face, frontal_landmarks):
    """Isolated, because the integration test above does not reach it.

    Asking which subregion stands out from the rest of this face has a blind
    spot: when most of the face is affected, the comparison is against affected
    skin, and the worst of it reads as ordinary. These numbers are that case -
    eleven of fourteen subregions high - and the relative gate alone answers
    with the top sliver of them. The absolute arm is calibrated from other
    faces, so it still answers with all eleven.
    """
    from skin.detect import _standouts

    values = {f"high_{i}": v for i, v in enumerate([2.9, 2.8, 2.8, 2.7, 2.7, 2.6, 2.6, 2.5, 2.4, 2.4, 2.3])}
    values |= {"low_0": 1.1, "low_1": 1.2, "low_2": 1.0}

    relative_only = _standouts(values, 1.45)
    with_absolute = _standouts(values, 1.45, 2.2)

    assert len(relative_only) < len(values) - 3
    assert with_absolute == {k for k in values if k.startswith("high_")}


def test_a_finding_carries_across_the_rest_of_the_area_it_is_in():
    """The complaint this was written for: a forehead covered in something, and
    a mark drawn over the top quarter of it.

    These are the measurements from the face that complaint came from. The upper
    forehead clears the bar over 855 px of visible skin; the central forehead
    below it - 3147 px, the part a person looks at - reads 2.09 and does not.
    """
    from skin.detect import _with_neighbours

    values = {
        "upper_forehead": 3.33,
        "central_forehead": 2.09,
        "glabella": 1.65,
        "right_upper_cheek": 2.28,
        "right_central_cheek": 1.89,
        "right_malar": 1.38,
        "left_malar": 0.83,
    }
    spread = _with_neighbours({"upper_forehead", "right_upper_cheek"}, values,
                              load_region_map(), 2.2 * 0.8)

    assert "central_forehead" in spread          # the rest of the forehead
    assert "right_central_cheek" in spread       # the rest of that cheek
    assert "right_malar" not in spread           # not close enough on its own
    assert "glabella" not in spread              # a different region entirely
    assert "left_malar" not in spread


def test_nothing_spreads_from_nothing():
    from skin.detect import _with_neighbours

    values = {"upper_forehead": 2.1, "central_forehead": 2.0}
    assert _with_neighbours(set(), values, load_region_map(), 1.76) == set()


def test_the_spread_reaches_the_subregion_a_person_would_point_at(
    synthetic_face, frontal_landmarks
):
    """End to end, not just the helper: paint the top of a forehead strongly and
    the middle of it weakly, and both have to come back."""
    rng = np.random.default_rng(5)
    image = synthetic_face()
    for sub_id, count in (("upper_forehead", 320), ("central_forehead", 150)):
        centre = anchor_of(sub_id, frontal_landmarks)
        for _ in range(count):
            px = image.to_pixels((centre[0] + rng.normal(0, 0.05),
                                  centre[1] + rng.normal(0, 0.03)))
            cv2.circle(image.rgb, px, 3, (196, 158, 137), -1)

    reported = {
        o.subregion_id
        for o in detect_regional_texture(context_for(image, frontal_landmarks))
        if o.ontology_id == "uneven_surface_texture"
    }
    assert {"upper_forehead", "central_forehead"} <= reported
