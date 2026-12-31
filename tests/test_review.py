"""The vision second opinion: what it sends, what it keeps, what it refuses.

No network. The one socket is `providers._post_json`, and the transport is
replaced here by a function of the same shape.
"""

from __future__ import annotations

import base64
import threading
import time

import cv2
import numpy as np
import pytest

from skin import review as R
from skin.providers import ProviderError
from skin.regions import load_region_map
from skin.schemas import RegionExtent, RegionSurface, ViewId

ANSWER = (
    "The surface carries many small raised spots across most of the picture.\n"
    '{"surface": "clearly_uneven", "extent": "most"}'
)


def decode(data_url: str) -> np.ndarray:
    assert data_url.startswith("data:image/jpeg;base64,")
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def recorder(answer: str = ANSWER):
    """A stand-in transport that records what it was sent."""
    sent: list[dict] = []

    def call(model, system, user, key, *, max_tokens, images):
        sent.append({"model": model, "system": system, "user": user,
                     "max_tokens": max_tokens, "images": images})
        return answer

    return call, sent


@pytest.fixture(autouse=True)
def _a_key_exists(monkeypatch):
    monkeypatch.setattr(R, "env", lambda name: "test-key" if name == R.KEY_VAR else None)


# ------------------------------------------------------------------- the image


def test_the_crop_is_sent_in_the_colours_it_was_taken_in():
    """A swapped red and blue channel is invisible in a test that only checks
    that bytes arrived, and it is what made this model answer for a blue face."""
    rgb = np.zeros((80, 80, 3), np.uint8)
    rgb[:, :] = (200, 60, 40)                      # a red-ish patch, in RGB

    decoded = decode(R.encode_view(rgb, ViewId.FRONT).data_url)   # OpenCV gives BGR back
    blue, green, red = decoded[40, 40]
    assert red > 150 and blue < 90


def test_a_large_photograph_is_scaled_down_before_it_is_sent():
    rgb = np.full((2000, 1500, 3), 180, np.uint8)
    decoded = decode(R.encode_view(rgb, ViewId.FRONT).data_url)
    assert max(decoded.shape[:2]) == R.MAX_IMAGE_SIDE


def test_one_crop_per_region_and_nothing_of_the_face_between_them(
    synthetic_face, frontal_landmarks
):
    image = synthetic_face()
    crops = R.region_crops(image.rgb, frontal_landmarks, load_region_map(), ViewId.FRONT)
    ids = [region_id for region_id, _, _ in crops]

    assert "forehead" in ids and "cheeks" in ids
    assert len(ids) == len(set(ids))
    # A crop is a region, not a face: none of them covers the whole photograph.
    for _, _, crop in crops:
        assert crop.shape[0] < image.rgb.shape[0]


# ------------------------------------------------------------------ the answer


def test_the_models_own_sentence_is_kept_beside_its_two_words(
    synthetic_face, frontal_landmarks
):
    call, sent = recorder()
    image = synthetic_face()
    out = R.review([(ViewId.FRONT, image.rgb, frontal_landmarks)], load_region_map(), call=call)

    assert out.used and out.images_left_device
    assert out.regions
    first = out.regions[0]
    assert first.surface is RegionSurface.CLEARLY_UNEVEN
    assert first.extent is RegionExtent.MOST
    assert first.observation.startswith("The surface carries many small raised spots")
    assert "{" not in first.observation
    assert len(sent) == len(out.regions)


def test_a_region_is_asked_about_once_however_many_views_see_it(
    synthetic_face, frontal_landmarks
):
    call, sent = recorder()
    image = synthetic_face()
    views = [
        (ViewId.FRONT, image.rgb, frontal_landmarks),
        (ViewId.LEFT_PROFILE, image.rgb, frontal_landmarks),
    ]
    out = R.review(views, load_region_map(), call=call)

    asked = [r.region_id for r in out.regions]
    assert len(asked) == len(set(asked))
    assert len(sent) == len(asked)


def test_an_answer_without_the_json_is_dropped_rather_than_guessed_at(
    synthetic_face, frontal_landmarks
):
    call, _ = recorder("It looks a bit uneven to me, honestly.")
    image = synthetic_face()
    out = R.review([(ViewId.FRONT, image.rgb, frontal_landmarks)], load_region_map(), call=call)

    assert not out.used
    assert out.regions == []
    # The crops still went, and the report has to say so.
    assert out.images_left_device


@pytest.mark.parametrize(
    "answer",
    [
        'This is acne across the forehead.\n{"surface": "clearly_uneven", "extent": "all"}',
        'Rough here.\n{"surface": "clearly_uneven", "extent": "all"}\nI recommend salicylic acid.',
        'Looks inflamed.\n{"surface": "slightly_uneven", "extent": "part"} Diagnosis: rosacea.',
    ],
)
def test_a_review_that_diagnoses_or_advises_is_dropped_whole(
    answer, synthetic_face, frontal_landmarks
):
    """Not edited. Deleting the sentence that gave it away leaves a model that
    was reasoning towards a diagnosis and a report that does not say so."""
    call, _ = recorder(answer)
    image = synthetic_face()
    out = R.review([(ViewId.FRONT, image.rgb, frontal_landmarks)], load_region_map(), call=call)

    assert not out.used
    assert out.regions == []
    assert "rejected" in out.note


def test_describing_an_uneven_surface_is_not_refused(synthetic_face, frontal_landmarks):
    """The guard has to let through the thing it exists to collect."""
    call, _ = recorder(
        "Small raised bumps cover most of this area, with a rough look between them.\n"
        '{"surface": "clearly_uneven", "extent": "most"}'
    )
    image = synthetic_face()
    out = R.review([(ViewId.FRONT, image.rgb, frontal_landmarks)], load_region_map(), call=call)
    assert out.used


# ------------------------------------------------------------- what it may not


def test_there_is_nowhere_to_put_a_position(synthetic_face, frontal_landmarks):
    """Multimodal models localize poorly, so the schema gives them no way to try."""
    call, _ = recorder(
        'A bump at the top left, 20 pixels across.\n'
        '{"surface": "clearly_uneven", "extent": "part", "u": 0.3, "v": 0.8, "count": 12}'
    )
    image = synthetic_face()
    out = R.review([(ViewId.FRONT, image.rgb, frontal_landmarks)], load_region_map(), call=call)

    assert out.used
    dumped = out.model_dump()
    for row in dumped["regions"]:
        assert set(row) == {"region_id", "view_id", "surface", "extent", "observation"}


def test_without_a_key_nothing_is_sent_and_the_report_says_so(
    monkeypatch, synthetic_face, frontal_landmarks
):
    monkeypatch.setattr(R, "env", lambda name: None)

    def refuse(*args, **kwargs):      # pragma: no cover - must never run
        raise AssertionError("a request was made without a key")

    image = synthetic_face()
    out = R.review([(ViewId.FRONT, image.rgb, frontal_landmarks)], load_region_map(), call=refuse)

    assert not out.used
    assert out.images_left_device is False
    assert R.KEY_VAR in out.note


def test_a_provider_failure_leaves_the_rest_of_the_review_alone(
    synthetic_face, frontal_landmarks
):
    calls = {"n": 0}

    def flaky(model, system, user, key, *, max_tokens, images):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ProviderError("the model is busy", transient=True)
        return ANSWER

    image = synthetic_face()
    out = R.review([(ViewId.FRONT, image.rgb, frontal_landmarks)], load_region_map(), call=flaky)

    assert out.used
    assert out.regions
    assert "not reviewed" in out.note


def test_the_note_says_the_photographs_left_the_device(synthetic_face, frontal_landmarks):
    call, _ = recorder()
    image = synthetic_face()
    out = R.review([(ViewId.FRONT, image.rgb, frontal_landmarks)], load_region_map(), call=call)

    assert out.images_left_device
    assert "left this device" in out.note
    assert "no identifiers" in out.note
    # And that it is an impression rather than a check on the measurements.
    assert "impression" in out.note and "could not add, remove or re-score" in out.note


def test_the_regions_are_asked_at_the_same_time_not_one_after_the_next(
    synthetic_face, frontal_landmarks
):
    """Sequential round trips were most of a run's wall clock.

    The questions do not depend on one another, so the only thing holding them
    apart was the loop. This watches how many calls are in flight at once: a
    loop never gets past one.
    """
    image = synthetic_face()
    region_map = load_region_map()
    lock = threading.Lock()
    live = 0
    peak = 0

    def counting_call(model, system, user, key, *, max_tokens, images):
        nonlocal live, peak
        with lock:
            live += 1
            peak = max(peak, live)
        time.sleep(0.12)              # long enough for the others to pile in
        with lock:
            live -= 1
        return ANSWER

    out = R.review([(ViewId.FRONT, image.rgb, frontal_landmarks)], region_map, call=counting_call)

    assert out.used
    assert len(out.regions) > 1, "this face should produce several regions to ask about"
    assert peak > 1, f"the questions still went out one at a time (peak in flight: {peak})"
    assert peak <= R.MAX_PARALLEL_REGIONS


def test_the_answers_keep_the_order_the_questions_were_asked_in(
    synthetic_face, frontal_landmarks
):
    """Asking at once must not make two runs of one photograph disagree."""
    image = synthetic_face()
    region_map = load_region_map()
    views = [(ViewId.FRONT, image.rgb, frontal_landmarks)]

    seen = []

    def uneven_timing(model, system, user, key, *, max_tokens, images):
        # Whichever reply lands first must not be the one reported first.
        time.sleep(0.2 if len(seen) < 2 else 0.0)
        seen.append(user)
        return ANSWER

    first = R.review(views, region_map, call=uneven_timing)
    seen.clear()
    second = R.review(views, region_map, call=uneven_timing)

    assert [r.region_id for r in first.regions] == [r.region_id for r in second.regions]
    assert len(first.regions) > 1
