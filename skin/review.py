"""A vision model's second opinion on the photographs.

Off by default, and the report is complete without it. This is the one part of
the pipeline that sends photographs anywhere, which is why it is a module of its
own with a flag of its own rather than an option on the description layer.

What it is for
--------------
Everything else here measures. A measurement answers "how much does this differ
from the skin around it", and that question has a blind spot a person does not:
a condition covering a whole region evenly stands out from nothing. A model
looking at the photograph is not measuring and does not share the blind spot, so
it is worth asking - and worth keeping apart from what was measured.

How well it works, measured
---------------------------
Not well, and the report says so rather than leaving a reader to assume
otherwise. There is one sample face where a person said what they saw: a
forehead covered in small bumps. Against that:

* Whole face, downscaled: every region of every view came back "smooth". No
  information at all.
* A close crop of that forehead, asked in plain words whether the surface was
  smooth: "covered in a dense texture of many small, raised bumps" - right.
* The same crop, asked to classify: "slightly uneven", the same answer a control
  region got.
* Three crops, asked to rank them by unevenness: it put the cheeks first.
* This module as it stands - close crops, one region per request: it separates
  the regions from each other, giving the nose and the perioral area "most" and
  the forehead "part". Still wrong about the forehead.

So the design is close crops at the resolution the photograph was taken at,
because whole downscaled faces told us nothing; and the model's own sentence is
kept beside the two words of classification, because the sentence is where the
information turned out to be. What this is not is a check. It cannot confirm a
finding and it cannot refute one, and on the single region where a person told
us the answer, it disagreed with them. That sentence is in the review's note
too, where a reader will see it.

What it may do
--------------
* Judge **anatomical regions**, nine of them, never subregions - each from a
  close crop of that region alone, never from the whole face.
* Say how uneven a surface looks, in three steps, and over how much of the
  region, in four. Nothing finer, because nothing finer would be real.
* Nothing else. It returns no positions, no counts, no labels and no condition
  names. Multimodal models localize poorly; the measured spots are where
  position comes from, and the schema has nowhere to put a coordinate.

What it may not do
------------------
* It cannot add, remove, relabel or re-score a finding. The findings are built
  and frozen before this runs and are never passed back through it. Its answers
  land in ``report.vision_review`` and nowhere else.
* An answer that diagnoses or advises treatment is **dropped whole**, not
  edited, and the report says the review was rejected.

What leaves the device
----------------------
The photographs, downscaled, to the provider named in the review. The report
records that in ``vision_review.images_left_device``. Nothing else goes with
them: no questionnaire answers, no name, no identifiers, no findings.
"""

from __future__ import annotations

import base64
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from .providers import RETRIES, ProviderError, call_groq_vision, env, scrub
from .regions import RegionMap, anchor_image_point, face_frame
from .schemas import RegionExtent, RegionReview, RegionSurface, VisionReview, ViewId

#: The longest side of a crop as it is sent. A region crop is already a small
#: part of a photograph, so this rarely bites; it is a ceiling for a close-up
#: taken on a large sensor. Whole faces are not sent at all - at any size they
#: produced nothing but "smooth".
MAX_IMAGE_SIDE = 768
JPEG_QUALITY = 88

#: How far beyond a region's own extent the crop reaches, as a fraction of face
#: width. Enough context that the model can see the surface against neighbouring
#: skin; not so much that the crop becomes a face.
CROP_MARGIN = 0.03

#: Short, because the answer is a small table. A long ceiling is counted against
#: a tokens-per-minute budget whether it is used or not.
MAX_OUTPUT_TOKENS = 220

PROVIDER = "Groq"
MODEL_ID = "qwen/qwen3.8-27b"

#: The region questions are independent of one another, so they are asked at the
#: same time rather than one after the next. Nine sequential round trips took
#: two and a half minutes, which is most of a run and all of the waiting; nine
#: at once take about as long as the slowest one. The cap is there because the
#: provider rate-limits, and a burst that trips the limit is slower than a
#: steady few - not because the work needs ordering.
MAX_PARALLEL_REGIONS = 6
DISPLAY_NAME = "Qwen3.8 27B"
KEY_VAR = "GROQ_API_KEY"
KEY_HINT = "console.groq.com/keys"

SYSTEM_RULES = """You are a second pair of eyes on a close photograph of ONE area of facial skin, for a
skin-analysis pipeline that has already measured it. You are not the measurement and you cannot
change it.

Answer in two parts, in this order:
1. One sentence describing only the surface in front of you: whether it is even, or carries small
   bumps, roughness or raised spots, and over how much of the picture.
2. A JSON object on its own line:
   {"surface": "smooth|slightly_uneven|clearly_uneven", "extent": "none|part|most|all"}
   where extent is how much of this area your sentence describes.

Rules:
- Never name a disease, condition or diagnosis. Never suggest treatment or products.
- Never give a position, a coordinate, a count of lesions or a measurement.
- Say nothing about who the person is: not age, not sex, not ethnicity, not identity.
- Describe what is in front of you, not what is likely. If the crop is too blurred or too dark
  to judge, say that and answer "smooth"/"none".
"""

#: What a second opinion is not allowed to turn into. Same family as the
#: description guard: a phrase that claims a disease, or tells someone what to
#: do about one, is a different kind of statement from "this looks uneven".
FORBIDDEN: tuple[tuple[str, str], ...] = (
    (r"diagnos", "it diagnosed"),
    (r"\b(acne|eczema|rosacea|psoriasis|dermatitis|melasma|folliculitis|keratosis)\b(?!\w*[-\s]like)",
     "it named a condition without hedging it"),
    (r"prescrib|\b\d+\s?mg\b", "it gave a prescription"),
    (r"you should (take|use|apply|start|stop|try)|i (recommend|suggest|advise)",
     "it gave advice"),
    (r"\b(retinoid|retinol|benzoyl|salicylic|tretinoin|hydroquinone|azelaic)\b",
     "it named a treatment"),
)


@dataclass(frozen=True)
class ViewImage:
    """One photograph, ready to send. Built by `encode_view`, never read here."""

    view_id: ViewId
    data_url: str


def encode_view(rgb: np.ndarray, view_id: ViewId, *, max_side: int = MAX_IMAGE_SIDE) -> ViewImage:
    """Downscale a view and encode it as a data URL.

    The only place in this project that turns a photograph into something
    sendable. It takes the pixels it is given and does nothing else to them:
    no cropping to a face, no enhancement, no metadata - a JPEG carries none of
    the original file's EXIF, so the location and camera the photograph was
    taken with do not travel with it.
    """
    height, width = rgb.shape[:2]
    scale = min(1.0, max_side / float(max(height, width)))
    if scale < 1.0:
        rgb = cv2.resize(
            rgb, (int(round(width * scale)), int(round(height * scale))), interpolation=cv2.INTER_AREA
        )
    # The pipeline carries RGB; cv2.imencode reads its input as BGR. Without
    # this swap the face is sent with red and blue exchanged, which a model
    # answers for as politely as if it were skin.
    ok, buffer = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    )
    if not ok:
        raise ValueError(f"could not encode the {view_id.value} view")
    encoded = base64.b64encode(buffer.tobytes()).decode("ascii")
    return ViewImage(view_id=view_id, data_url=f"data:image/jpeg;base64,{encoded}")


def region_crops(
    rgb: np.ndarray, landmarks: list, region_map: RegionMap, view_id: ViewId
) -> list[tuple[str, str, np.ndarray]]:
    """One close crop per anatomical region this view can see.

    Returns (region_id, region_name, pixels). A region is skipped when the view
    does not see enough of it, which is how a profile avoids being asked about
    the cheek that is facing away.
    """
    frame = face_frame(landmarks)
    height, width = rgb.shape[:2]
    margin = CROP_MARGIN
    out: list[tuple[str, str, np.ndarray]] = []

    for region_id, region_name in region_map.regions:
        xs: list[float] = []
        ys: list[float] = []
        for sub in region_map.subregions:
            if not sub.id.startswith("_") and sub.region_id == region_id and sub.visible_in(
                view_id.value
            ) and sub.assessable:
                point = anchor_image_point(sub, landmarks, frame)
                reach = sub.radius * frame.width
                xs += [point[0] - reach, point[0] + reach]
                ys += [point[1] - reach, point[1] + reach]
        if not xs:
            continue
        x0 = int(max(0, (min(xs) - margin) * width))
        x1 = int(min(width, (max(xs) + margin) * width))
        y0 = int(max(0, (min(ys) - margin) * height))
        y1 = int(min(height, (max(ys) + margin) * height))
        if x1 - x0 < 48 or y1 - y0 < 48:
            continue
        out.append((region_id, region_name, rgb[y0:y1, x0:x1]))
    return out


def review(
    views: list[tuple[ViewId, np.ndarray, list]],
    region_map: RegionMap,
    *,
    call=call_groq_vision,
    model_id: str = MODEL_ID,
) -> VisionReview:
    """Ask one vision model about each region it can see, one crop at a time.

    A region is asked about once, from the first view that sees it - front
    first. Asking three views about the same forehead costs three requests and
    buys three answers that cannot be reconciled, since the model's answer moves
    with the question rather than with the skin.
    """
    api_key = env(KEY_VAR)
    if not api_key:
        return _unused(
            f"no key is configured. Set {KEY_VAR} in one of the .env files this project reads, "
            f"or get one at {KEY_HINT}. No photograph was sent."
        )
    if not views:
        return _unused("there was no usable view to send. No photograph was sent.")

    started = time.perf_counter()
    collected: list[RegionReview] = []
    failures: list[str] = []
    sent_anything = False

    # Decide what to ask before asking anything: one question per region, from
    # the first view that sees it. Settling this up front is what lets the
    # questions go out together while the answers still come back in a fixed
    # order, so two runs over the same photographs produce the same report.
    asked: set[str] = set()
    questions: list[tuple[str, str, ViewId, object]] = []
    for view_id, rgb, landmarks in views:
        for region_id, region_name, crop in region_crops(rgb, landmarks, region_map, view_id):
            if region_id in asked:
                continue
            asked.add(region_id)
            questions.append((region_id, region_name, view_id, crop))

    def ask(question):
        """One region's answer, or the trouble it ran into. Raises nothing."""
        region_id, region_name, view_id, crop = question
        try:
            image = encode_view(crop, view_id)
            text = call(
                model_id, SYSTEM_RULES,
                f"This is the {region_name.lower()}. Answer in the two parts.",
                api_key, max_tokens=MAX_OUTPUT_TOKENS, images=(image.data_url,),
            )
            return region_id, view_id, text, None
        except ProviderError as error:
            detail = scrub(str(error), api_key)
            if error.transient:
                trouble = f"busy across {RETRIES} attempts ({detail})"
            elif error.status in (401, 403):
                trouble = f"the key in {KEY_VAR} was rejected ({detail})"
            else:
                trouble = detail
            return region_id, view_id, None, trouble
        except (ValueError, OSError) as error:
            return region_id, view_id, None, str(error)

    if questions:
        sent_anything = True
        workers = min(MAX_PARALLEL_REGIONS, len(questions))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            answers = list(pool.map(ask, questions))     # in the order asked
    else:
        answers = []

    for region_id, view_id, text, trouble in answers:
        if trouble is not None:
            failures.append(f"{region_id}: {trouble}")
            continue
        refusal = _forbidden(text)
        if refusal:
            # Dropped whole. A review that has started diagnosing is not made
            # safe by deleting the sentence that gave it away. The other
            # answers go with it: they came from the same run.
            return VisionReview(
                provider=PROVIDER, model=model_id, used=False, images_left_device=True,
                note=(f"The review was rejected and nothing from it is in this report, "
                      f"because {refusal}. A second opinion may say a surface looks uneven; "
                      f"naming a condition or advising treatment is not something this "
                      f"pipeline passes on. Crops of the photographs had already been sent "
                      f"to {PROVIDER} when this happened."),
                elapsed_s=round(time.perf_counter() - started, 2),
            )
        parsed = _parse(text, region_id, view_id)
        if parsed is not None:
            collected.append(parsed)

    elapsed = round(time.perf_counter() - started, 2)
    if not collected:
        trouble = "; ".join(failures) if failures else "nothing it returned could be read"
        return VisionReview(
            provider=PROVIDER, model=model_id, used=False, images_left_device=sent_anything,
            note=f"No usable second opinion: {trouble}.", elapsed_s=elapsed,
        )

    note = (
        f"A second opinion from {DISPLAY_NAME}, served by {PROVIDER}, on close crops of each "
        f"region - not on the whole face, which produced nothing usable. Those crops left this "
        f"device; nothing else went with them, no questionnaire answers and no identifiers. "
        f"Read it as an impression, not as a check. This model's answer moves with the wording "
        f"of the question, and on the one sample face where a person said what they saw - a "
        f"forehead covered in small bumps - it called that forehead largely smooth. It judged "
        f"whole regions, never positions, and it could not add, remove or re-score a single "
        f"finding. Where it disagrees with the measurements, both readings are here and neither "
        f"overrules the other."
    )
    if failures:
        note += " Some regions were not reviewed: " + "; ".join(failures) + "."
    return VisionReview(
        provider=PROVIDER, model=model_id, used=True, images_left_device=True,
        note=note, elapsed_s=elapsed, regions=collected,
    )


def _unused(reason: str) -> VisionReview:
    return VisionReview(
        provider=PROVIDER, model=None, used=False, images_left_device=False,
        note=f"No second opinion was taken: {reason}",
    )


def _forbidden(text: str) -> str | None:
    lowered = text.lower()
    for pattern, reason in FORBIDDEN:
        if re.search(pattern, lowered):
            return reason
    return None


def _parse(text: str, region_id: str, view_id: ViewId) -> RegionReview | None:
    """The model's sentence and its two words, or nothing.

    The sentence is taken from whatever precedes the JSON. If the JSON is
    missing or its words are not ones the schema knows, the whole answer is
    dropped: a sentence with no classification beside it would be read as a
    finding, which is the one thing this is not.
    """
    payload = _extract_json(text)
    if payload is None:
        return None
    try:
        surface = RegionSurface(str(payload.get("surface", "")).strip().lower())
        extent = RegionExtent(str(payload.get("extent", "")).strip().lower())
    except ValueError:
        return None
    before = text.split("{")[0]
    before = re.sub(r"```(?:json)?", " ", before)
    sentence = " ".join(before.split())[:240]
    return RegionReview(
        region_id=region_id, view_id=view_id, surface=surface, extent=extent,
        observation=sentence,
    )


def _extract_json(text: str) -> dict | None:
    """Bare JSON, a fenced block, or the first object that parses."""
    candidates = [text.strip()]
    fenced = re.search(r"```(?:json)?\s*(.+?)```", text, re.S)
    if fenced:
        candidates.append(fenced.group(1).strip())
    brace = re.search(r"\{.*\}", text, re.S)
    if brace:
        candidates.append(brace.group(0))
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(value, dict):
            return value
    return None
