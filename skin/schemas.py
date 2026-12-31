"""Typed contracts for everything the pipeline passes around and emits.

These are the schemas section 15 of the master prompt asks for. The report model
is the contract the dashboard reads, so changing a field name here changes the
page: keep `web/js/app.js` in step.

Coordinate conventions, stated once and enforced by the field names:

* ``NormalizedPoint`` / ``BoundingBox`` are fractions of the **source view's own
  frame**, origin top-left, x to the right, y down. They are not pixels and not
  mesh coordinates.
* Landmark arrays are the 468-point face mesh in the same normalized space.
* Nothing in a report carries a filesystem path. ``image_ref`` is an opaque
  handle or ``None``.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Confidence = Annotated[float, Field(ge=0.0, le=1.0)]
Fraction = Annotated[float, Field(ge=0.0, le=1.0)]


class Strict(BaseModel):
    """Reject unknown fields, so a renamed field fails loudly instead of vanishing."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------- enums


class ViewId(str, Enum):
    FRONT = "front"
    LEFT_PROFILE = "left_profile"
    RIGHT_PROFILE = "right_profile"


class CheckResult(str, Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


class ViewQualityStatus(str, Enum):
    USABLE = "usable"
    DEGRADED = "degraded"
    UNUSABLE = "unusable"


class OverallQualityStatus(str, Enum):
    USABLE = "usable"
    USABLE_WITH_LIMITATIONS = "usable_with_limitations"
    UNUSABLE = "unusable"


class FindingType(str, Enum):
    VISUAL_MORPHOLOGY = "visual_morphology"
    POSSIBLE_CONDITION = "possible_condition"


class Distribution(str, Enum):
    LOCALIZED = "localized"
    DIFFUSE = "diffuse"


class FindingStatus(str, Enum):
    """How much weight the report puts behind a finding."""

    TENTATIVE = "tentative"
    LOW_CONFIDENCE = "low_confidence"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNABLE_TO_ASSESS = "unable_to_assess"


class EvidenceSource(str, Enum):
    IMAGE = "image"
    IMAGE_AND_QUESTIONNAIRE = "image+questionnaire"


class SeverityLabel(str, Enum):
    NOT_ASSESSED = "not_assessed"
    MINIMAL = "minimal"
    MILD = "mild"
    MODERATE = "moderate"
    MARKED = "marked"


class DataStatus(str, Enum):
    SAMPLE = "sample"
    MODEL_OUTPUT = "model_output"


# ------------------------------------------------------------------ geometry


class BoundingBox(Strict):
    """[x0, y0, x1, y1] as fractions of the source view's frame."""

    view_id: ViewId
    box: tuple[Fraction, Fraction, Fraction, Fraction]


class PoseEstimate(Strict):
    """Approximate head pose from landmark geometry. Degrees, not a calibrated solve."""

    yaw_deg: float
    pitch_deg: float
    roll_deg: float


# ------------------------------------------------------------------- quality


class ViewQuality(Strict):
    status: ViewQualityStatus
    checks: dict[str, CheckResult]
    messages: list[str] = Field(default_factory=list)
    #: Raw measurements behind the checks, for debugging and for tuning thresholds.
    measurements: dict[str, float] = Field(default_factory=dict)


class ViewRecord(Strict):
    view_id: ViewId
    label: str
    present: bool
    image_ref: str | None = None
    landmarks_found: bool = False
    pose_estimate: PoseEstimate | None = None
    quality: ViewQuality


class OverallQuality(Strict):
    status: OverallQualityStatus
    blocking_issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


# ------------------------------------------------------------------ findings


class Confidences(Strict):
    """Reported separately on purpose. Never averaged into one number.

    These are raw pipeline scores. Nothing here is a calibrated probability, and
    the dashboard says so wherever it shows them.
    """

    detection: Confidence | None = None
    segmentation: Confidence | None = None
    classification: Confidence | None = None
    localization: Confidence | None = None
    cross_view: Confidence | None = None
    projection: Confidence | None = None


class SeverityEstimate(Strict):
    scale_id: str
    label: SeverityLabel
    basis: list[str] = Field(default_factory=list)


class Differential(Strict):
    ontology_id: str
    note: str


class Spot(Strict):
    """Where one measured mark actually sits on the face.

    In the shared face frame, so it means the same thing in a frontal view, in a
    profile and on the 3D head: ``u`` runs -1 at the subject's right ear to +1 at
    their left, ``v`` runs 0 at the chin to 1 at the top of the forehead.

    This is the measured centroid, not the subregion's anchor. The difference is
    the whole point: before these existed every mark in a subregion was drawn at
    one shared anchor, so a dozen separate marks across a cheek appeared as one
    dot in the middle of it.
    """

    u: float = Field(ge=-1.6, le=1.6)
    v: float = Field(ge=-0.3, le=1.4)
    #: Measured across the mark, as a fraction of face width.
    diameter: Fraction
    view_id: ViewId
    #: How squarely this view saw that part of the face, 0..1.
    visibility: Confidence | None = None


class Finding(Strict):
    finding_id: str
    ontology_id: str
    display_name: str
    finding_type: FindingType
    category_id: str
    morphology_id: str | None = None
    possible_condition_ids: list[str] = Field(default_factory=list)
    anatomical_region_id: str
    subregion_id: str | None = None
    source_views: list[ViewId] = Field(default_factory=list)
    distribution: Distribution
    count: int | None = None
    #: How much of THIS SUBREGION the finding covers, never how much of the face.
    area_fraction: Fraction | None = None
    bounding_boxes: list[BoundingBox] = Field(default_factory=list)
    #: Where each mark was measured, in the face frame. Empty when the finding is
    #: an area rather than a set of marks; there the extent is ``area_fraction``.
    spots: list[Spot] = Field(default_factory=list)
    segmentation_reference: str | None = None
    confidences: Confidences
    severity: SeverityEstimate
    status: FindingStatus
    evidence_source: EvidenceSource
    questionnaire_support: list[str] = Field(default_factory=list)
    differentials: list[Differential] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


# ------------------------------------------------------- questionnaire context


class MappedAnswer(Strict):
    field: str
    value: str | int | float | bool | list[str]
    relevance: str


class MissingAnswer(Strict):
    field: str
    reason: str


class QuestionnaireContext(Strict):
    source: str = "existing_questionnaire"
    source_note: str
    completed: bool
    respondent_label: str | None = None
    mapped: list[MappedAnswer] = Field(default_factory=list)
    #: Answers that say nothing about what a photograph can show - what the
    #: person already uses, how much they drink, what gets in their way - and so
    #: are kept out of `mapped`, which is the evidence a finding may be read
    #: against. They are here because the patient-facing summary is written from
    #: them: a routine assessment with no knowledge of the routine is useless.
    #: Nothing in this list ever reaches a detector, a finding or a severity.
    lifestyle: list[MappedAnswer] = Field(default_factory=list)
    missing: list[MissingAnswer] = Field(default_factory=list)


# ------------------------------------------------------------------- the rest


class SkinDescription(Strict):
    """One model's plain-language description of the findings.

    Several of these can sit in one report, one per model. They are never
    merged, averaged or ranked: each is that model's own words, kept beside
    the others so a reader can see where they agree and where they do not.
    """

    key: str                                  # short id, e.g. "gpt-oss-120b"
    display_name: str
    provider: str
    model: str | None = None
    used: bool = False
    summary: str | None = None
    note: str
    #: Seconds the call took, when one was made. Not a benchmark: one sample.
    elapsed_s: float | None = None


class PatientSection(Strict):
    """One headed section of the patient-facing summary.

    ``heading`` is one of the existing product's own section names and is not
    the model's to invent: a section whose heading is not on that list is
    dropped before it reaches here. ``body`` is the model's prose, in a small
    Markdown subset (blank-line paragraphs, ``- `` bullets, ``_label_`` leads).
    """

    heading: str
    body: str


class PatientSummary(Strict):
    """The summary written for the person, as opposed to for a clinician.

    Separate from ``SkinDescription`` because the two answer to different rules.
    A description may not suggest what to do about anything; this may, at the
    level of a product category ("a gentle cleanser"), because that is what the
    existing product's summary does and these headings are its headings. The
    line both share, and neither crosses, is diagnosis and medication.
    """

    key: str
    display_name: str
    provider: str
    model: str | None = None
    used: bool = False
    sections: list[PatientSection] = Field(default_factory=list)
    note: str
    elapsed_s: float | None = None


class PipelineInfo(Strict):
    face_landmarker: str | None = None
    detector: str | None = None
    segmenter: str | None = None
    note: str


class UnassessedSubregion(Strict):
    subregion_id: str
    reason: str


class EscalationFlag(Strict):
    code: str
    message: str


class RegionSurface(str, Enum):
    """How a region's surface reads to a second pair of eyes. Three steps, not
    a score: a model asked for a number invents precision it does not have."""

    SMOOTH = "smooth"
    SLIGHTLY_UNEVEN = "slightly_uneven"
    CLEARLY_UNEVEN = "clearly_uneven"


class RegionExtent(str, Enum):
    NONE = "none"
    PART = "part"
    MOST = "most"
    ALL = "all"


class RegionReview(Strict):
    """One vision model's read of one anatomical region, in one view.

    Deliberately coarse. A region, never a subregion; a word for the extent,
    never a fraction; and no position of any kind. Multimodal models place
    things poorly, so nothing here is allowed to be a position - that is what
    the measured spots are for.
    """

    region_id: str
    view_id: ViewId
    surface: RegionSurface
    extent: RegionExtent
    #: The model's own sentence about the crop, kept because it carries more
    #: than the two words above do: asked to describe what it sees, this model
    #: says more, and more accurately, than when it is asked to classify.
    #: Never shown as a finding.
    observation: str = ""


class VisionReview(Strict):
    """A second opinion on the photographs, kept apart from the findings.

    It cannot add, remove, relabel or re-score a finding: the findings are built
    and frozen before this runs and are never passed back through it. What it
    can do is disagree, and a reader can see that it does.

    Unlike every other part of this pipeline, this one sends the photographs to
    a hosted provider. `images_left_device` says so in the report rather than in
    a comment, and it is true whenever a request was made at all.
    """

    provider: str
    model: str | None = None
    used: bool = False
    images_left_device: bool = False
    note: str
    elapsed_s: float | None = None
    regions: list[RegionReview] = Field(default_factory=list)


class Report(Strict):
    schema_: Literal["dermasutra.skin_analysis_report"] = Field(
        default="dermasutra.skin_analysis_report", alias="schema"
    )
    report_version: str
    ontology_version: str
    region_map_version: str
    data_status: DataStatus
    data_status_note: str
    coordinate_space: Literal["normalized_view"] = "normalized_view"
    coordinate_space_note: str
    assessment_date: date
    subject_ref: str
    pipeline: PipelineInfo
    views: list[ViewRecord]
    image_quality_overall: OverallQuality
    #: One entry per model asked, in the order they were asked. Empty when no
    #: description was requested.
    descriptions: list[SkinDescription] = Field(default_factory=list)
    #: The patient-facing summary, under the existing product's own headings.
    #: None when it was not asked for - which is not the same as a summary that
    #: was asked for and came back empty, and must not read the same.
    patient_summary: PatientSummary | None = None
    #: A vision model's second opinion, when one was asked for. None when it was
    #: not: absent and "it saw nothing" must not look the same to a reader.
    vision_review: VisionReview | None = None
    questionnaire_context: QuestionnaireContext
    findings: list[Finding]
    unassessed_subregions: list[UnassessedSubregion] = Field(default_factory=list)
    escalation_flags: list[EscalationFlag] = Field(default_factory=list)
    disclaimer: str

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize with the field names the dashboard reads."""
        return self.model_dump_json(indent=indent, by_alias=True)


# ---------------------------------------------- intermediate, not in the report


class Observation(Strict):
    """One thing one detector saw in one view, before cross-view fusion.

    Findings are built from these. Kept separate so fusion has something to merge
    and so a single-view observation can never silently become a confirmed one.
    """

    view_id: ViewId
    ontology_id: str
    subregion_id: str
    distribution: Distribution
    count: int | None = None
    #: How much of THIS SUBREGION the finding covers, never how much of the face.
    area_fraction: Fraction | None = None
    boxes: list[tuple[Fraction, Fraction, Fraction, Fraction]] = Field(default_factory=list)
    detection_confidence: Confidence | None = None
    segmentation_confidence: Confidence | None = None
    classification_confidence: Confidence | None = None
    localization_confidence: Confidence | None = None
    #: Where each mark was measured. Empty for a finding that is an area rather
    #: than a set of marks; there the extent is ``area_fraction``.
    spots: list[Spot] = Field(default_factory=list)
    #: Detector-specific numbers that feed the severity scale and the basis strings.
    measures: dict[str, float] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
