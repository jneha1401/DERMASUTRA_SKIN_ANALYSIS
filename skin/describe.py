"""The plain-language skin description, written by two models side by side.

Off by default, and the report is complete without it. What a model may and may
not do is enforced here rather than asked for in the prompt:

* It receives **structured findings only** — labels, counts, confidences, region
  names. No photograph is read by this module, and no image is encoded into any
  request.
* It receives no identifiers: the questionnaire adapter drops name, email,
  phone, referral source and location before a report exists.
* Its words land in ``descriptions[].summary`` and nowhere else. It cannot add,
  remove, relabel or re-score a finding, because the findings are built before
  it runs and are not passed back through it.
* A description that diagnoses or gives treatment advice is **dropped, not
  edited**, and the report says a description was rejected.

Right now one model is asked:

``gpt-oss-120b``   OpenAI's open-weights model, served by Groq.

``MODELS`` is a list and ``report.descriptions`` is a list because a second model
was wired up here and will be again: the point of asking two is that two
independent readings of the same findings show where the wording is forced by
the data and where it is the model's own choice, which one blended paragraph
would hide. Answers are never merged, ranked or voted on. Adding a model is a
transport function and one ``ModelSpec``.

The model is hosted, so the findings leave this device; no photograph does, and
every description says so in its note.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Callable

from .providers import RETRIES, ProviderError, call_groq, env, scrub
from .schemas import Finding, Report, SkinDescription

#: A four-paragraph description needs a few hundred tokens. The ceiling matters
#: beyond truncation: a provider's free tier counts the requested maximum against
#: a tokens-per-minute budget, so asking for a large one gets the whole request
#: refused rather than shortened.
MAX_OUTPUT_TOKENS = 1536

#: How many subregions to name inside one grouped finding before counting the
#: rest. See `grouped_findings`.
SUBREGIONS_PER_GROUP = 6

SYSTEM_RULES = """You are describing the output of a visual skin-analysis pipeline to the person
whose photographs were assessed.

Rules you must follow:
- Describe only the findings given to you. Do not add findings, conditions or body areas.
- Never diagnose. Write "visible finding", "appearance consistent with", "possible association".
- Never give treatment, product or medication advice.
- Keep every uncertainty that is in the data: say when something could not be assessed.
- Do not invent numbers. Use the counts and labels exactly as given.
- Four short paragraphs at most. Plain language, second person, no headings, no lists.
"""


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    provider: str
    model_id: str
    key_var: str
    call: Callable[..., str]
    #: Where to get a key if one is missing, for the note. No key is ever shown.
    key_hint: str


#: The models, in the order they are asked.
MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="gpt-oss-120b",
        display_name="GPT-OSS 120B",
        provider="Groq",
        model_id="openai/gpt-oss-120b",
        key_var="GROQ_API_KEY",
        call=call_groq,
        key_hint="console.groq.com/keys",
    ),
)

MODEL_KEYS = tuple(spec.key for spec in MODELS)


def spec_for(key: str) -> ModelSpec | None:
    return next((spec for spec in MODELS if spec.key == key), None)


def grouped_findings(report: Report) -> list[dict]:
    """Findings gathered by label and region, rather than one row each.

    The same compression the limitations get below, for the same reason and a
    second one. A busy face produces eighty findings, most of them one label
    repeated across neighbouring subregions; sent one by one they ran to about
    9,650 tokens against a per-minute budget of 8,000, and the whole request
    came back 413 - so the report lost its description entirely, on exactly the
    faces where a description is worth most.

    Nothing a four-paragraph description could use is lost. Counts are summed,
    the largest area kept, and every distinct severity, status and subregion
    listed, so the model still sees the spread and the worst of it.
    """
    groups: dict[tuple[str, str], dict] = {}
    for f in report.findings:
        key = (f.display_name, f.anatomical_region_id)
        group = groups.setdefault(key, {
            "name": f.display_name,
            "region": f.anatomical_region_id,
            "subregions": [],
            "distributions": [],
            "count": 0,
            "largest_area_fraction": None,
            "severities": [],
            "statuses": [],
            "detection_confidence": None,
        })
        if f.subregion_id and f.subregion_id not in group["subregions"]:
            group["subregions"].append(f.subregion_id)
        for field, value in (
            ("distributions", f.distribution.value),
            ("severities", f.severity.label.value),
            ("statuses", f.status.value),
        ):
            if value not in group[field]:
                group[field].append(value)
        if f.count:
            group["count"] += f.count
        if f.area_fraction is not None:
            largest = group["largest_area_fraction"]
            if largest is None or f.area_fraction > largest:
                group["largest_area_fraction"] = f.area_fraction
        # The weakest detection in the group, so the model is never given a
        # rosier picture of the evidence than the report holds.
        if f.confidences.detection is not None:
            lowest = group["detection_confidence"]
            if lowest is None or f.confidences.detection < lowest:
                group["detection_confidence"] = f.confidences.detection

    for group in groups.values():
        if not group["count"]:
            group.pop("count")
        # The subregion list is the long part of a group and the least useful:
        # a four-paragraph description will name two or three places, not
        # fourteen. The ones beyond the cap are counted rather than dropped
        # silently, so the model still knows how widespread the thing is.
        extra = len(group["subregions"]) - SUBREGIONS_PER_GROUP
        if extra > 0:
            group["subregions"] = group["subregions"][:SUBREGIONS_PER_GROUP]
            group["further_subregions"] = extra
    return list(groups.values())


def structured_input(report: Report) -> dict:
    """Exactly what a model is allowed to see.

    The limitations are sent once as a shared list rather than repeated under
    every finding. They repeat heavily - most of them belong to a detector, not
    to one mark - and a free tier counts every repeat against a per-minute token
    budget, which is how this request gets refused outright instead of answered.
    """
    limitations: list[str] = []
    for finding in report.findings:
        for line in finding.limitations:
            if line and line not in limitations:
                limitations.append(line)

    return {
        "image_quality": report.image_quality_overall.status.value,
        "quality_warnings": report.image_quality_overall.warnings[:6],
        "findings": grouped_findings(report),
        "limitations_that_apply_to_these_findings": limitations[:10],
        "not_assessed": [u.subregion_id for u in report.unassessed_subregions][:12],
        "questionnaire_context": [
            {"field": m.field, "value": m.value} for m in report.questionnaire_context.mapped
        ],
    }


def describe(report: Report, keys: tuple[str, ...] = MODEL_KEYS) -> list[SkinDescription]:
    """Ask each model for a description. One failing never stops the others."""
    payload = json.dumps(structured_input(report), indent=2)
    results: list[SkinDescription] = []
    for key in keys:
        spec = spec_for(key)
        if spec is None:
            continue
        results.append(_describe_one(spec, payload, report.findings))
    return results


def _describe_one(spec: ModelSpec, payload: str, findings: list[Finding]) -> SkinDescription:
    api_key = env(spec.key_var)
    if not api_key:
        return _unused(
            spec,
            f"no key is configured. Set {spec.key_var} in one of the .env files this project "
            f"reads, or get one at {spec.key_hint}. The key is read from the environment only "
            "and is never written into a report.",
        )

    started = time.perf_counter()
    try:
        text = spec.call(
            spec.model_id, SYSTEM_RULES, payload, api_key, max_tokens=MAX_OUTPUT_TOKENS
        )
    except ProviderError as error:
        detail = scrub(str(error), api_key)
        if error.transient:
            reason = f"it stayed busy across {RETRIES} attempts ({detail})."
        elif error.status in (401, 403):
            # A rejected key and a missing key are the same problem to a reader,
            # so say the same thing: where a working one comes from.
            reason = (
                f"the key in {spec.key_var} was rejected ({detail}) Check that it is a key "
                f"from {spec.key_hint} and not a token from some other Google or Groq product; "
                "those look similar and expire."
            )
        else:
            reason = f"it could not be reached ({detail})."
        return _unused(spec, reason, elapsed=time.perf_counter() - started)
    elapsed = time.perf_counter() - started

    refusal = check_output(text, findings)
    if refusal:
        return SkinDescription(
            key=spec.key, display_name=spec.display_name, provider=spec.provider,
            model=spec.model_id, used=False, summary=None, elapsed_s=round(elapsed, 2),
            note=(
                f"{spec.display_name} wrote a description, and it was rejected: {refusal} "
                "Nothing from it is shown."
            ),
        )

    return SkinDescription(
        key=spec.key,
        display_name=spec.display_name,
        provider=spec.provider,
        model=spec.model_id,
        used=True,
        summary=text,
        elapsed_s=round(elapsed, 2),
        note=(
            f"Written by {spec.display_name} on {spec.provider} from the structured findings "
            "alone. It received no photographs and no identifiers, and it could not add, remove "
            "or re-score any finding. The findings and the mapped questionnaire fields were sent "
            "to that provider, so they left this device."
        ),
    )


def _unused(spec: ModelSpec, reason: str, elapsed: float | None = None) -> SkinDescription:
    return SkinDescription(
        key=spec.key,
        display_name=spec.display_name,
        provider=spec.provider,
        model=spec.model_id,
        used=False,
        summary=None,
        elapsed_s=round(elapsed, 2) if elapsed is not None else None,
        note=f"{spec.display_name} was asked but {reason} The report is complete without it.",
    )


#: What would make a description a diagnosis or a treatment plan, as patterns and
#: the reason each one is here. They are deliberately narrow. An earlier version
#: matched the bare phrase "you have", which also rejected "the areas you have
#: photographed", and matched "diagnosis", which rejected the model correctly
#: writing "these are visible findings, not a diagnosis". A guard that fires on
#: careful wording teaches nothing and hides good descriptions.
FORBIDDEN: tuple[tuple[str, str], ...] = (
    (r"\bdiagnos(?:is of|ed with)\b", "it states a diagnosis"),
    (
        # An unhedged condition name. "a rosacea-like pattern" is a finding this
        # pipeline can reach; "you have rosacea" is not.
        r"\byou(?:'ve| have| are suffering from| are showing signs of)\s+"
        r"(?:a |an |mild |moderate |severe |some )*"
        r"(?!\w*[-\s]like)"
        r"(?:acne|rosacea|eczema|psoriasis|dermatitis|melasma|vitiligo|folliculitis|seborrh)",
        "it tells the reader they have a named condition",
    ),
    (r"\bprescrib", "it prescribes something"),
    (r"\byou should (?:take|use|apply|start|stop|try)\b", "it gives treatment advice"),
    (r"\bi (?:recommend|suggest|advise)\b", "it gives advice"),
    (r"\bapply (?:a|an|the|some)\b", "it gives treatment advice"),
    (r"\b\d+\s?mg\b", "it names a dose"),
    (
        r"\b(?:retinoid|retinol|tretinoin|isotretinoin|benzoyl|salicylic|hydroquinone"
        r"|antibiotic|steroid cream)\b",
        "it names a treatment",
    ),
)


def check_output(text: str, findings: list[Finding]) -> str | None:
    """A guard, not a filter: a description that breaks the rules is dropped."""
    for pattern, reason in FORBIDDEN:
        found = re.search(pattern, text, re.IGNORECASE)
        if found:
            return f"{reason} ({found.group(0).strip()!r})."
    if len(text) > 4000:
        return "it is far longer than the four short paragraphs asked for."
    if not findings and len(text) > 600:
        return "there were no findings to describe, but it wrote at length anyway."
    return None
