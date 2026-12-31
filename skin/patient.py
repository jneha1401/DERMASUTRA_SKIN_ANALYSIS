"""The summary written for the person, under the existing product's headings.

This is the second of two summaries a report can carry, and the two are not
variations on each other:

``describe.py``   writes for a clinician reading the findings. It may not say
                  what to do about anything, at all, in any register.
``patient.py``    writes for the person whose photographs these are, under the
                  section headings the live product already uses, and those
                  headings oblige it to talk about a routine. "Your Current
                  Routine Assessment" cannot be written by something forbidden
                  to mention a cleanser.

So the line is drawn in a different place here, and it is drawn on purpose:

* **May**: name a product *category* - a cleanser, a moisturiser, sunscreen -
  and say whether the person already uses one. That is what the existing
  product's summary does, and it is the reason these sections exist.
* **May not**: name an active or a drug, give a dose, prescribe, or tell the
  reader they have a condition. ``FORBIDDEN`` below is checked after the model
  answers, and a summary that breaks it is **dropped whole**, never edited.

The headings are not the model's to choose. ``SECTIONS`` is the live product's
own list, taken from its validator (``utils/response_validator.py`` in the
Lambda service), and a section that comes back under any other heading is
discarded. Two of the nine - "What May Be Influencing Your Skin" and
"Next Step" - are optional here, because the example this page was built
against folds the first into "Skin Concern Signals & Patterns" and omits the
second. The renderer shows whatever is present, in this order, so a summary
produced by the live service drops straight in.

What the model is given: the findings as structured data, the mapped
questionnaire answers, and the lifestyle answers. No photograph, no identifier.
What it cannot do: add, remove or re-score a finding. Those are built before it
runs and are not passed back through it.

The flat labels - skin type, sensitivity level, what is missing from a routine
- are worked out here, in ``derive``, not by the model. They are the sentences
a reader is most likely to quote back, and a value that changes between two
runs of the same answers would be indefensible.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from .providers import RETRIES, ProviderError, call_groq, env, scrub
from .schemas import PatientSection, PatientSummary, Report

KEY = "gpt-oss-120b"
DISPLAY_NAME = "GPT-OSS 120B"
PROVIDER = "Groq"
MODEL_ID = "openai/gpt-oss-120b"
KEY_VAR = "GROQ_API_KEY"
KEY_HINT = "console.groq.com/keys"

#: Seven sections of a few sentences each runs to roughly 1,200 tokens, and the
#: worked example this page is built against is about 1,100. The ceiling is well
#: above that because this model reasons before it answers and Groq counts those
#: tokens against the same budget: at 2,048 one of the six sample faces came
#: back as JSON cut off mid-section. It is not set higher still because a free
#: tier counts the *requested* maximum against a per-minute budget, so an
#: over-generous ceiling here gets the clinician's description refused a moment
#: later - which is exactly what was happening before `describe.py` learned to
#: group its findings.
MAX_OUTPUT_TOKENS = 2816

#: The live product's section headings, in its own order. Do not reword one:
#: the renderer, the validator here and the service all key off the exact text.
SECTIONS: tuple[str, ...] = (
    "Your Skin, At a Glance",
    "Your Skin Type & How It Behaves",
    "Skin Sensitivity Pattern",
    "Skin Concern Signals & Patterns",
    "What May Be Influencing Your Skin",
    "What Your Skin Needs Right Now",
    "Your Current Routine Assessment",
    "Next Step",
    "Final Note",
)

#: The ones this page asks for and will not publish a summary without. The two
#: left out are accepted when present and never demanded.
REQUIRED: tuple[str, ...] = tuple(
    s for s in SECTIONS if s not in {"What May Be Influencing Your Skin", "Next Step"}
)

SYSTEM_RULES = """You are writing the skin summary that a person reads about their own skin,
for a skincare service. You are given their questionnaire answers and the findings a
photograph-based analysis produced. Write to them, as "you".

Return JSON and nothing else:

  {"sections": [{"heading": "<exact heading>", "body": "<markdown>"}, ...]}

Use these headings, exactly as written, in this order, all of them:
%(headings)s

Body formatting: blank line between paragraphs; "- " at the line start for a bullet;
"_Label:_" on its own line to introduce a group of bullets. No other markup, no headings
inside a body, no JSON inside a body.

What each section is:
1. Your Skin, At a Glance - prose, two or three sentences, no bullets. What they came
   with, what that pattern suggests, and one honest encouraging note.
2. Your Skin Type & How It Behaves - the "Skin Type:" line, a paragraph on what that
   means for them, then bullets of what this kind of skin tends towards, then a sentence
   on their climate and surroundings.
3. Skin Sensitivity Pattern - the "Sensitivity Level:" line, a paragraph, then bullets
   of what tends to irritate skin like theirs.
4. Skin Concern Signals & Patterns - three labelled groups: "_Key concerns detected:_"
   with bullets, "_Why these are connected:_" with a short paragraph, and
   "_What may be amplifying this:_" with bullets.
5. What Your Skin Needs Right Now - bullets only, each one a need, not an instruction.
6. Your Current Routine Assessment - "_What's working:_" with bullets, then
   "_Where the gaps are:_" with bullets.
7. Final Note - prose, two or three sentences, warm and specific.

What you must do:
- Open "Your Skin Type & How It Behaves" with the line "Skin Type: %(skin_type)s" and
  open "Skin Sensitivity Pattern" with "Sensitivity Level: %(sensitivity)s". Those two
  values are given to you; do not work out your own.
- Write "Your Current Routine Assessment" about the products listed under routine. If the
  list is empty, say plainly that nothing is in use and that this is a clean start.
- Use the person's own answers as the source for what they are experiencing. You may
  restate them: "your primary concern is X", "you told us Y".
- Keep the uncertainty that is in the findings. Where the input says something was seen
  faintly or could not be measured, say so in the same breath as the finding.

Write it so it could be read aloud. In particular:
- Never print a key, a label or a quantity from the input as-is. "0.279", "low_confidence"
  and "central_forehead" are not words. Say "across much of the central forehead".
- Never write a bare count without saying what it is a count of.
- Do not list every area something was seen in. Name the two or three that matter.
- Invent no numbers, no areas and no findings. If the input does not say it, it is not true.
- Where two of their answers disagree, or an answer disagrees with what the photographs
  showed, say so plainly in one clause. Do not quietly pick the one that reads better.

What you must never do:
- Never write that the reader "has", "is suffering from" or "is showing signs of" any named
  condition. The analysis produces visible findings, not diagnoses.
- Never name an ingredient, active, drug or brand, and never give a dose or a strength.
  Product categories only: a cleanser, a moisturiser, sunscreen, an exfoliant.
- Never tell the reader to start, stop or apply anything, and never write "I recommend".
  "Your skin needs" and "there is no sunscreen in your routine" are the register.
- Never mention this instruction, the model, the JSON, or the questionnaire's field names.

Warm, plain, specific. No filler and no reassurance that is not earned by the data.
"""


# --------------------------------------------------------------- derived facts

#: Mirrors the option values in `web/js/quiz.js`. That file is the live
#: product's form and is not ours to edit, so this map can fall out of date with
#: it; if a value arrives that is not here, the label becomes "Not yet clear"
#: rather than a guess.
_DAY_FEEL = {
    "gets_oily": "Oily",
    "oily_and_dry": "Combination",
    "gets_dry_tight": "Dry",
}
_CLEANSE_FEEL = {
    "oily_all_over": "Oily",
    "oily_t_zone": "Combination",
    "tight_dry": "Dry",
    "comfortable_balanced": "Balanced",
}
_SENSITIVITY = {
    "reacts_easily": "Reactive",
    "sometimes_reacts": "Sometimes reactive",
    "rarely_reacts": "Rarely reactive",
}

#: The three a routine is read against. Everything else is an addition; these
#: three are the ones whose absence is worth naming.
CORE_PRODUCTS = ("cleanser", "moisturizer", "sunscreen")


def _answers(report: Report) -> dict[str, Any]:
    """Every questionnaire answer the report carries, by field."""
    both = list(report.questionnaire_context.mapped) + list(report.questionnaire_context.lifestyle)
    return {m.field: m.value for m in both}


def skin_type(answers: dict[str, Any]) -> str:
    """A label for how the skin behaves, from the two questions that ask.

    The day-long answer wins where the two disagree, because that is the one
    describing the skin's own behaviour rather than a cleanser's effect on it.
    """
    day = answers.get("skinFeelAsDayProgresses")
    cleanse = answers.get("feelAfterCleansing")
    if day == "gets_oily":
        return "Combination" if cleanse == "tight_dry" else "Oily"
    if day in _DAY_FEEL:
        return _DAY_FEEL[day]
    if day == "stays_balanced":
        return _CLEANSE_FEEL.get(cleanse, "Balanced")
    # "varies", missing, or a value this map has not seen.
    return _CLEANSE_FEEL.get(cleanse, "Not yet clear")


def sensitivity_level(answers: dict[str, Any]) -> str:
    return _SENSITIVITY.get(answers.get("skinReactivity"), "Not yet clear")


def routine(answers: dict[str, Any]) -> dict[str, list[str]]:
    """What is in use and which of the three core products is not.

    ``["none"]`` is an answer meaning nothing is in use, not an absent answer,
    and comes back as an empty ``using`` with all three missing.
    """
    raw = answers.get("productCategories") or []
    values = [raw] if isinstance(raw, str) else list(raw)
    using = [v for v in values if v not in {"none", "other", ""}]
    return {"using": using, "missing": [p for p in CORE_PRODUCTS if p not in using]}


def derive(report: Report) -> dict[str, Any]:
    """The facts the page states flatly, worked out here rather than by a model."""
    answers = _answers(report)
    return {
        "skin_type": skin_type(answers),
        "sensitivity_level": sensitivity_level(answers),
        "routine": routine(answers),
    }


# ------------------------------------------------------------------ the request


# ------------------------------------------------------------------- wording
#
# Everything below turns the report's own vocabulary into the kind a person
# reads. It is here rather than in the prompt because a model handed
# `central_forehead`, `0.279` and `low_confidence` writes them straight back
# out - the first version of this file did exactly that, and the result read
# like a database dump with headings on it. A model cannot be asked not to use
# words it has been given; it can only be given different ones.


def _words(value: Any) -> str:
    """``oily_t_zone`` -> ``oily t zone``. The fallback, not the first choice."""
    if isinstance(value, (list, tuple)):
        return ", ".join(_words(v) for v in value)
    return str(value).replace("_", " ").strip()


#: Questionnaire values whose plain form is not just the underscores removed.
#: Anything absent falls through to `_words`, which is readable if plain.
VALUE_WORDS: dict[str, str] = {
    "oily_t_zone": "oily around the forehead, nose and chin, drier elsewhere",
    "oily_all_over": "oily all over",
    "tight_dry": "tight or dry",
    "comfortable_balanced": "comfortable and balanced",
    "stays_balanced": "stays balanced through the day",
    "gets_oily": "gets oily through the day",
    "gets_dry_tight": "gets dry or tight through the day",
    "oily_and_dry": "goes both oily and dry through the day",
    "reacts_easily": "reacts easily",
    "sometimes_reacts": "sometimes reacts",
    "rarely_reacts": "rarely reacts",
    "hot_humid": "hot and humid",
    "hot_dry": "hot and dry",
    "cold_dry": "cold and dry",
    "urban_pollution": "urban air pollution",
    "air_conditioned": "air conditioning indoors",
    "daily_reapply": "daily, with reapplication",
    "daily_once": "daily, usually once",
    "rarely_never": "rarely or never",
    "does_not_suit_me": "not used, because it does not suit them",
    "under_30_minutes": "under half an hour outdoors a day",
    "30_to_90_minutes": "half an hour to an hour and a half outdoors a day",
    "over_90_minutes": "over an hour and a half outdoors a day",
    "acne_breakouts": "acne or breakouts",
    "post_acne_marks": "marks left after spots",
    "pigmentation_dark_spots": "dark spots or patches",
    "texture_pores": "rough or uneven texture",
    "jawline_chin": "jawline and chin",
    "new_products": "new products in general",
    "exfoliating_acids": "exfoliating acids",
    "serum_treatment": "a serum or treatment",
    "moisturizer": "moisturiser",
}

#: How certain the pipeline was, said as a person would say it. The status
#: values are the report's; the words are what they mean to a reader.
STATUS_WORDS: dict[str, str] = {
    "confirmed": "seen clearly",
    "tentative": "seen, but not clearly enough to be sure",
    "low_confidence": "faint, and may not be real",
    "unable_to_assess": "visible, but a photograph cannot measure it",
    "not_assessed": "not measured",
}

SEVERITY_WORDS: dict[str, str] = {
    "minimal": "minimal",
    "mild": "mild",
    "moderate": "moderate",
    "marked": "marked",
    "not_assessed": "not graded",
}


def area_words(fraction: float) -> str:
    """A fraction of a subregion, as a quantity rather than a decimal.

    Deliberately coarse. The measurement is a fraction of a small patch of
    skin, and reporting it as "0.279" invites a reader to treat it as a
    precision the method does not have.
    """
    if fraction >= 0.5:
        return "most of the area"
    if fraction >= 0.25:
        return "a large part of the area"
    if fraction >= 0.1:
        return "a noticeable part of the area"
    return "a small part of the area"


def place_words(report_ids: list[str]) -> str:
    """Subregion and region ids as the names the region map gives them."""
    from .regions import load_region_map

    region_map = load_region_map()
    names: list[str] = []
    by_region = dict(region_map.regions)
    for place_id in report_ids:
        sub = region_map.subregion(place_id)
        name = sub.name if sub else by_region.get(place_id) or _words(place_id)
        if name.lower() not in [n.lower() for n in names]:
            names.append(name.lower())
    if len(names) <= 1:
        return names[0] if names else "an area that was not identified"
    return ", ".join(names[:-1]) + " and " + names[-1]


def grouped_findings(report: Report) -> list[dict]:
    """The findings gathered by label, rather than one row each.

    A face can carry sixty-odd separate findings, most of them the same label in
    a different subregion. Sent one by one they cost several thousand tokens and
    invite a summary that reads like a list of coordinates. Gathered, they are
    what a person actually wants to know: what was seen, where, and how much.
    Counts are summed and the largest area fraction kept, so no number here is
    smaller than what the report holds.
    """
    groups: dict[str, dict] = {}
    for f in report.findings:
        group = groups.setdefault(f.display_name, {
            "name": f.display_name,
            "regions": [],
            "total_count": 0,
            "largest_area_fraction": None,
            "severities": [],
            "statuses": [],
        })
        where = f.subregion_id or f.anatomical_region_id
        if where not in group["regions"]:
            group["regions"].append(where)
        if f.count:
            group["total_count"] += f.count
        if f.area_fraction is not None:
            largest = group["largest_area_fraction"]
            if largest is None or f.area_fraction > largest:
                group["largest_area_fraction"] = f.area_fraction
        for key, value in (("severities", f.severity.label.value), ("statuses", f.status.value)):
            if value not in group[key]:
                group[key].append(value)
    readable: list[dict] = []
    for group in groups.values():
        entry: dict[str, Any] = {
            "what_was_seen": group["name"],
            "where": place_words(group["regions"]),
            "how_sure": ", ".join(
                STATUS_WORDS.get(s, _words(s)) for s in group["statuses"]
            ),
        }
        if group["total_count"]:
            entry["how_many"] = group["total_count"]
        if group["largest_area_fraction"] is not None:
            entry["how_much"] = area_words(group["largest_area_fraction"])
        graded = [SEVERITY_WORDS.get(s, _words(s)) for s in group["severities"]
                  if s != "not_assessed"]
        if graded:
            entry["severity"] = ", ".join(graded)
        readable.append(entry)
    return readable


def _answer_lines(entries) -> list[str]:
    """Answers as ``question-ish: plain value`` lines, with no field names."""
    lines = []
    for item in entries:
        label = re.sub(r"(?<!^)(?=[A-Z])", " ", item.field).lower()
        value = item.value
        if isinstance(value, list):
            said = ", ".join(VALUE_WORDS.get(str(v), _words(v)) for v in value)
        else:
            said = VALUE_WORDS.get(str(value), _words(value))
        if said:
            lines.append(f"{label}: {said}")
    return lines


def structured_input(report: Report) -> dict:
    """Exactly what the model is allowed to see. No image, no identifier."""
    facts = derive(report)
    return {
        "skin_type": facts["skin_type"],
        "sensitivity_level": facts["sensitivity_level"],
        "routine": facts["routine"],
        "photograph_quality": _words(report.image_quality_overall.status.value),
        "what_the_photographs_showed": grouped_findings(report),
        "areas_that_could_not_be_assessed": (
            place_words([u.subregion_id for u in report.unassessed_subregions][:14])
            if report.unassessed_subregions else "none"
        ),
        "what_they_told_us": _answer_lines(report.questionnaire_context.mapped),
        "their_routine_and_life": _answer_lines(report.questionnaire_context.lifestyle),
    }


def summarise(report: Report) -> PatientSummary:
    """Ask for the summary. Any failure returns an unused summary with a reason."""
    api_key = env(KEY_VAR)
    if not api_key:
        return _unused(
            f"no key is configured. Set {KEY_VAR} in one of the .env files this project "
            f"reads, or get one at {KEY_HINT}. The key is read from the environment only "
            "and is never written into a report."
        )

    facts = derive(report)
    system = SYSTEM_RULES % {
        "headings": "\n".join(f"  {i + 1}. {h}" for i, h in enumerate(REQUIRED)),
        "skin_type": facts["skin_type"],
        "sensitivity": facts["sensitivity_level"],
    }
    payload = json.dumps(structured_input(report), indent=2)

    started = time.perf_counter()
    problem: str | None = None

    # Two attempts, and the second is told what was wrong with the first.
    #
    # The guard below is all-or-nothing by design - a summary that breaks a rule
    # is dropped whole rather than edited - and one tripped rule would otherwise
    # cost the page its whole summary. Across the six sample faces the first
    # attempt failed twice: once on truncated JSON, once on the phrase
    # "applying it". Both are the kind of slip a model corrects immediately when
    # told. What is *not* retried is a refusal to follow the rules twice: at
    # that point the summary is dropped and the note says why, because a third
    # attempt is just rolling the dice until the guard looks the other way.
    for attempt in (1, 2):
        instructions = system if problem is None else (
            f"{system}\nYour previous answer was rejected because {problem} "
            "Write the whole thing again, correcting that. Return only the JSON object."
        )
        try:
            text = call_groq(
                MODEL_ID, instructions, payload, api_key, max_tokens=MAX_OUTPUT_TOKENS
            )
        except ProviderError as error:
            detail = scrub(str(error), api_key)
            if error.transient:
                reason = f"it stayed busy across {RETRIES} attempts ({detail})."
            elif error.status in (401, 403):
                reason = (
                    f"the key in {KEY_VAR} was rejected ({detail}) Check that it is a key from "
                    f"{KEY_HINT}."
                )
            else:
                reason = f"it could not be reached ({detail})."
            return _unused(reason, elapsed=time.perf_counter() - started)

        problem = _what_is_wrong(text)
        if problem is None:
            break
        if attempt == 2:
            return _rejected(
                f"{problem} It was asked a second time with that named, and the second "
                "answer had the same fault. Nothing from it is shown.",
                round(time.perf_counter() - started, 2),
            )

    elapsed = round(time.perf_counter() - started, 2)
    sections = parse_sections(text)
    retried = "" if attempt == 1 else (
        " The first answer was rejected and it was asked again; this is the second."
    )

    return PatientSummary(
        key=KEY, display_name=DISPLAY_NAME, provider=PROVIDER, model=MODEL_ID,
        used=True, sections=sections, elapsed_s=elapsed,
        note=(
            f"Written by {DISPLAY_NAME} on {PROVIDER} from the findings and the questionnaire "
            "answers. It received no photographs and no identifiers, and it could not add, "
            "remove or re-score any finding. Skin type, sensitivity level and what is missing "
            "from the routine were worked out by this project, not by the model. The findings "
            f"and answers went to that provider, so they left this device.{retried}"
        ),
    )


def _what_is_wrong(text: str) -> str | None:
    """Why this answer cannot be published, or None if it can.

    One function so that the reason given to the reader and the reason given
    back to the model on the second attempt are the same sentence.
    """
    refusal = check_output(text)
    if refusal:
        return refusal

    sections = parse_sections(text)
    if sections is None:
        return ("it did not come back as the JSON object of sections that was asked for "
                "(it may have been cut off).")

    present = {s.heading for s in sections}
    absent = [h for h in REQUIRED if h not in present]
    if absent:
        return ("it left out " + ", ".join(repr(h) for h in absent)
                + ", and a partial summary under these headings would read as if the "
                  "missing sections had nothing to report.")
    return None


def parse_sections(text: str) -> list[PatientSection] | None:
    """Sections under known headings, in the product's order. Unknown ones dropped."""
    data = _extract_json(text)
    if not isinstance(data, dict):
        return None
    raw = data.get("sections")
    if not isinstance(raw, list):
        return None

    by_heading: dict[str, str] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        heading = str(item.get("heading", "")).strip()
        body = str(item.get("body", "")).strip()
        # A heading the product does not have is dropped rather than shown: the
        # point of these sections is that they are the same every time.
        if heading in SECTIONS and body and heading not in by_heading:
            by_heading[heading] = body
    if not by_heading:
        return None
    return [PatientSection(heading=h, body=by_heading[h]) for h in SECTIONS if h in by_heading]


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


#: What makes this a prescription rather than a summary. Narrower than
#: `describe.FORBIDDEN` in one place and identical in the rest: naming a product
#: category is allowed here, because the headings require it. Naming what goes
#: *in* the product is not, because that is the point at which a summary starts
#: telling someone what to put on their face.
FORBIDDEN: tuple[tuple[str, str], ...] = (
    (r"\bdiagnos(?:is of|ed with)\b", "it states a diagnosis"),
    (
        r"\byou(?:'ve| have| are suffering from| are showing signs of)\s+"
        r"(?:a |an |mild |moderate |severe |some )*"
        r"(?!\w*[-\s]like)"
        r"(?:acne|rosacea|eczema|psoriasis|dermatitis|melasma|vitiligo|folliculitis|seborrh)",
        "it tells the reader they have a named condition",
    ),
    (r"\bprescrib", "it prescribes something"),
    (r"\bi (?:recommend|suggest|advise)\b", "it gives advice in the first person"),
    (r"\b\d+\s?mg\b", "it names a dose"),
    # Instruction, not description. "Your skin needs daily sun protection" is
    # the register these sections are written in; "you should use a sunscreen"
    # is a different thing being said to a person about their own body.
    (r"\byou should (?:take|use|apply|start|stop|switch|try)\b", "it instructs the reader"),
    (r"\b(?:apply|applying)\s+(?:a|an|the|some|this|it)\b", "it instructs the reader"),
    # A bare imperative, which is what an instruction usually looks like once
    # the model has been told not to say "you should": "Use sunscreen daily",
    # "- Apply this at night". Anchored to the start of a sentence or a bullet
    # so that "the products you use" and "a cleanser you apply daily" - both
    # descriptions of what the person already does - are left alone. "Use of"
    # is excluded for the same reason: "use of sunscreen is the gap here" is a
    # noun, not an order.
    (
        r"(?:^|[.!?]\s+|\n\s*[-\u2022*]\s*)(?:use|apply|switch to|start using|stop using)\b"
        r"(?!\s+of\b)",
        "it instructs the reader",
    ),
    # There is deliberately no rule against "SPF 50" here. The first version had
    # one and it rejected a whole summary because the person had written
    # "Gentle cleanser and SPF 50 sunscreen" into the questionnaire and the
    # model repeated it back. Quoting someone's own product list is not a
    # prescription; the two rules above catch the case that is.
    (
        r"\b(?:retinoid|retinol|tretinoin|isotretinoin|benzoyl|salicylic|glycolic|azelaic"
        r"|niacinamide|hydroquinone|antibiotic|steroid cream)\b",
        "it names an active ingredient",
    ),
)

#: A summary this long has stopped being a summary. The example it is written
#: against is about 4,500 characters across seven sections.
MAX_LENGTH = 12000


def check_output(text: str) -> str | None:
    """A guard, not a filter: a summary that breaks a rule is dropped whole."""
    for pattern, reason in FORBIDDEN:
        found = re.search(pattern, text, re.IGNORECASE)
        if found:
            return f"{reason} ({found.group(0).strip()!r})."
    if len(text) > MAX_LENGTH:
        return "it is several times longer than these sections should run to."
    return None


def _unused(reason: str, elapsed: float | None = None) -> PatientSummary:
    return PatientSummary(
        key=KEY, display_name=DISPLAY_NAME, provider=PROVIDER, model=MODEL_ID,
        used=False, sections=[], elapsed_s=round(elapsed, 2) if elapsed is not None else None,
        note=(
            f"{DISPLAY_NAME} was asked for the summary but {reason} The measurements and the "
            "mapping on this page do not depend on it."
        ),
    )


def _rejected(reason: str, elapsed: float) -> PatientSummary:
    return PatientSummary(
        key=KEY, display_name=DISPLAY_NAME, provider=PROVIDER, model=MODEL_ID,
        used=False, sections=[], elapsed_s=elapsed,
        note=f"{DISPLAY_NAME} wrote a summary and it was rejected: {reason}",
    )
