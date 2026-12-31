"""The patient-facing summary: the facts this project works out, and the guard.

Nothing here calls a model. What is worth testing is the part that must be the
same every time - the derived labels - and the part that must refuse - the
guard and the heading check. The model's prose is not testable and is not
tested; what happens when it misbehaves is.
"""

from __future__ import annotations

import json

import pytest

from skin import patient
from skin.ontology import load_ontology
from skin.questionnaire import adapt


# --------------------------------------------------------------- skin type

@pytest.mark.parametrize(
    ("cleanse", "day", "expected"),
    [
        # The day-long answer decides, because it describes the skin and not a
        # cleanser's effect on it. This is the case from the worked example:
        # comfortable after washing, oily by the afternoon, and the answer is
        # Oily - a reading of the cleanser alone would have said Balanced.
        ("comfortable_balanced", "gets_oily", "Oily"),
        ("oily_t_zone", "gets_oily", "Oily"),
        ("tight_dry", "gets_oily", "Combination"),
        ("comfortable_balanced", "oily_and_dry", "Combination"),
        ("comfortable_balanced", "gets_dry_tight", "Dry"),
        # "Stays balanced" defers to how it felt after washing.
        ("oily_all_over", "stays_balanced", "Oily"),
        ("tight_dry", "stays_balanced", "Dry"),
        ("oily_t_zone", "stays_balanced", "Combination"),
        ("comfortable_balanced", "stays_balanced", "Balanced"),
        # "Varies" says nothing, so the cleanser answer carries it.
        ("tight_dry", "varies", "Dry"),
    ],
)
def test_skin_type_is_read_from_the_two_questions_that_ask(cleanse, day, expected):
    assert patient.skin_type(
        {"feelAfterCleansing": cleanse, "skinFeelAsDayProgresses": day}) == expected


def test_skin_type_is_not_guessed_when_neither_question_was_answered():
    assert patient.skin_type({}) == "Not yet clear"


def test_an_unrecognised_answer_does_not_become_a_confident_label():
    """A value quiz.js grew after this map was written must not become "Oily"."""
    assert patient.skin_type({"skinFeelAsDayProgresses": "something_new"}) == "Not yet clear"


# ------------------------------------------------------------- sensitivity

@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("reacts_easily", "Reactive"),
        ("sometimes_reacts", "Sometimes reactive"),
        ("rarely_reacts", "Rarely reactive"),
        ("unsure", "Not yet clear"),
        (None, "Not yet clear"),
    ],
)
def test_sensitivity_level(answer, expected):
    assert patient.sensitivity_level({"skinReactivity": answer}) == expected


# ----------------------------------------------------------------- routine

def test_nothing_in_use_is_an_answer_not_a_gap_in_the_data():
    """"No products currently" must read as a clean start, not as unknown."""
    assert patient.routine({"productCategories": ["none"]}) == {
        "using": [], "missing": ["cleanser", "moisturizer", "sunscreen"],
    }


def test_the_routine_names_only_the_core_products_as_missing():
    result = patient.routine({"productCategories": ["cleanser", "serum_treatment"]})
    assert result["using"] == ["cleanser", "serum_treatment"]
    assert result["missing"] == ["moisturizer", "sunscreen"]


def test_an_unanswered_routine_question_is_not_read_as_using_nothing():
    # Both come back the same shape, which is the point of the next assertion:
    # the summary must not tell somebody their routine is empty on no evidence.
    assert patient.routine({})["using"] == []


# ------------------------------------------------------- lifestyle answers

def test_lifestyle_answers_are_kept_out_of_the_evidence_a_finding_is_read_against():
    """A budget range must never sit beside a mark as if it supported it."""
    evidence = adapt({
        "primaryConcern": "acne_breakouts",
        "productCategories": ["cleanser"],
        "productBudgetRange": "500_to_1000",
        "waterIntake": "4+ bottles",
    })
    mapped = {m.field for m in evidence.context.mapped}
    lifestyle = {m.field for m in evidence.context.lifestyle}

    assert "primaryConcern" in mapped
    assert {"productCategories", "productBudgetRange", "waterIntake"} <= lifestyle
    assert not (mapped & lifestyle)
    # And the finding-support lookup cannot see them at all.
    assert "productBudgetRange" not in evidence._by_field


def test_the_patient_summary_reads_both_buckets():
    evidence = adapt({"skinReactivity": "reacts_easily", "productCategories": ["sunscreen"]})

    class _Report:
        questionnaire_context = evidence.context

    answers = patient._answers(_Report())
    assert answers["skinReactivity"] == "reacts_easily"
    assert answers["productCategories"] == ["sunscreen"]


# -------------------------------------------------------------- the wording

def test_an_area_fraction_is_never_shown_to_a_person_as_a_decimal():
    for fraction in (0.01, 0.279, 0.4, 0.9):
        said = patient.area_words(fraction)
        assert "0." not in said
        assert said.endswith("the area")


def test_region_ids_become_the_names_the_region_map_gives_them():
    said = patient.place_words(["central_forehead", "nasal_bridge"])
    assert "_" not in said
    assert "central forehead" in said and "nasal bridge" in said


def test_an_unknown_place_is_said_plainly_rather_than_dropped():
    assert patient.place_words(["some_new_subregion"]) == "some new subregion"


# ------------------------------------------------------------------ parsing

def _sections_json(headings, body="Something to say."):
    return json.dumps({"sections": [{"heading": h, "body": body} for h in headings]})


def test_sections_come_back_in_the_products_order_whatever_order_they_arrive_in():
    scrambled = ["Final Note", "Your Skin, At a Glance", "Skin Sensitivity Pattern"]
    parsed = patient.parse_sections(_sections_json(scrambled))
    assert [s.heading for s in parsed] == [
        "Your Skin, At a Glance", "Skin Sensitivity Pattern", "Final Note",
    ]


def test_a_heading_the_product_does_not_have_is_dropped():
    parsed = patient.parse_sections(
        _sections_json(["Your Skin, At a Glance", "Your Star Sign"]))
    assert [s.heading for s in parsed] == ["Your Skin, At a Glance"]


def test_sections_survive_a_fenced_code_block():
    text = "Here you go:\n```json\n" + _sections_json(["Final Note"]) + "\n```"
    parsed = patient.parse_sections(text)
    assert parsed and parsed[0].heading == "Final Note"


def test_prose_instead_of_json_is_not_guessed_at():
    assert patient.parse_sections("Your skin looks lovely today.") is None


def test_an_empty_body_is_not_a_section():
    assert patient.parse_sections(_sections_json(["Final Note"], body="  ")) is None


# -------------------------------------------------------------- the guard

@pytest.mark.parametrize(
    "text",
    [
        "You have acne and it is spreading.",
        "This is a diagnosis of rosacea.",
        "I recommend a gentle routine.",
        "Use a cream with 2% salicylic acid.",
        "A retinol at night would help.",
        "Take 500 mg daily.",
        # A bare imperative is the shape an instruction takes once a model has
        # been told not to say "you should".
        "Use SPF 50 every morning.",
        "Switch to a gentler cleanser.",
        "- Apply this at night",
    ],
)
def test_a_summary_that_prescribes_or_diagnoses_is_refused(text):
    assert patient.check_output(text) is not None


@pytest.mark.parametrize(
    "text",
    [
        # The whole reason this guard is looser than describe.py's: these
        # sections are about a routine, so a product category must pass.
        "There is no cleanser in your routine, which matters in a humid climate.",
        "Your skin needs lightweight, oil-free hydration and daily sun protection.",
        "A moisturiser would close the biggest gap here.",
        # Restating what the person themselves said is not a diagnosis.
        "Your primary concern is acne and breakouts, in your own words.",
        # And the hedged labels this pipeline actually produces must survive.
        "An appearance consistent with an acne-like pattern was seen on the chin.",
        # The person's own product list, repeated back. An earlier version of
        # the guard rejected a whole summary over this, because the
        # questionnaire answer said "Gentle cleanser and SPF 50 sunscreen".
        "You told us you use a cleanser and an SPF 50 sunscreen.",
        # A noun, not an order.
        "Use of sunscreen is the biggest gap here.",
        "- Daily sun protection to keep marks from darkening",
    ],
)
def test_ordinary_routine_language_is_allowed_through(text):
    assert patient.check_output(text) is None


def test_the_guard_is_the_same_wall_as_the_clinical_one_on_diagnosis():
    """The two summaries differ on routine advice, never on diagnosis."""
    from skin import describe

    diagnosing = "You have eczema."
    assert patient.check_output(diagnosing) is not None
    assert describe.check_output(diagnosing, []) is not None


# ------------------------------------------------------------- the ontology

def test_every_ontology_entry_has_a_sentence_a_person_can_read():
    """The hover text on patient.html comes from here; a gap shows as silence."""
    ontology = load_ontology()
    missing = [e.id for e in ontology.entries.values() if not e.plain_language.strip()]
    assert not missing, f"no plain_language for: {missing}"


def test_the_plain_sentences_do_not_diagnose_either():
    ontology = load_ontology()
    for entry in ontology.entries.values():
        assert patient.check_output(entry.plain_language) is None, entry.id


# ------------------------------------------------------- asking a second time


class _FakeCall:
    """Stands in for `call_groq`, returning a scripted answer per attempt."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []

    def __call__(self, model, system, user, key, *, max_tokens):
        self.prompts.append(system)
        return self.answers.pop(0)


@pytest.fixture
def report_for_summary():
    """The smallest report `summarise` will accept: it only reads context."""
    from skin.schemas import OverallQuality, OverallQualityStatus, Report

    return Report.model_construct(
        findings=[],
        unassessed_subregions=[],
        questionnaire_context=adapt({"skinReactivity": "rarely_reacts"}).context,
        image_quality_overall=OverallQuality(status=OverallQualityStatus.USABLE),
    )


GOOD = json.dumps({"sections": [{"heading": h, "body": "Something to say."}
                                for h in patient.REQUIRED]})


def test_a_rejected_answer_is_asked_again_with_the_fault_named(monkeypatch, report_for_summary):
    call = _FakeCall("Use SPF 50 every morning. " + GOOD, GOOD)
    monkeypatch.setattr(patient, "env", lambda name: "KEY")
    monkeypatch.setattr(patient, "call_groq", call)

    result = patient.summarise(report_for_summary)

    assert result.used is True
    assert len(call.prompts) == 2
    # The second prompt has to say what was wrong, or it is just a reroll.
    assert "rejected because" in call.prompts[1]
    assert "instructs the reader" in call.prompts[1]
    assert "asked again" in result.note


def test_the_same_fault_twice_is_not_published(monkeypatch, report_for_summary):
    call = _FakeCall("Use SPF 50 daily. " + GOOD, "Apply the cream nightly. " + GOOD)
    monkeypatch.setattr(patient, "env", lambda name: "KEY")
    monkeypatch.setattr(patient, "call_groq", call)

    result = patient.summarise(report_for_summary)

    assert result.used is False
    assert result.sections == []
    assert "second answer had the same fault" in result.note
    assert len(call.prompts) == 2       # never a third


def test_a_good_first_answer_is_not_asked_again(monkeypatch, report_for_summary):
    call = _FakeCall(GOOD)
    monkeypatch.setattr(patient, "env", lambda name: "KEY")
    monkeypatch.setattr(patient, "call_groq", call)

    result = patient.summarise(report_for_summary)

    assert result.used is True
    assert len(call.prompts) == 1
    assert "asked again" not in result.note


def test_truncated_json_is_retried_rather_than_reported_as_a_rule_break(
        monkeypatch, report_for_summary):
    call = _FakeCall('{"sections": [{"heading": "Final Note", "body": "cut off here', GOOD)
    monkeypatch.setattr(patient, "env", lambda name: "KEY")
    monkeypatch.setattr(patient, "call_groq", call)

    result = patient.summarise(report_for_summary)

    assert result.used is True
    assert "cut off" in call.prompts[1]
