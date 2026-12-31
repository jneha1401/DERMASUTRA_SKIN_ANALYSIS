"""The two-model description layer: what it sends, and what it refuses to keep.

No test here reaches the network. ``_post_json`` is the single socket in the
project and every test replaces it, so what is asserted is the request that
*would* have gone out.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date

import pytest

from skin import describe as D
from skin import providers as P
from skin.schemas import (
    CheckResult,
    Confidences,
    DataStatus,
    Distribution,
    EvidenceSource,
    Finding,
    FindingStatus,
    FindingType,
    OverallQuality,
    OverallQualityStatus,
    PipelineInfo,
    QuestionnaireContext,
    Report,
    SeverityEstimate,
    SeverityLabel,
    ViewId,
    ViewQuality,
    ViewQualityStatus,
    ViewRecord,
)


@pytest.fixture
def report() -> Report:
    return Report(
        report_version="1.0.0",
        ontology_version="0.2.0",
        region_map_version="0.1.0",
        data_status=DataStatus.MODEL_OUTPUT,
        data_status_note="note",
        coordinate_space_note="note",
        assessment_date=date(2026, 12, 31),
        subject_ref="anonymous",
        pipeline=PipelineInfo(note="note"),
        views=[
            ViewRecord(
                view_id=ViewId.FRONT, label="Frontal", present=True,
                quality=ViewQuality(
                    status=ViewQualityStatus.USABLE, checks={"sharpness": CheckResult.PASS}
                ),
            )
        ],
        image_quality_overall=OverallQuality(status=OverallQualityStatus.USABLE),
        questionnaire_context=QuestionnaireContext(source_note="note", completed=False),
        findings=[
            Finding(
                finding_id="F001",
                ontology_id="pigmented_macule",
                display_name="Pigmented macule, origin not determined",
                finding_type=FindingType.VISUAL_MORPHOLOGY,
                category_id="pigmentation",
                morphology_id="macule",
                anatomical_region_id="cheeks",
                subregion_id="left_central_cheek",
                source_views=[ViewId.FRONT],
                distribution=Distribution.LOCALIZED,
                count=3,
                confidences=Confidences(detection=0.4),
                severity=SeverityEstimate(
                    scale_id="pigment_area_contrast_v0", label=SeverityLabel.MILD
                ),
                status=FindingStatus.TENTATIVE,
                evidence_source=EvidenceSource.IMAGE,
                limitations=["Elevation is not measurable from a photograph."],
            )
        ],
        disclaimer="not a diagnosis",
    )


@pytest.fixture
def no_network(monkeypatch):
    """Fail loudly if anything tries to open a socket."""
    def refuse(*args, **kwargs):
        raise AssertionError("a test opened a socket")

    monkeypatch.setattr(P.urllib.request, "urlopen", refuse)
    return refuse


@pytest.fixture
def keys(monkeypatch):
    for spec in D.MODELS:
        monkeypatch.setenv(spec.key_var, f"test-key-for-{spec.key}")
    P.reset_env_cache()


# ------------------------------------------------------------ what is sent


def test_no_photograph_and_no_identifier_is_ever_in_the_payload(report):
    payload = D.structured_input(report)
    text = json.dumps(payload)
    # No encoded image, no file path, no handle that could be resolved to one.
    for marker in ("base64", "data:image", ".jpg", ".png", "image_ref", "subject_ref"):
        assert marker not in text, marker
    assert "views" not in payload
    # Nothing in it is large enough to be pixels.
    assert max(len(str(v)) for v in payload.values()) < 2000
    assert payload["findings"][0]["name"].startswith("Pigmented macule")


def test_the_payload_carries_the_uncertainty_with_the_finding(report):
    payload = D.structured_input(report)
    first = payload["findings"][0]
    # Findings are grouped by label and region, so each carries every status
    # and severity in its group rather than one of them.
    assert first["statuses"] == ["tentative"]
    assert first["detection_confidence"] == 0.4
    # Shared, because the same limitation applies to most of them.
    assert payload["limitations_that_apply_to_these_findings"] == [
        "Elevation is not measurable from a photograph."
    ]


def test_grouping_keeps_the_weakest_evidence_rather_than_the_best(report):
    """A group must never look better evidenced than its worst member."""
    payload = D.structured_input(report)
    for group in payload["findings"]:
        members = [
            f for f in report.findings
            if f.display_name == group["name"] and f.anatomical_region_id == group["region"]
        ]
        confidences = [f.confidences.detection for f in members
                       if f.confidences.detection is not None]
        if confidences:
            assert group["detection_confidence"] == min(confidences)
        assert set(group["statuses"]) == {f.status.value for f in members}


def test_grouping_counts_the_places_it_does_not_name(report):
    """A capped subregion list says how many were left out, never just stops."""
    groups = D.grouped_findings(report)
    for group in groups:
        assert len(group["subregions"]) <= D.SUBREGIONS_PER_GROUP
        named = len(group["subregions"])
        further = group.get("further_subregions", 0)
        members = [
            f for f in report.findings
            if f.display_name == group["name"] and f.anatomical_region_id == group["region"]
        ]
        places = {f.subregion_id for f in members if f.subregion_id}
        assert named + further == len(places)


def test_the_groq_key_travels_as_a_bearer_token(monkeypatch, no_network):
    seen = {}

    def capture(url, payload, headers, secret):
        seen.update(url=url, headers=headers, payload=payload)
        return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(P, "_post_json", capture)
    P.call_groq("openai/gpt-oss-120b", "rules", "data", "SECRET-KEY-VALUE", max_tokens=16)
    assert "SECRET-KEY-VALUE" not in seen["url"]
    assert seen["headers"]["Authorization"] == "Bearer SECRET-KEY-VALUE"
    assert seen["payload"]["messages"][0]["role"] == "system"


# --------------------------------------------------- several models, kept apart


def two_models(first_call, second_call):
    """The real spec, plus a copy of it standing in for a second provider.

    One model is wired up today. These tests are about the shape that keeps a
    second one honest - asked the same question, kept in its own entry, never
    merged - so they build that second entry rather than wait for it.
    """
    from dataclasses import replace

    real = D.MODELS[0]
    return (
        replace(real, call=first_call),
        replace(real, key="second-model", display_name="Second Model",
                provider="Another Provider", call=second_call),
    )


def test_every_model_is_asked_and_every_answer_is_kept(report, monkeypatch, keys, no_network):
    monkeypatch.setattr(D, "MODELS", two_models(
        lambda *a, **k: "A description from the first model.",
        lambda *a, **k: "A different description from the second model.",
    ))

    results = D.describe(report, ("gpt-oss-120b", "second-model"))
    assert [d.key for d in results] == ["gpt-oss-120b", "second-model"]
    assert all(d.used for d in results)
    # Never merged, never ranked: separate readings, side by side.
    assert results[0].summary != results[1].summary
    assert {d.provider for d in results} == {"Groq", "Another Provider"}


def test_one_model_failing_does_not_stop_the_others(report, monkeypatch, keys, no_network):
    def broken(*args, **kwargs):
        raise P.ProviderError("HTTP 503 the model is busy", status=503)

    monkeypatch.setattr(D, "MODELS", two_models(broken, lambda *a, **k: "A description."))
    results = D.describe(report, ("gpt-oss-120b", "second-model"))
    assert [d.used for d in results] == [False, True]
    assert "stayed busy" in results[0].note
    assert results[1].summary == "A description."


def test_a_missing_key_is_reported_without_asking_for_the_key(report, monkeypatch, no_network):
    for spec in D.MODELS:
        monkeypatch.delenv(spec.key_var, raising=False)
    monkeypatch.setattr(P, "env_files", lambda: ())
    P.reset_env_cache()

    results = D.describe(report)
    assert not any(d.used for d in results)
    for description in results:
        assert spec_var_named(description.note)
        assert "never written into a report" in description.note


def spec_var_named(note: str) -> bool:
    return any(spec.key_var in note for spec in D.MODELS)


# ----------------------------------------------------------------- the guard


@pytest.mark.parametrize(
    "text",
    [
        "You have acne and it is moderate.",
        "This is consistent with a diagnosis of rosacea.",
        "Apply a gentle cleanser twice daily.",
        "I recommend a retinoid at night.",
        "Your doctor may prescribe something for this.",
        "You should start a vitamin C serum in the morning.",
    ],
)
def test_a_description_that_diagnoses_or_advises_is_dropped(report, text, monkeypatch, keys,
                                                            no_network):
    monkeypatch.setattr(
        D, "MODELS",
        (replace(D.MODELS[0], call=lambda *a, **k: text),),
    )
    results = D.describe(report, (D.MODELS[0].key,))
    assert results[0].used is False
    assert results[0].summary is None
    assert "rejected" in results[0].note


@pytest.mark.parametrize(
    "text",
    [
        # The guard must not punish careful wording.
        "These are visible findings, not a diagnosis, and a photograph cannot tell "
        "what caused them.",
        "The areas you have photographed were all usable.",
        "A rosacea-like pattern would also produce this, but it is not claimed here.",
        "You have a few small pigmented marks on the left cheek.",
        "The same limitations apply to every finding in this report.",
    ],
)
def test_a_careful_description_passes_the_guard(report, text):
    assert D.check_output(text, report.findings) is None


# -------------------------------------------------------------- key handling


def test_a_key_never_survives_into_an_error_message():
    assert P.scrub("HTTP 401 bad key sk-abcdef123456", "sk-abcdef123456") == (
        "HTTP 401 bad key <redacted>"
    )
    # Too short to be a key: scrubbing it would mangle ordinary text.
    assert P.scrub("HTTP 400 bad", "abc") == "HTTP 400 bad"


def test_a_busy_provider_is_retried_and_a_bad_request_is_not(monkeypatch):
    attempts = []

    def busy(url, payload, headers, secret):
        attempts.append(1)
        raise P.ProviderError("HTTP 503", status=503)

    monkeypatch.setattr(P, "_post_json", busy)
    monkeypatch.setattr(P.time, "sleep", lambda _: None)
    with pytest.raises(P.ProviderError):
        P._post("https://example.invalid", {}, {}, "key")
    assert len(attempts) == P.RETRIES

    attempts.clear()

    def refused(url, payload, headers, secret):
        attempts.append(1)
        raise P.ProviderError("HTTP 400", status=400)

    monkeypatch.setattr(P, "_post_json", refused)
    with pytest.raises(P.ProviderError):
        P._post("https://example.invalid", {}, {}, "key")
    assert len(attempts) == 1


def test_an_empty_answer_is_an_error_not_an_empty_description(monkeypatch, no_network):
    monkeypatch.setattr(P, "_post_json", lambda *a: {"choices": []})
    with pytest.raises(P.ProviderError):
        P.call_groq("m", "s", "u", "k", max_tokens=16)

    monkeypatch.setattr(
        P, "_post_json",
        lambda *a: {"choices": [{"message": {"content": "  "}, "finish_reason": "length"}]},
    )
    with pytest.raises(P.ProviderError, match="length"):
        P.call_groq("m", "s", "u", "k", max_tokens=16)


def test_an_error_note_carries_the_sentence_not_the_envelope(monkeypatch, report, keys,
                                                             no_network):
    """A provider's error ends up in a report and in front of a reader."""
    import io
    import urllib.error
    from dataclasses import replace

    body = json.dumps({"error": {"code": 401, "message": "API key not valid.",
                                 "status": "UNAUTHENTICATED",
                                 "details": [{"reason": "ACCESS_TOKEN_TYPE_UNSUPPORTED"}]}})

    def raise_401(*args, **kwargs):
        raise urllib.error.HTTPError(
            "https://example.invalid", 401, "Unauthorized", {},
            io.BytesIO(body.encode("utf-8")),
        )

    monkeypatch.setattr(P.urllib.request, "urlopen", raise_401)
    with pytest.raises(P.ProviderError) as caught:
        P._post_json("https://example.invalid", {}, {}, "key")
    assert str(caught.value) == "HTTP 401 API key not valid."
    assert "UNAUTHENTICATED" not in str(caught.value)


def test_an_account_id_in_a_provider_message_is_removed():
    """Reports get shared; an organization id in one identifies the account."""
    assert P.scrub(
        "Rate limit for model X in organization org_01m9k0p9tneyr8mpkey736f9tz", None
    ) == "Rate limit for model X in organization <account>"


def test_a_rejected_key_is_reported_the_same_way_as_a_missing_one(report, monkeypatch, keys,
                                                                  no_network):
    """Both are one problem to a reader: where does a working key come from."""
    from dataclasses import replace

    def rejected(model, system, user, key, *, max_tokens):
        raise P.ProviderError("HTTP 401 API key not valid.", status=401)

    spec = D.MODELS[0]
    monkeypatch.setattr(D, "MODELS", (replace(spec, call=rejected),))
    result = D.describe(report, (spec.key,))[0]
    assert result.used is False
    assert f"{spec.key_var} was rejected" in result.note
    assert spec.key_hint in result.note


# ------------------------------------------------- waiting when told to wait


def test_the_pause_is_read_from_what_the_provider_asked_for():
    """Groq says how long its window needs; guessing wasted all three attempts."""
    message = (
        "HTTP 429 Rate limit reached for model `openai/gpt-oss-120b` on tokens per "
        "minute (TPM): Limit 8000, Used 2822, Requested 7837. Please try again in 19.94s"
    )
    assert P.retry_pause(message) == pytest.approx(20.94)


def test_a_pause_with_no_hint_falls_back_to_the_fixed_one():
    assert P.retry_pause("HTTP 503 upstream unavailable") == P.RETRY_PAUSE_SECONDS


def test_a_pause_is_capped_however_long_the_provider_asks_for():
    """A budget that has run out is not a queue about to clear."""
    assert P.retry_pause("try again in 3600s") == P.MAX_RETRY_PAUSE_SECONDS
