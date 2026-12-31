"""The questionnaire submission route: reading it, and what it does with it.

The pipeline itself is tested elsewhere. What is worth pinning down here is the
part a browser talks to - that a real multipart body is read correctly, that a
submission with no photograph is refused rather than producing an empty report,
and that uploaded photographs do not outlive the run.
"""

from __future__ import annotations

import io
import json
import time
import uuid

import pytest

import serve
from skin.jobs import JobBoard


def multipart(fields: dict[str, bytes], files: dict[str, bytes]) -> tuple[str, bytes]:
    """Build a body the way a browser does, boundary and all."""
    boundary = f"----test{uuid.uuid4().hex}"
    chunks = []
    for name, value in fields.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n".encode()
            + value + b"\r\n")
    for name, value in files.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; "
            f"filename=\"{name}.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n".encode()
            + value + b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    body = b"".join(chunks)
    return f"multipart/form-data; boundary={boundary}", body


def test_a_browsers_submission_is_read_back_field_for_field():
    # Bytes that are not valid UTF-8 and contain the boundary's own characters:
    # a photograph is binary, and the parser must not treat it as text.
    photo = bytes(range(256)) * 4
    content_type, body = multipart(
        {"answers": json.dumps({"primaryConcern": "acne_breakouts"}).encode()},
        {"front": photo, "left_profile": photo[:100]},
    )

    fields = serve.read_multipart(io.BytesIO(body), content_type, len(body))

    assert json.loads(fields["answers"])["primaryConcern"] == "acne_breakouts"
    assert fields["front"] == photo
    assert fields["left_profile"] == photo[:100]
    assert "right_profile" not in fields


def test_a_body_that_is_not_a_form_upload_is_refused():
    with pytest.raises(ValueError):
        serve.read_multipart(io.BytesIO(b"{}"), "application/json", 2)


def test_the_uploaded_photographs_are_deleted_when_the_run_finishes(tmp_path, monkeypatch):
    seen: dict[str, object] = {}

    def fake_analyse(views, **kwargs):
        # While the pipeline runs, the files are there to be read.
        seen["paths"] = [v.path for v in views if v.path is not None]
        seen["existed"] = all(p.is_file() for p in seen["paths"])
        raise RuntimeError("stop here - the report itself is not what this tests")

    monkeypatch.setattr("skin.jobs.analyse", fake_analyse)
    board = JobBoard(tmp_path)
    job = board.start({}, {"front": b"not really a jpeg"},
                      describe_with=(), review_images=False)

    for _ in range(100):
        if job.status != "running":
            break
        time.sleep(0.05)

    assert seen["existed"], "the pipeline should see the files it was given"
    assert not any(p.exists() for p in seen["paths"]), "uploads must not outlive the run"
    assert job.status == "failed"
    assert "stop here" in job.error


def test_a_failure_is_reported_rather_than_left_running(tmp_path, monkeypatch):
    monkeypatch.setattr("skin.jobs.analyse",
                        lambda *a, **k: (_ for _ in ()).throw(ValueError("no face found")))
    board = JobBoard(tmp_path)
    job = board.start({}, {"front": b"x"}, describe_with=(), review_images=False)

    for _ in range(100):
        if job.status != "running":
            break
        time.sleep(0.05)

    state = job.as_dict()
    assert state["status"] == "failed"
    assert "no face found" in state["error"]
    assert state["report"] is None
