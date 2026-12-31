"""Running the pipeline for a questionnaire submission, off the request thread.

The page posts answers and photographs, gets a job id back straight away, and
polls while the work happens. The alternative - holding the HTTP request open -
works on localhost but tells the person nothing while they wait, and an analysis
with the vision review takes minutes.

Only the stages are reported, never a guess at how long the whole thing takes.

Uploaded photographs are written to a temporary directory and deleted as soon as
the pipeline has read them, whether it succeeded or not. They are somebody's
face: the report, which holds measurements and no image, is what is kept.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from skin.run import ViewInput, analyse

#: view_id -> the name the page posts it under.
VIEWS = ("front", "left_profile", "right_profile")

#: Reported to the page as the work moves along. The numbers are the share of a
#: run each stage usually takes, measured on the sample sets - not a promise.
STAGES = {
    "measuring": (12, "Finding the face and measuring the skin…"),
    "reviewing": (55, "Asking for a second opinion on whole regions…"),
    "describing": (85, "Writing the summary…"),
    "writing": (96, "Saving the report…"),
}


@dataclass
class Job:
    job_id: str
    status: str = "running"            # running | done | failed
    stage: str = "measuring"
    report: str | None = None
    error: str | None = None
    started: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def as_dict(self) -> dict:
        percent, step = STAGES.get(self.stage, (0, "Starting…"))
        if self.status == "done":
            percent, step = 100, "Done."
        return {
            "job_id": self.job_id,
            "status": self.status,
            "percent": percent,
            "step": step,
            "report": self.report,
            "error": self.error,
        }


class JobBoard:
    """Every job this server has run, newest last. Small, and in memory only."""

    def __init__(self, out_dir: Path, *, keep: int = 40) -> None:
        self.out_dir = out_dir
        self.keep = keep
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def start(self, answers: dict, images: dict[str, bytes], *,
              describe_with, review_images, patient_summary=False) -> Job:
        job = Job(job_id=uuid.uuid4().hex[:12])
        with self._lock:
            self._jobs[job.job_id] = job
            # Keep the board from growing for the life of the process.
            for stale in list(self._jobs)[: -self.keep]:
                self._jobs.pop(stale, None)
        thread = threading.Thread(
            target=self._run,
            args=(job, answers, images, describe_with, review_images, patient_summary),
            daemon=True)
        thread.start()
        return job

    def _run(self, job: Job, answers: dict, images: dict[str, bytes],
             describe_with, review_images, patient_summary=False) -> None:
        folder = Path(tempfile.mkdtemp(prefix="dermasutra-upload-"))
        try:
            views = []
            for view_id in VIEWS:
                data = images.get(view_id)
                if not data:
                    views.append(ViewInput(view_id, None))
                    continue
                path = folder / f"{view_id}.jpg"
                path.write_bytes(data)
                views.append(ViewInput(view_id, path))

            job.stage = "reviewing" if review_images else "describing"
            report = analyse(
                views,
                answers=answers or None,
                subject_ref=f"intake-{job.job_id}",
                describe_with=describe_with,
                patient_summary=patient_summary,
                review_images=review_images,
            )

            job.stage = "writing"
            self.out_dir.mkdir(parents=True, exist_ok=True)
            name = f"report-intake-{job.job_id}.json"
            (self.out_dir / name).write_text(report.to_json(), encoding="utf-8")

            job.report = f"data/{name}"
            job.status = "done"
        except Exception as error:                      # reported, never swallowed
            job.status = "failed"
            job.error = f"{type(error).__name__}: {error}"
            traceback.print_exc()
        finally:
            # The photographs go now, whichever way it went.
            shutil.rmtree(folder, ignore_errors=True)
