"""Where the data files, the model weights and the API keys live.

The ontology and the region map are shared with the dashboard, so they are read
from ``web/data/`` rather than duplicated here. One source of truth: if the two
ever disagree, the report's version fields make the page say so out loud.

**No key is stored in this project.** Both description models read their keys
from ``.env`` files that already exist elsewhere on this machine, listed in
``ENV_FILES``. Those files are read, never written, and their values are never
printed, logged or copied into a report.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_ROOT = PROJECT_ROOT / "web"
DATA_ROOT = WEB_ROOT / "data"

REGIONS_JSON = DATA_ROOT / "regions.json"
ONTOLOGY_JSON = DATA_ROOT / "ontology.json"

MODELS_ROOT = PROJECT_ROOT / "models"
FACE_LANDMARKER_TASK = MODELS_ROOT / "face_landmarker.task"

#: Where fetch_model.py gets the landmarker from.
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

#: Key files, searched in order; the first file that defines a name wins, and
#: the process environment beats all of them. The benchmark's .env is where
#: GROQ_API_KEY already lives; it does not belong to this project and is
#: gitignored where it is. The backend's is kept in the list because any further
#: model key for this project would be added there, beside the ones the Lambda
#: service already reads.
_SIBLING = PROJECT_ROOT.parent / "Dermasutra"
ENV_FILES: tuple[Path, ...] = (
    _SIBLING / "Dermasutra_internal_dashboard_backend-main"
             / "Dermasutra_internal_dashboard_backend-main" / ".env",
    _SIBLING / "llm-benchmark" / ".env",
    PROJECT_ROOT / ".env",
)


def face_landmarker_task() -> Path:
    """The landmarker model file, overridable with DERMASUTRA_FACE_LANDMARKER."""
    override = os.environ.get("DERMASUTRA_FACE_LANDMARKER")
    return Path(override) if override else FACE_LANDMARKER_TASK


def env_files() -> tuple[Path, ...]:
    """The key files to read, overridable with DERMASUTRA_ENV_FILES.

    The override is a list separated by the platform's path separator, so one
    run can point at fixtures instead of the real files.
    """
    override = os.environ.get("DERMASUTRA_ENV_FILES")
    if override is None:
        return ENV_FILES
    return tuple(Path(part) for part in override.split(os.pathsep) if part)
