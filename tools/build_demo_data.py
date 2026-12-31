"""Run the pipeline over every sample set and write what the demo page reads.

A developer-machine script, not part of the pipeline. It writes
``web/data/report-<id>.json`` for each set in ``samples/sets`` and a
``web/data/samples.json`` index the page uses to offer them.

    python tools/build_demo_data.py                       # every set, everything on
    python tools/build_demo_data.py --quick 12            # one set, no model calls
    python tools/build_demo_data.py --no-review-images    # summaries, no vision review

The photographs themselves stay in ``samples/`` and are served from there by
``serve.py``. They are never copied into ``web/``: that directory is the part
anyone might publish, and the sample licence forbids publishing them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from skin.run import ViewInput, analyse                       # noqa: E402
from skin.schemas import ViewQualityStatus                    # noqa: E402

VIEWS = (("front", "front.jpg"), ("left_profile", "left-side.jpg"),
         ("right_profile", "right-side.jpg"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", nargs="*", help="Set ids to build. Default: all of them.")
    parser.add_argument("--quick", action="store_true",
                        help="Skip the vision review and the description. Much faster.")
    # The two halves of --quick, separately, because they cost very differently.
    # The written summary is one call and about two seconds; the vision review is
    # one call per region and is the part with a daily token budget that runs
    # out. Rebuilding the index on a spent budget wants review off and the
    # summary on, and --quick cannot say that.
    parser.add_argument("--review-images", action=argparse.BooleanOptionalAction, default=None,
                        help="Send region crops to the vision model. Default: on, off under --quick.")
    parser.add_argument("--describe", action=argparse.BooleanOptionalAction, default=None,
                        help="Write the summaries. Default: on, off under --quick.")
    args = parser.parse_args(argv)

    review = (not args.quick) if args.review_images is None else args.review_images
    describe = (not args.quick) if args.describe is None else args.describe

    sets_dir = ROOT / "samples" / "sets"
    answers_file = ROOT / "samples" / "sample_answers.json"
    people = json.loads(answers_file.read_text(encoding="utf-8"))
    out_dir = ROOT / "web" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted = args.sets or sorted(p.name for p in sets_dir.iterdir() if p.is_dir())
    index = []
    for position, set_id in enumerate(sorted(wanted)):
        folder = sets_dir / set_id
        if not folder.is_dir():
            print(f"  {set_id}: no such set", file=sys.stderr)
            continue
        # One questionnaire per set rather than one for all six. The patient
        # summary is largely a reading of the answers, so six sets sharing a
        # single questionnaire would produce six near-identical summaries and
        # hide the thing the page is for.
        person = people[position % len(people)]
        answers = person["answers"]
        views = [ViewInput(view_id, folder / name if (folder / name).is_file() else None)
                 for view_id, name in VIEWS]
        report = analyse(
            views, answers=answers, subject_ref=f"sample-{set_id}",
            describe_with=("gpt-oss-120b",) if describe else (),
            patient_summary=describe,
            review_images=review,
        )
        (out_dir / f"report-{set_id}.json").write_text(report.to_json(), encoding="utf-8")

        usable = [v for v in report.views
                  if v.present and v.quality.status is not ViewQualityStatus.UNUSABLE]
        index.append({
            "id": set_id,
            "label": f"Set {set_id} · {person['label']}",
            "report": f"data/report-{set_id}.json",
            # Served by serve.py from samples/, never copied into web/.
            "photos": {view_id: f"samples/sets/{set_id}/{name}"
                       for view_id, name in VIEWS if (folder / name).is_file()},
            "findings": len(report.findings),
            "usable_views": len(usable),
        })
        print(f"  {set_id}: {len(report.findings)} findings, {len(usable)} usable view(s)")

    (out_dir / "samples.json").write_text(
        json.dumps({"sets": index}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(index)} set(s) and data/samples.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
