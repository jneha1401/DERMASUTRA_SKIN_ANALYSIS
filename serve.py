"""The demo server. A developer machine only - read the licence note below.

    python serve.py                      # http://localhost:8798
    python serve.py --port 9000
    python serve.py --no-review-images   # don't send crops to the vision model

Three things are served:

    /                 web/      the questionnaire and the results page
    /samples/...      samples/  the sample photographs, read-only
    /api/...                    submitting the questionnaire, and job progress

Why the photographs are not simply copied into ``web/``
-------------------------------------------------------
``web/`` is the part of this project anyone might publish. The sample photo sets
are CC BY-NC-ND 4.0 (see ``samples/ATTRIBUTION.md``): attribution required,
non-commercial, no derivatives, and the dataset card is explicit that they are
not to be put on a public page. Keeping them outside ``web/`` means publishing
``web/`` cannot publish them by accident, and ``samples/sets/`` is gitignored so
a commit cannot either. This server joins the two only on localhost.

It binds to 127.0.0.1 for the same reason, and a stronger one now that the page
accepts uploads: not to the whole network, and not to 0.0.0.0, which would put
a stranger's face on every interface of the machine. There is no authentication
here and none is implied - this is a demo harness, not a service.
"""

from __future__ import annotations

import argparse
import http.server
import json
import socketserver
import sys
from email.parser import BytesParser
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

WEB = ROOT / "web"
SAMPLES = ROOT / "samples"
DATA = WEB / "data"

#: Refuse a submission larger than this outright: three photographs, generously.
MAX_UPLOAD = 40 * 1024 * 1024

NOTE = """
  The sample photographs are CC BY-NC-ND 4.0 - attribution, non-commercial, no
  derivatives - and must not be published or shipped. See samples/ATTRIBUTION.md.
  This server listens on 127.0.0.1 only and has no authentication.
"""


def read_multipart(stream, content_type: str, length: int) -> dict[str, bytes]:
    """Field name -> raw bytes, for a multipart/form-data body.

    The standard library's ``cgi`` module did this until it was removed in
    Python 3.13, so the body is handed to the email parser instead, which is
    what multipart is. Every part comes back as bytes; what each one means is
    the caller's business.
    """
    if "multipart/form-data" not in content_type.lower():
        raise ValueError("That submission was not a form upload.")

    body = b""
    while len(body) < length:
        chunk = stream.read(min(65536, length - len(body)))
        if not chunk:
            break
        body += chunk

    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode()
    message = BytesParser().parsebytes(header + body)
    if not message.is_multipart():
        raise ValueError("That submission could not be read.")

    fields: dict[str, bytes] = {}
    for part in message.get_payload():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True)
        if payload is not None:
            fields[name] = payload
    return fields


class Handler(http.server.SimpleHTTPRequestHandler):
    """web/ at /, samples/ at /samples/, and the two API routes. Nothing else."""

    board = None          # set in main()
    describe_with = ()
    review_images = True
    patient_summary = True

    # ------------------------------------------------------------------ paths

    def translate_path(self, path: str) -> str:
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean == "/samples" or clean.startswith("/samples/"):
            # Resolve inside samples/ and refuse anything that climbs out of it.
            relative = clean[len("/samples/"):] if len(clean) > len("/samples") else ""
            target = (SAMPLES / relative).resolve()
            if target == SAMPLES or SAMPLES in target.parents:
                return str(target)
            return str(SAMPLES)
        return super().translate_path(path)

    # -------------------------------------------------------------------- api

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:                                   # noqa: N802
        clean = self.path.split("?", 1)[0]
        if clean.startswith("/api/job/"):
            job = self.board.get(clean[len("/api/job/"):])
            if job is None:
                self._json(404, {"error": "No such job."})
            else:
                self._json(200, job.as_dict())
            return
        super().do_GET()

    def do_POST(self) -> None:                                  # noqa: N802
        if self.path.split("?", 1)[0] != "/api/analyse":
            self._json(404, {"error": "No such endpoint."})
            return

        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_UPLOAD:
            self._json(413, {"error": "That submission is too large to accept."})
            return

        try:
            parts = read_multipart(self.rfile, self.headers.get("Content-Type", ""), length)
        except ValueError as error:
            self._json(400, {"error": str(error)})
            return

        raw = parts.get("answers", b"").decode("utf-8", "replace")
        try:
            answers = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            self._json(400, {"error": "The answers were not readable."})
            return
        if not isinstance(answers, dict):
            self._json(400, {"error": "The answers were not in the expected shape."})
            return

        images = {view_id: parts[view_id] for view_id in ("front", "left_profile", "right_profile")
                  if parts.get(view_id)}
        if not images:
            self._json(400, {"error": "No photograph was included, and there is "
                                      "nothing to measure without one."})
            return

        job = self.board.start(
            answers, images,
            describe_with=self.describe_with,
            patient_summary=self.patient_summary,
            review_images=self.review_images,
        )
        print(f"  analysis {job.job_id} started "
              f"({len(images)} photo(s), {sum(map(len, images.values())) // 1024} KB)")
        self._json(202, job.as_dict())

    def log_message(self, fmt, *args):      # quieter: one line, no client address
        print(f"  {fmt % args}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve the demo on this machine.")
    parser.add_argument("--port", type=int, default=8798)
    # On by default, the same as `python -m skin.run`. It costs the person at
    # the page time - the measurements take about thirty seconds, the review
    # adds roughly the slowest of its region questions on top now that they go
    # out together - and it is the least reliable part of the report. It is
    # here anyway because a whole-region second opinion is the only thing that
    # sees what per-spot measurement cannot: a forehead evenly covered in
    # bumps, where no single bump is remarkable. `--no-review-images` skips it.
    parser.add_argument("--review-images", action=argparse.BooleanOptionalAction, default=True,
                        help="Send region crops to the hosted vision model. On by default; "
                             "--no-review-images skips it and returns a report sooner.")
    parser.add_argument("--describe", action=argparse.BooleanOptionalAction, default=True,
                        help="Write the clinician's plain-language summary with gpt-oss-120b. "
                             "On by default.")
    parser.add_argument("--patient-summary", action=argparse.BooleanOptionalAction, default=True,
                        help="Write the patient-facing summary that patient.html shows. "
                             "On by default; without it that page has only the mapping.")
    args = parser.parse_args(argv)

    from skin.jobs import JobBoard             # imported here so --help stays fast

    if not (DATA / "samples.json").is_file():
        print("No data/samples.json yet - run: python tools/build_demo_data.py --quick")

    Handler.board = JobBoard(DATA)
    Handler.describe_with = ("gpt-oss-120b",) if args.describe else ()
    Handler.review_images = args.review_images
    Handler.patient_summary = args.patient_summary

    handler = partial(Handler, directory=str(WEB))
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    # Threaded: an analysis runs for minutes, and the page polls throughout.
    with socketserver.ThreadingTCPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Questionnaire:  http://localhost:{args.port}/intake.html")
        print(f"Patient page:   http://localhost:{args.port}/patient.html")
        print(f"Clinical page:  http://localhost:{args.port}/")
        print(f"Clinical page:  {'gpt-oss-120b' if args.describe else 'no summary'}"
              f"   Patient page: {'gpt-oss-120b' if args.patient_summary else 'mapping only'}"
              f"   Vision review: {'on' if args.review_images else 'off'}")
        print(NOTE)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
