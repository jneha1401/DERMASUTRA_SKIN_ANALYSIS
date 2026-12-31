# Dermasutra skin analysis

Reads up to three face photographs, measures what is actually visible in them,
places each measurement on a named part of the face, and writes one JSON report.
A static dashboard renders that report on a 3D head. Two hosted models can be
asked, optionally, to describe the findings in plain language.

Nothing here diagnoses anything. Every label is a description of a measurement —
"a mark darker than the skin around it" — and every finding carries, in the
report itself, what could have produced that measurement instead.

## What it does

```
photos ──> landmarks (MediaPipe) ──> quality checks ──> detectors ──> region map
                                                                        │
     questionnaire answers (read-only, identifiers dropped) ────────────┤
                                                                        v
                                        fusion across views ──> severity ──> report.json
                                                                        │
                                        two models, side by side ───────┤  (optional)
                                                                        v
                                                              web/ dashboard
```

| Module | What it is responsible for |
| --- | --- |
| `skin/imaging.py` | Loading, orienting and downscaling a view. Nothing leaves memory. |
| `skin/landmarks.py` | The 468-point mesh and head pose, per view. |
| `skin/quality.py` | Sharpness, exposure, white balance, face size. A degraded view is still used, with its findings marked. |
| `skin/regions.py` | 9 regions / 48 subregions, the face frame, and placing a point into a subregion. |
| `skin/detect.py` | The measurements: discrete marks, patches, vessels, pores, regional colour and texture. |
| `skin/fusion.py` | One finding per subregion across views. Counts are maxed, never summed. |
| `skin/severity.py` | Per-scale descriptive labels. `not_assessed` is a normal outcome. |
| `skin/ontology.py` | The label vocabulary, read from the same file the dashboard reads. |
| `skin/questionnaire.py` | Read-only adapter for the existing questionnaire. Never a classifier. |
| `skin/report.py` | Assembles the report, its limitations and its escalation flags. |
| `skin/describe.py` | The optional plain-language description. |
| `skin/review.py` | The optional second opinion on the photographs. The only path that sends an image anywhere. |
| `skin/providers.py` | The only place this project opens a socket. |

## The published copy

The dashboard is on GitHub Pages:

**https://jneha1401.github.io/DERMASUTRA_SKIN_ANALYSIS/**

It is the real pages reading real reports - six people, measured by the
pipeline in this repository, with the mapping, the hover explanations and both
summaries. What it cannot do is measure a new face. That needs Python,
MediaPipe and a 3.6 MB model file, and Pages is files on a CDN.

| Page | On Pages | Locally with `serve.py` |
| --- | --- | --- |
| Clinical review (`index.html`) | Works, all six samples | Works |
| Patient summary (`patient.html`) | Works, all six samples | Works |
| Questionnaire (`intake.html`) | Shows the form, says it cannot analyse | Works end to end |

`web/data/host.json` says which copy a page is running in. It is tracked with
`"pipeline": true`, because `serve.py` does have the analysis behind it, and
the workflow overwrites it with `false` when it assembles the site. `intake.js`
reads it on load, so the visitor is told before filling in eight steps rather
than after.

An earlier version probed for a missing endpoint instead. It worked, but a
request that 404s puts a red error in the console of the published page, and a
page that logs errors invites people to go looking for a bug that is not there.
A file that exists in both copies answers the same question and stays quiet.

`.github/workflows/pages.yml` does the deploy on every push to `main`. It
copies `web/` to the site root and `samples/` underneath it, which is exactly
the layout `serve.py` serves, so no path in the pages has to change. To turn it
on in a fork: **Settings → Pages → Source: GitHub Actions**.

## Running it

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m skin.fetch_model          # 3.8 MB face landmarker
.venv/Scripts/python.exe -m skin.run \
    --front front.jpg --left left-side.jpg --right right-side.jpg \
    --answers answers.json \
    --out run_output/report.json
```

Any one view is enough; the report says which parts of the face no view covered.
`--answers` is optional and read-only.

Add `--patient-summary` to also write the summary `patient.html` shows. It is a
second hosted call, off by default here and on in `serve.py`, and it reads the
findings and the questionnaire — never a photograph.

To view the result, serve `web/` and give it the report:

```bash
cp run_output/report.json web/data/report.json
python -m http.server 8790 --directory web
```

### The optional description

```bash
.venv/Scripts/python.exe -m skin.run ... --out report.json --describe
```

One model is asked today:

| Key | Model | Served by | Key read from |
| --- | --- | --- | --- |
| `gpt-oss-120b` | `openai/gpt-oss-120b` | Groq | `GROQ_API_KEY` |

`report.descriptions` is a list, and `MODELS` in `skin/describe.py` is a list,
because a second model belongs here: two independent readings of the same
findings show where the wording is forced by the data and where it is the
model's own choice, which one blended paragraph would hide. Answers are never
merged or ranked. Adding one back is a transport function and one `ModelSpec`.

Each model is given **structured findings only** — labels, counts, confidences,
region names. No photograph is encoded into any request, and the questionnaire
adapter has already dropped name, email, phone, location and referral source
before a report exists. A model cannot add, remove, relabel or re-score a
finding: the findings are built before it runs. A description that diagnoses or
gives treatment advice is dropped, not edited, and the report says so.

The findings themselves **do** leave the machine when you pass `--describe`, and
every description says that in its own note. Without the flag nothing is sent
anywhere.

Keys are read from the process environment first, then from the `.env` files
listed in `skin/paths.py` — including the ones already in the Dermasutra backend
and `llm-benchmark` checkouts beside this one. They are never printed, never
written into a report, and scrubbed out of any provider error. See `.env.example`.

## What is not in this repository

Three things are deliberately absent. If you have just cloned this and
something seems missing, it is one of these.

| Not here | Why | How to get it |
|---|---|---|
| **Any API key** | Read from the environment and from the `.env` files listed in `skin/paths.py`. This project never writes one. `.env`, `.env.*` and `.claude/` are gitignored; `.env.example` is tracked and holds only variable names. | Put `GROQ_API_KEY=...` in a `.env` beside this README. |
| **`models/face_landmarker.task`** | 3.8 MB of Google's model weights, not ours to redistribute. | `python -m skin.fetch_model` |
| **`.venv/`** | Yours, not mine. | `python -m venv .venv` then install `requirements.txt` |

The six sample reports in `web/data/` **are** tracked, which is a change from
how this repository started. They are build output, and build output usually
has no business being committed — but the published page is static, so either
the reports ship or the live site has nothing to render. Rebuild them with
`python tools/build_demo_data.py --quick`. A run of your own photographs is
still ignored: `web/data/report.json` and `web/data/report-intake-*.json` stay
out, because those are about somebody who did not consent to a public dataset.

A key never reaches a report, a log or a page. `skin/providers.py` scrubs the
key and the account handle out of every provider error before it is stored, so
a note saying why a model failed shows `<account>`, not who you are. Reports
carry no name, email, phone or location either — the questionnaire adapter
drops those before a report exists, and says in `questionnaire_context.missing`
that it did.

## Sample photographs

`samples/sets/<id>/{front,left-side,right-side}.jpg` - six people from the public
preview of UniData's *Facial Skin Condition Dataset*, plus
`samples/sample_answers.json`, the existing questionnaire's own answer object.
They moved here when the earlier `skin-map-demo` was retired.

### Credit and licence

The photographs are not this project's. They are redistributed here unmodified,
with credit, under the dataset's own terms:

> **UniData**, *Facial Skin Condition Dataset* (public preview).
> <https://huggingface.co/datasets/UniDataPro/facial-skin-condition-dataset>
> Licensed **CC BY-NC-ND 4.0** — attribution, non-commercial, no derivatives.

What each condition means in practice, because they are not equally forgiving:

- **BY** — credit UniData and link the dataset. This section and
  `samples/ATTRIBUTION.md` do.
- **NC** — non-commercial only. A prototype or a public code repository is the
  ordinary reading of that. A sales demo, a pitch, a marketing page or anything
  sold is not, and that call belongs to whoever is making it.
- **ND** — verbatim copies may be passed on; adaptations may not. The files
  here are untouched for that reason, and the reports computed from them are
  **not** in the repository: `web/data/report-*.json` is gitignored, because a
  report is derived from a photograph and that is the case ND covers. One
  command rebuilds them, below.

These are identifiable faces. The subjects consented to the dataset, which is
not the same as consenting to every later use of it. Before reusing them for
anything, read **`samples/ATTRIBUTION.md`** in full.

```bash
.venv/Scripts/python.exe -m skin.run \
  --front samples/sets/12/front.jpg \
  --left  samples/sets/12/left-side.jpg \
  --right samples/sets/12/right-side.jpg \
  --answers samples/sample_answers.json \
  --out web/data/report.json --describe
.venv/Scripts/python.exe -m http.server 8798 --directory web
```

## The demo page

`serve.py` is the demo. It serves `web/` at `/` and `samples/` at `/samples/`, so
the page can show the photographs a report was made from next to the findings,
with every measured mark drawn on them.

```bash
python tools/build_demo_data.py     # a report per sample set, 2-3 min each
python serve.py                     # http://localhost:8798
```

### Two pages onto one report

A report is read by two people with different questions, so it has two pages.
Neither can change a finding: both load a report that was finished before
either of them ran, and both take `?report=`, so the link between them carries
whichever report is open.

| | `index.html` — clinical review | `patient.html` — your skin summary |
|---|---|---|
| For | somebody deciding what to do | the person the face belongs to |
| Shows | every finding, confidence, severity, limitation; filters; the JSON | the summary under the product's own headings, the face, the photographs |
| Explains a mark by | a table row and a detail panel | hovering it |

The patient page's summary is written by `skin/patient.py`, under the section
headings the live service already uses — "Your Skin, At a Glance", "Your Skin
Type & How It Behaves", and the five that follow them. The headings are taken
from that service's own validator, not invented here, and a section arriving
under any other heading is dropped. Two of its nine sections, "What May Be
Influencing Your Skin" and "Next Step", are rendered if present and never
required, so a summary produced by the live service drops straight in.

Three things on that page are **not** written by a model. Skin type,
sensitivity level and which of a cleanser, a moisturiser and sunscreen are
missing from the routine are worked out in `skin/patient.py` from the
questionnaire, because they are the lines a reader is most likely to quote
back and a value that moved between two runs of the same answers would be
indefensible. The model is given them and told to print them as handed over.

Hovering any mark — on the 3D head or on a photograph — fills the panel beside
it: what the thing is in plain words (from `plain_language` in
`web/data/ontology.json`, one sentence per ontology entry), where it is, how
much of the area it covers, and how sure the pipeline was. Marks are reachable
by keyboard as well; focus does the same as hover.

After an intake submission the page the person lands on is `patient.html`. The
clinical view is one click away in the header, and vice versa.

`tools/build_demo_data.py` writes `web/data/report-<id>.json` for each set and a
`web/data/samples.json` index. The page shows a **Sample set** picker when that
index is there, and no picker at all when it is not - so a published copy of
`web/`, which would have neither the index nor the photographs, is the ordinary
one-report page with nothing sample-related in it. Pass `--quick` to skip the
vision review and the written description, which is most of the time.

Two things the photo panel is careful about, because a picture of marks on a
face is believed more readily than a table of numbers:

- A **ring** is a mark measured at that place. A **wash** is an area finding,
  where the shape is the subregion the measurement was taken across, not the
  outline of anything that was seen. They are different claims, so they are
  drawn differently and each can be switched off on its own. Washes sit behind
  rings deliberately: the weaker claim should not shout over the stronger one.
- Nothing in the panel comes from the questionnaire, and nothing is mirrored from
  one side of the face to the other. Every shape is a bounding box the detector
  recorded, in the view it recorded it in. If one is in the wrong place, the
  measurement is wrong, which is the point of being able to look.

There is no questionnaire on this page, and that is deliberate - see
`prompts` rule 1 in the original brief: the questionnaire is the existing
product's and must not be rebuilt, reworded or duplicated here. The pipeline is
handed its answers with `--answers <file>` and reads them; the page shows them
under **Questionnaire context**, with what each one was used for and which
fields were missing.

The server binds to `127.0.0.1`, and the photographs stay outside `web/` so that
publishing `web/` cannot publish them.

## The questionnaire

`web/intake.html` is the assessment itself: the existing Dermasutra
questionnaire, photographs, and the report that comes back.

```bash
python serve.py          # http://localhost:8798/intake.html
```

    the questionnaire  ->  POST /api/analyse  ->  the pipeline measures the photos
                                              ->  gpt-oss-120b writes the summary
                                              ->  index.html?report=... shows it

`web/js/quiz.js` is **copied, not written**. It is the live site's questionnaire
(www.dermasutra.in/quiz) - the same eight steps, questions, answer values,
wording, conditional follow-ups and required rules - carried over from the
earlier demo. The brief is explicit that the questionnaire is the existing
product's and must not be recreated, reworded, re-scored or extended, so this
project reuses the faithful copy and changes nothing inside it. If the live site
changes, re-copy the file. What belongs to this project is everything after
`onSubmit`, which is `web/js/intake.js`.

Three things the flow does on purpose:

- **Uploaded photographs are deleted as soon as they have been read**, whether
  the run succeeded or failed (`skin/jobs.py`). What is kept is the report,
  which holds measurements and no image.
- **The result page shows photographs only when they belong to the report it is
  showing.** An intake report gets no photo panel, because those photographs are
  gone - rather than a sample person's face appearing beside somebody else's
  findings.
- **The vision review is on in the web flow too**, the same as
  `python -m skin.run`. It is the slowest step and the least reliable one - on
  the one sample face where a person said what they saw, a forehead covered in
  small bumps, it called that forehead largely smooth - but it is the only part
  that looks at a whole region, which is exactly the case per-spot measurement
  misses. The person at the page is told before they submit that crops leave the
  machine, and the report records what came back, or that nothing did, in
  `vision_review`. `python serve.py --no-review-images` skips it.

  The region questions no longer go out one after the next - they are
  independent, so they are asked at once (`skin/review.py`). That took the
  review from about two and a half minutes to roughly the slowest single
  question, when the model has quota left to answer at all.

Measured on a three-photo submission: about **30 seconds** end to end with the
review off, of which the gpt-oss summary is under two. With the review on, add
the slowest region question - or, when the day's token budget for the vision
model is spent, about a minute of retries that produce nothing but a note in
`vision_review` saying so. That budget is a daily quota, not a code fault, and
nothing else in the report depends on it.

The summary is written by **gpt-oss-120b** through Groq, which needs
`GROQ_API_KEY` in `.env`. Without a key the report still comes back with every
measurement; the summary section says it was not produced, rather than going
missing. `python serve.py --no-describe` skips it deliberately.

## Tests

```bash
.venv/Scripts/python.exe -m pytest
```

136 tests, no network. The one socket in the project (`providers._post_json`) is
replaced in every test that touches a model, so what is asserted is the request
that *would* have gone out.

Some fixtures read the existing questionnaire's sample answers and photo sets
from the `Dermasutra` checkout beside this one. Nothing is copied in.

## What it cannot do

The report carries this list too, so a reader sees it without reading the code.

- **No elevation.** A photograph cannot separate a flat mark from a raised one,
  so pustules, nodules and cysts are never reported. A severe inflammatory
  presentation is therefore under-called, not over-called.
- **No scars.** Separating an atrophic scar from an enlarged pore needs oblique
  lighting these captures do not control for.
- **No malignancy screening.** Ever. A changing, asymmetric or multi-coloured
  lesion needs a person, and the report says so.
- **No vessel widths.** A surface vessel is finer than one pixel at a normal
  capture. What is measured is a fine red line, which a crease or a stray hair
  also produces — hence `telangiectasia_like`, capped at low confidence.
- **No pore counts.** A single follicular opening is at or below the resolution
  of the photograph. Pore prominence is a density over an area.
- **Nothing at a grazing angle.** Skin a view sees edge-on is measured but not
  placed; a finding needs a view that sees the surface squarely.
- **Nothing under hair.** A fringe, a brow and a beard read as fields of dark
  marks, so hair is removed before anything is measured, and the skin under and
  just around it goes with it. Those areas are not assessed, not assessed as
  clear. Where hair can fall or grow, a genuinely dark patch can be taken for
  hair and dropped; on the cheeks, nose and around the eyes the question is
  never asked, because there that trade would cost more than it is worth.
- **No validated scales.** Every severity scale is marked `validated: false`.
  They are ordered descriptive labels over measurements this pipeline made, not
  clinical grades.
- **No score.** There is no "skin health score", because there is no defensible
  way to define one from these measurements.

## Notes on two things that are easy to get wrong

**Sides are the subject's own.** The subject's right cheek is on the left of a
frontal photograph. `web/data/regions.json` names sides anatomically and
`tests/test_mapping.py` holds that line; getting it backwards mirrors every
finding in the report.

**A mark is drawn where it was measured.** The report carries a `spots` list per
finding: the measured centroid of each mark in the face frame, `u` an angle
around the head and `v` a height. The page draws one marker per spot, sized by
the measured diameter. Only a finding that is an area rather than a set of marks
— redness over a cheek, shine on a nose — is drawn at the subregion's anchor,
and then at `sqrt(area_fraction)` of the subregion's width. Nothing on the head
is positioned by guesswork, and `area_fraction` always means *of this
subregion*.

**The horizontal is an angle, not a distance.** `FaceFrame.to_face_surface`
models the head as a cylinder running from -70° at the subject's right ear to
+70° at their left, and inverts the view's own yaw out of the measurement. A
face is not flat: without this, marks drift outwards towards the ear in a
frontal photograph and sideways in a profile. Pitch is reported but not
modelled, so v stays linear.

**A second opinion runs by default, and it is the only thing that sends a
photograph anywhere.** The pipeline crops each anatomical region out of the
photographs at the resolution they were taken at and asks a hosted vision model
how each one looks. `--no-review-images` turns it off and keeps every photograph
local; `vision_review.images_left_device` in any report says which of the two
happened, so a report is never ambiguous about it. With no key configured
nothing is sent and the report says so. It runs after the findings are assembled
and frozen, and its answers land in `report.vision_review` and nowhere
else: it cannot add, remove, relabel or re-score a finding, and the schema gives
it nowhere to put a position. Nothing travels with the crops - no questionnaire
answers, no identifiers, and a re-encoded JPEG carries none of the original
file's EXIF.

Calibrated against the one sample face where a person said what they saw, a
forehead covered in small bumps: shown the whole face downscaled, the model
called every region "smooth"; shown a close crop and asked in plain words, it
said "a dense texture of many small, raised bumps"; asked to classify that same
crop, "slightly uneven" - the same answer a control region got. As shipped it
separates regions from one another but still calls that forehead largely smooth.
So it is presented as an impression, not a check, in the report and on the page,
and its own sentence is kept beside its classification because the sentence is
where the information turned out to be.

**"Not assessed" is drawn, not just listed.** A subregion was previously counted
as covered if a view *faced* it. On the face this was written for, the left and
right forehead had zero visible skin in all three views - hair over both - and
were still reported as assessed, which on the page is indistinguishable from
clear. Coverage now comes from the mask: a subregion no view sees measurable
skin in is unassessed, with a reason saying so, and the head draws it hatched in
grey. Every part of a region is now either a finding or visibly not assessed.

**A finding covers the area it is in, not the subregion that happened to clear
the bar.** The subregion map is something we drew; a condition has not read it.
On the face this was written for, the upper forehead measured 3.33 over 855 px
of visible skin while the central forehead below it - 3147 px, the part a person
looks at - measured 2.09 and was left out, so the page drew a mark over the top
quarter of a forehead and called it the forehead. A reported subregion now
carries its neighbours in the same anatomical region that are already most of
the way to the bar (80% of it). One pass, never onto another region.

**A region is judged against other faces as well as against this one.** Every
regional detector asks which subregion stands out from the rest of *this* face,
which is what stops a prototype announcing seventy findings. It has a blind
spot: a condition that covers a whole forehead raises every forehead subregion
together, so none of them stands out and the lot goes unreported. `_standouts`
therefore has a second arm - a level calibrated across the sample faces (159
subregion measurements; the median sits at 1.29 and the 90th percentile at 2.10)
at which a subregion is reported whatever its neighbours do. A condition that
covers the face *evenly*, with nothing smoother to measure against, is still
invisible to this, and that is stated in the report's limitations.

**Texture is reported as texture, not as dryness.** A photograph lit from the
front records a raised bump, a flake and a rough patch as the same small change
in shading. The finding is `uneven_surface_texture` - the surface is not smooth
here - with closed comedones, folliculitis, scaling and product residue listed
as differentials of each other. Elevation is not measured, and the entry says
so. Two scales are recorded: the fine one decides, the follicular one is a hint
about which differential fits.

**Thresholds are stated, not validated.** Every cut-off in `skin/detect.py` is a
named constant with the reasoning next to it, including where the reasoning is
only "this is where the measurement stops meaning anything". None of them was
fitted to labelled data, because there is none here.

## Licence

Three different licences apply to three parts of this repository. They are not
interchangeable, and the most permissive one does not cover the part most
likely to get someone into trouble.

| Part | Licence | What it allows |
|---|---|---|
| **The code** — everything outside `samples/sets/` and `web/vendor/` | **MIT**, see [`LICENSE`](LICENSE) | Use, modify, sell, redistribute. Keep the copyright notice. |
| **`samples/sets/`** — the 18 sample photographs | **CC BY-NC-ND 4.0**, UniData | Redistribute **unmodified**, with credit, **non-commercially**. No adaptations. See [`samples/ATTRIBUTION.md`](samples/ATTRIBUTION.md). |
| **`web/vendor/head/`** — the 3D head mesh | **CC0 1.0**, MakeHuman | Anything. No credit required; [`web/vendor/head/ATTRIBUTION.md`](web/vendor/head/ATTRIBUTION.md) gives one anyway. |

**The MIT licence on the code does not extend to the photographs.** Taking this
repository and using it commercially means replacing the contents of
`samples/sets/` first — the code is yours to use that way, the faces are not.
Dropping any folder of `front.jpg` / `left-side.jpg` / `right-side.jpg` into
`sets/` is all that takes; the demo picks it up automatically.

`web/js/quiz.js` is a faithful copy of the existing product's questionnaire and
is not this project's to change — see **The questionnaire** above.
