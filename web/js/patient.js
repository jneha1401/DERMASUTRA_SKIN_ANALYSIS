// The page the person reads about their own skin.
//
// index.html and this page render the same report and share every module that
// draws a face. They differ in what they are for, and that difference is worth
// stating because it is the only reason two pages exist:
//
//   index.html    an instrument. Every finding, every confidence, every
//                 limitation, filterable, for somebody deciding what to do.
//   patient.html  a letter. The summary under the product's own headings, the
//                 same marks on the same face, and an explanation of any mark
//                 you point at. Nothing to configure.
//
// Neither page can change a finding. Both read a report that was finished
// before either of them loaded.
//
// What is deliberately absent here: confidence numbers, severity grades as
// words like "marked", ontology ids, and the filter controls. They are all one
// click away on the clinical page, and the link to it is in the header on
// every report. Hiding them from this page is a judgement about what helps a
// person read their own face, not about what they are allowed to see.

import { createFace3D } from './face3d.js';
import { createFaceMap2D } from './facemap2d.js';
import { createPhotoPanel } from './photos.js';
import { loadRegionMap, subregion } from './regions.js';

const $ = (selector) => document.querySelector(selector);

const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => (
  { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
));

const state = {
  report: null,
  ontology: null,
  marks: [],
  byId: new Map(),
  photos: null,
  face: null,
  //: The finding the explanation panel is currently showing, or null.
  explaining: undefined,
};

// ------------------------------------------------------------------ wording
//
// The report's own vocabulary, said as a person would say it. The same job
// `skin/patient.py` does for the model, done again here because the hover text
// is built in the browser from the report and never passes through a model.
// If a status ever arrives that is not in this table, the raw value is shown
// with its underscores removed rather than nothing: a reader seeing an odd
// word is better served than a reader seeing an empty panel.

const STATUS_WORDS = {
  confirmed: 'Seen clearly in more than one photograph.',
  tentative: 'Seen, but not clearly enough to be certain.',
  low_confidence: 'Faint. This one may not be real.',
  unable_to_assess: 'Visible, but a photograph cannot measure it properly.',
  insufficient_evidence: 'There was not enough in the photographs to judge this.',
};

const DISTRIBUTION_WORDS = {
  single: 'in one place',
  scattered: 'scattered about',
  clustered: 'grouped together',
  diffuse: 'spread out rather than in distinct spots',
  symmetric: 'on both sides',
};

// The region map names places the way a clinician writes them. "Left malar
// region" is correct and is what the clinical page should say; it is not what
// to tell the person whose cheekbone it is. Only the names that are actually
// opaque are translated - "left temple" and "central forehead" need no help -
// and the region map itself is untouched, because both pages read it.
const PLAIN_PLACES = [
  [/\bmalar region\b/i, 'cheekbone'],
  [/\bmalar\b/i, 'cheekbone'],
  [/\bnasolabial fold\b/i, 'smile line'],
  [/\bnasal bridge\b/i, 'bridge of the nose'],
  [/\bnasal dorsum\b/i, 'bridge of the nose'],
  [/\bnasal sidewall\b/i, 'side of the nose'],
  [/\bnasal ala\b/i, 'side of the nostril'],
  [/\bnasal tip\b/i, 'tip of the nose'],
  [/\bcolumella\b/i, 'base of the nose'],
  [/\bglabella\b/i, 'between the brows'],
  [/\bperiorbital\b/i, 'around the eye'],
  [/\bperioral\b/i, 'around the mouth'],
  [/\bmentum\b/i, 'chin'],
  [/\bsubmental\b/i, 'under the chin'],
  [/\bpreauricular\b/i, 'in front of the ear'],
  [/\bupper-lip area\b/i, 'upper lip'],
  [/\blower-lip area\b/i, 'lower lip'],
];

function placeWords(name) {
  let said = String(name ?? '');
  for (const [pattern, plain] of PLAIN_PLACES) said = said.replace(pattern, plain);
  return said;
}

const words = (value) => String(value ?? '').replace(/_/g, ' ');

function areaWords(fraction) {
  if (fraction >= 0.5) return 'most of that area';
  if (fraction >= 0.25) return 'a large part of that area';
  if (fraction >= 0.1) return 'a noticeable part of that area';
  return 'a small part of that area';
}

// ------------------------------------------------------- the summary itself
//
// A deliberately small Markdown subset: the four shapes `skin/patient.py` asks
// the model for and nothing else. Writing a full Markdown parser here would
// mean accepting raw HTML from a model into the page, which is the one thing
// this renderer exists to prevent. Every piece of model text goes through
// `esc` before it reaches the DOM; the only tags on this page are the ones
// below, chosen by the renderer and never by the model.

function renderBody(body) {
  const html = [];
  let bullets = [];

  const flush = () => {
    if (!bullets.length) return;
    html.push(`<ul>${bullets.map((b) => `<li>${inline(b)}</li>`).join('')}</ul>`);
    bullets = [];
  };

  for (const raw of String(body).split('\n')) {
    const line = raw.trim();
    if (!line) { flush(); continue; }

    if (/^[-•*]\s+/.test(line)) { bullets.push(line.replace(/^[-•*]\s+/, '')); continue; }
    flush();

    // "_What's working:_" — a label introducing the bullets under it.
    const label = line.match(/^_(.+)_$/);
    if (label) { html.push(`<p class="group-label">${inline(label[1])}</p>`); continue; }

    // "Skin Type: Oily" — the flat fact this project worked out, not the model.
    const stat = line.match(/^(Skin Type|Sensitivity Level):\s*(.+)$/);
    if (stat) {
      html.push(`<p><span class="stat">${esc(stat[1])}: ${esc(stat[2])}</span></p>`);
      continue;
    }

    html.push(`<p>${inline(line)}</p>`);
  }
  flush();
  return html.join('');
}

/** Escape first, then allow bold and italic back in. Never the other way round. */
function inline(text) {
  return esc(text)
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|\s)_(.+?)_(?=\s|$|[.,;:])/g, '$1<em>$2</em>');
}

function renderSummary() {
  const summary = state.report.patient_summary;
  const host = $('#summary');
  const note = $('#summaryNote');

  if (!summary) {
    host.innerHTML = '<p class="muted">This report was produced without the written summary. '
      + 'Everything below it was still measured.</p>';
    note.textContent = '';
    return;
  }
  if (!summary.used || !summary.sections.length) {
    // Why there is no summary matters, and so does who is reading it. The
    // report's own note is written for whoever is debugging the pipeline -
    // "HTTP 429 ... tokens per day (TPD): Limit 200000" - and putting that in
    // front of the person whose face it is tells them nothing they can use.
    // So: a sentence they can act on, and the real note one click away, kept
    // rather than hidden, because a page that quietly drops the reason is how
    // a missing summary turns into a summary nobody knows is missing.
    host.innerHTML = `
      <p>The written summary could not be produced for this report. Everything below it —
      every measurement and every mark on the face — was still taken from your photographs,
      and is unaffected.</p>
      <details class="why">
        <summary>Why</summary>
        <p>${esc(summary.note)}</p>
      </details>`;
    note.textContent = '';
    return;
  }

  host.innerHTML = summary.sections.map((section) => `
    <section class="summary-section">
      <h2>${esc(section.heading)}</h2>
      ${renderBody(section.body)}
    </section>`).join('');
  note.textContent = summary.note;
}

// ----------------------------------------------------------------- the marks

function categoryOf(id) {
  return (state.ontology.categories || []).find((c) => c.id === id) || null;
}

function entryOf(ontologyId) {
  return (state.ontology.entries || []).find((e) => e.id === ontologyId) || null;
}

function markFor(finding) {
  const category = categoryOf(finding.category_id);
  return {
    id: finding.finding_id,
    label: finding.display_name,
    color: category ? category.color : '#6b7280',
    categoryId: finding.category_id,
    subregionId: finding.subregion_id,
    distribution: finding.distribution,
    status: finding.status,
    severity: finding.severity ? finding.severity.label : 'not_assessed',
    spots: finding.spots || [],
    areaFraction: typeof finding.area_fraction === 'number' ? finding.area_fraction : null,
  };
}

/** Everything the explanation panel says about one finding. */
function explain(findingId) {
  const finding = state.byId.get(findingId);
  if (!finding) return null;
  const mark = markFor(finding);
  const entry = entryOf(finding.ontology_id);
  const place = subregion(finding.subregion_id);
  const category = categoryOf(finding.category_id);

  // Whole sentences, because the alternative - fragments joined by commas
  // under a "Here, ..." lead - produced "Here, 1 of them were counted here."
  const amount = [];
  const count = finding.count || 0;
  if (count > 1) amount.push(`${count} of these were counted here.`);
  const hasArea = typeof finding.area_fraction === 'number';
  if (hasArea) amount.push(`It covers ${areaWords(finding.area_fraction)}.`);
  // How it is spread only adds something where there is more than one of them.
  // On an area finding "covers most of that area" has already said it, and on
  // a single mark there is no spread to describe.
  const spread = DISTRIBUTION_WORDS[finding.distribution];
  if (spread && finding.distribution !== 'single' && !hasArea && count > 1) {
    amount.push(`They are ${spread}.`);
  }

  return {
    label: mark.label,
    color: mark.color,
    category: category ? category.display_name : '',
    // The clinical label is often not readable by the person it describes.
    // The plain sentence from the ontology is what this page leads with.
    plain: entry && entry.plain_language ? entry.plain_language : '',
    where: place ? placeWords(place.name) : 'an area that could not be named',
    amount: amount.join(' '),
    howSure: STATUS_WORDS[finding.status] || words(finding.status),
  };
}

function showExplanation(findingId) {
  // `onHover` fires on every pointer move across a mark, not once on entry.
  // Rebuilding the panel each time makes it flicker and throws away the text
  // selection of anyone trying to read it, so repeats are dropped here.
  if (findingId === state.explaining) return;
  state.explaining = findingId;

  const host = $('#explain');
  if (findingId == null) {
    host.innerHTML = '<p class="explain-rest">Move over any mark — on the face or on your '
      + 'photographs — to read what it is.</p>';
    if (state.photos) state.photos.highlight(null);
    return;
  }
  const info = explain(findingId);
  if (!info) return;

  host.innerHTML = `
    <h3><span class="swatch" style="background:${esc(info.color)}"></span>${esc(info.label)}</h3>
    <p class="where">${esc(info.where)}</p>
    ${info.plain ? `<p>${esc(info.plain)}</p>` : ''}
    ${info.amount ? `<p>${esc(info.amount)}</p>` : ''}
    <p class="how-sure">${esc(info.howSure)}</p>`;

  if (state.photos) state.photos.highlight(findingId);
}

function renderLegend() {
  const present = new Set(state.report.findings.map((f) => f.category_id));
  $('#legend').innerHTML = (state.ontology.categories || [])
    .filter((c) => present.has(c.id))
    .map((c) => `<span><i style="background:${esc(c.color)}"></i>${esc(c.display_name)}</span>`)
    .join('');
}

function renderLimits() {
  const report = state.report;
  const notAssessed = (report.unassessed_subregions || []).length;
  const uncertain = report.findings.filter(
    (f) => f.status === 'low_confidence' || f.status === 'tentative').length;

  const lines = [
    'Everything here was measured from photographs. A photograph cannot feel skin, '
    + 'see under it, or tell how long something has been there.',
    'Nothing here is a diagnosis. A mark that looks like something is not that thing.',
  ];
  if (uncertain) {
    lines.push(`${uncertain} of the ${report.findings.length} marks were faint or unclear. `
      + 'They are drawn anyway, and each one says so when you hover it.');
  }
  if (notAssessed) {
    lines.push(`${notAssessed} area${notAssessed === 1 ? ' was' : 's were'} not assessed at all — `
      + 'hair, a beard, a shadow or an angle got in the way. Nothing was looked for there.');
  }
  if (report.vision_review && !report.vision_review.used) {
    lines.push('The second opinion on whole regions did not come back for this report, so what '
      + 'you see is the measurements alone.');
  }
  $('#limits').innerHTML = lines.map((l) => `<li>${esc(l)}</li>`).join('');
  $('#disclaimer').textContent = report.disclaimer;
}

// -------------------------------------------------------------------- start

async function main() {
  const params = new URLSearchParams(location.search);

  let samples = null;
  try {
    const response = await fetch('data/samples.json');
    if (response.ok) samples = await response.json();
  } catch { /* no sample index: a published copy with one report, or an intake */ }

  // With no report asked for, fall back to the first sample rather than to
  // data/report.json, which is a local scratch file and is not published. A
  // visitor arriving at this page with no query string is the common case on
  // a hosted copy, and it must not land on a 404.
  const firstSample = samples && samples.sets && samples.sets.length
    ? samples.sets[0].report
    : 'data/report.json';
  const reportUrl = params.get('report') || firstSample;

  // The clinical view of this same report, not of the default one.
  $('#clinicalLink').href = `index.html?report=${encodeURIComponent(reportUrl)}`;

  const [report, ontology] = await Promise.all([
    fetch(reportUrl).then((r) => {
      if (!r.ok) throw new Error(`${reportUrl} could not be read.`);
      return r.json();
    }),
    fetch('data/ontology.json').then((r) => {
      if (!r.ok) throw new Error('data/ontology.json could not be read.');
      return r.json();
    }),
    loadRegionMap(),
  ]);

  state.report = report;
  state.ontology = ontology;
  state.marks = report.findings.map(markFor);
  state.byId = new Map(report.findings.map((f) => [f.finding_id, f]));

  if (report.data_status === 'sample') {
    $('#notice').hidden = false;
    $('#notice').innerHTML = `<strong>Sample data.</strong> ${esc(report.data_status_note)}`;
  }

  renderSummary();
  renderLegend();
  renderLimits();
  showExplanation(null);

  const drawn = state.marks.length;
  $('#mapLede').textContent = drawn
    ? `${drawn} measurement${drawn === 1 ? '' : 's'} were taken. Turn the head, and hover `
      + 'any mark to read what it is.'
    : 'Nothing was measured on these photographs. The head below is shown unmarked.';

  // The photographs, but only the ones belonging to this report. A sample
  // person's face beside somebody else's findings would be worse than no
  // photographs at all, so the match is on the report URL, not on the id.
  const chosen = samples && samples.sets
    ? samples.sets.find((s) => s.report === reportUrl)
    : null;
  if (chosen && chosen.photos && Object.keys(chosen.photos).length) {
    state.photos = createPhotoPanel($('#photos'), {
      photos: chosen.photos,
      report,
      marks: state.marks,
      onSelect: (id) => showExplanation(id),
      onHover: (id) => showExplanation(id),
    });
    if (state.photos) $('#photoBlock').hidden = false;
  }

  // The flat diagram is built first and always: it is what a browser without
  // WebGL gets, and what a printed page shows.
  try {
    const fallback = await createFaceMap2D($('#fallback'));
    fallback.onSelect = (mark) => showExplanation(mark.id);
    fallback.setFindings(state.marks);
  } catch (error) {
    $('#fallback').innerHTML = `<p class="limit-blocking">${esc(error.message)}</p>`;
  }

  try {
    state.face = await createFace3D($('#scene'), $('#stage'));
    state.face.onSelect = (mark) => showExplanation(mark.id);
    state.face.onHover = (mark, event) => {
      const tip = $('#tip');
      if (!mark) { tip.hidden = true; return; }
      // The floating tip names the mark; the side panel explains it. Two
      // places, because the pointer is on the face and the reading is not.
      tip.hidden = false;
      tip.innerHTML = `<strong>${esc(mark.label)}</strong>`;
      const rect = $('#stage').getBoundingClientRect();
      tip.style.left = `${event.clientX - rect.left}px`;
      tip.style.top = `${event.clientY - rect.top}px`;
      showExplanation(mark.id);
    };
    state.face.setUnassessed(report.unassessed_subregions || []);
    state.face.setFindings(state.marks);
    state.face.view(0, 0.01);

    for (const button of document.querySelectorAll('#viewButtons button')) {
      button.addEventListener('click', () => {
        for (const other of document.querySelectorAll('#viewButtons button')) {
          other.classList.toggle('on', other === button);
        }
        state.face.view(Number(button.dataset.az));
      });
    }
  } catch (error) {
    $('#stage').classList.add('flat');
    $('#fallback').hidden = false;
    console.warn('3D head unavailable, showing the flat diagram:', error);
  }
}

main().catch((error) => {
  $('#summary').innerHTML = `<p class="limit-blocking">${esc(error.message)}</p>`;
  console.error(error);
});
