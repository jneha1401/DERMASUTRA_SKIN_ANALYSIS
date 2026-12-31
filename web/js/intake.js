// What happens to the questionnaire's answers once somebody submits them.
//
// quiz.js is the existing product's form, copied and not to be edited. This
// file is the part that belongs to this project: it takes what the form hands
// over, sends it to the pipeline, and sends the person to the result.
//
//   quiz.js onSubmit -> POST /api/analyse (answers + up to three photos)
//                    -> poll /api/job/<id> while the pipeline measures
//                    -> index.html?report=<the report it wrote>
//
// The photographs go to the server this page came from, which is the local
// machine. The one case where an image goes further is the vision review, and
// the person is told that here, before they submit, rather than finding it in
// the report afterwards.

import { createQuiz } from './quiz.js';

const POLL_MS = 1500;

const $ = (selector) => document.querySelector(selector);

/** The sample people this machine has photographs for. */
async function loadSamples() {
  try {
    const response = await fetch('data/samples.json');
    if (!response.ok) return [];
    const data = await response.json();
    return Array.isArray(data.sets) ? data.sets : [];
  } catch {
    return [];
  }
}

/** The answer sets the questionnaire can be pre-filled from. */
async function loadSampleAnswers() {
  try {
    const response = await fetch('samples/sample_answers.json');
    if (!response.ok) return [];
    const data = await response.json();
    return (Array.isArray(data) ? data : []).map((entry, index) => ({
      label: entry.label || `Sample answers ${index + 1}`,
      answers: entry.answers || {},
      barriers: entry.barriers || [],
    }));
  } catch {
    return [];
  }
}

function canvasToBlob(canvas) {
  return new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.92));
}

function showWorking(title, note) {
  $('#working').hidden = false;
  $('#working').classList.remove('failed');
  $('#workingTitle').textContent = title;
  $('#workingNote').textContent = note || '';
  $('#workingBack').hidden = true;
}

function progress(percent, step) {
  $('#workingFill').style.width = `${Math.max(2, Math.min(100, percent))}%`;
  if (step) $('#workingStep').textContent = step;
}

function failed(message) {
  $('#working').classList.add('failed');
  $('#workingTitle').textContent = 'That did not finish';
  $('#workingStep').textContent = message;
  $('#workingNote').textContent = '';
  $('#workingBack').hidden = false;
  progress(100);
}

async function submitToPipeline({ formData, photos }) {
  const body = new FormData();
  body.append('answers', JSON.stringify(formData));

  const named = [['front', photos.front], ['left_profile', photos.left], ['right_profile', photos.right]];
  let sent = 0;
  for (const [viewId, canvas] of named) {
    if (!canvas) continue;
    const blob = await canvasToBlob(canvas);
    if (!blob) continue;
    body.append(viewId, blob, `${viewId}.jpg`);
    sent += 1;
  }

  if (!sent) {
    failed('No photographs were added, and there is nothing to measure without them. '
      + 'Go back and add a front view, or start from a sample person.');
    return;
  }

  showWorking('Measuring your photographs',
    'The photographs were sent to the analysis running on this machine, and are deleted as '
    + 'soon as it has read them. One step does go further: it sends crops of whole regions '
    + 'to a hosted model for a second opinion, and it is the slowest part of the run. '
    + 'The report records what that step returned, or that it could not be reached.');
  progress(6, `Uploading ${sent} photograph${sent === 1 ? '' : 's'}…`);

  let job;
  try {
    const response = await fetch('api/analyse', { method: 'POST', body });
    job = await response.json();
    if (!response.ok || !job.job_id) throw new Error(job.error || 'The analysis could not be started.');
  } catch (error) {
    failed(error.message);
    return;
  }

  // The pipeline reports which stage it is on; the bar follows it rather than
  // pretending to know how long the whole thing takes.
  while (true) {
    await new Promise((resolve) => setTimeout(resolve, POLL_MS));
    let state;
    try {
      state = await (await fetch(`api/job/${job.job_id}`)).json();
    } catch {
      continue;                                  // a dropped poll is not a failure
    }
    progress(state.percent || 0, state.step || '');
    if (state.status === 'done') {
      location.href = `patient.html?report=${encodeURIComponent(state.report)}`;
      return;
    }
    if (state.status === 'failed') {
      failed(state.error || 'The analysis stopped before it finished.');
      return;
    }
  }
}

async function main() {
  const [sets, sampleAnswers] = await Promise.all([loadSamples(), loadSampleAnswers()]);

  const samplePhotos = sets
    .filter((set) => set.photos && set.photos.front)
    .map((set) => ({
      name: set.id,
      front: set.photos.front,
      left: set.photos.left_profile,
      right: set.photos.right_profile,
    }));

  const quiz = createQuiz($('#quiz'), { onSubmit: submitToPipeline, samplePhotos, sampleAnswers });
  $('#workingBack').addEventListener('click', () => {
    $('#working').hidden = true;
    quiz.backToQuiz();
  });
}

main();
