// web/js/quiz.js
// The assessment questionnaire, reproduced from the live site
// (www.dermasutra.in/quiz): the same eight steps, questions, answer values,
// wording, conditional follow-ups and "required" rules. The site's
// illustrations are not copied.
//
// Results are only requested once every step validates, exactly as on the site.
//
// This file is carried over unchanged from the earlier skin-map-demo, which is
// why it is the only part of this project not written against the new pipeline.
// That is deliberate: the brief (prompts rule 1) says the questionnaire is the
// existing product's and must not be recreated, reworded or re-scored, so the
// faithful copy is reused rather than a new form being written. Do not edit the
// questions, their options or their validation here - if the live site changes,
// re-copy it. What this project is free to change is what happens to the
// answers after `onSubmit`, which is in intake.js.

const el = (tag, props = {}, ...children) => {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === 'class') node.className = value;
    else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (key in node && key !== 'list') node[key] = value;
    else node.setAttribute(key, value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child);
  }
  return node;
};

export const STEP_TITLES = ['Age eligibility', 'Your concerns', 'Your skin', 'Routine and lifestyle',
  'Health and safety', 'Photos (optional)', 'About you', 'Contact and submit'];
const NEXT_LABELS = ['Age check', 'Your concerns', 'Your skin', 'Routine & lifestyle', 'Health & safety',
  'Photos (optional)', 'About you', 'Contact & submit'];
const TOTAL = 8;

export const EMPTY_ANSWERS = {
  adultAttestation: false, name: '', ageGroup: '', gender: '', market: '', location: '', customLocation: '',
  climate: '', environment: [], customEnvironment: '', primaryGoals: '', feelAfterCleansing: '',
  customFeelAfterCleansing: '', skinFeelAsDayProgresses: '', currentSymptoms: [], customCurrentSymptoms: '',
  skinReactivity: '', skincareTriggers: [], customSkincareTrigger: '', productsReactedTo: '',
  pregnancyStatus: '', healthIndicators: [], knownAllergies: '', existingSkinConditions: [],
  customSkinConditions: '', healthConditions: [], customHealthConditions: '', medications: [],
  customMedications: '', currentConcerns: [], customConcern: '', primaryConcern: '', acneTypes: [],
  acneLocation: [], acneSeverity: '', pigmentationTypes: [], pigmentationLocation: [],
  customPigmentationLocation: '', pigmentationDuration: '', pigmentationPersistence: '', photoConsent: false,
  outdoorExposure: '', sunscreenUsage: '', sleepHours: '', waterIntake: '', stressLevel: '',
  travelSkinChanges: '', productCategories: [], customProductCategory: '', currentProductNames: '',
  productBudgetRange: '', skincareBarriers: [], email: '', phoneNumber: '', referralSource: '',
  customReferralSource: '', clinicalPreviewConsent: true,
};

const opt = (value, label) => ({ value, label });

const CONCERNS = [
  opt('acne_breakouts', 'Acne or breakouts'), opt('blackheads_whiteheads', 'Blackheads or whiteheads'),
  opt('post_acne_marks', 'Dark or red marks after spots'), opt('acne_scarring', 'Indented or raised acne scars'),
  opt('pigmentation_dark_spots', 'Dark spots or patches'), opt('melasma', 'Larger patchy darker areas'),
  opt('redness_sensitivity', 'Red, itchy or easily irritated skin'),
  opt('dryness_dehydration', 'Dry, tight or flaky skin'), opt('texture_pores', 'Rough or uneven texture'),
  opt('visible_pores', 'Visible or enlarged pores'), opt('uneven_skin_tone', 'Uneven skin tone'),
  opt('tanning', 'Darkening after sun exposure'), opt('dullness', 'Dullness or lack of brightness'),
  opt('dark_circles', 'Darkness under my eyes'), opt('puffy_eyes', 'Puffiness under my eyes'),
  opt('fine_lines_aging', 'Lines, firmness or other changes with age'),
  opt('maintenance', 'No major concern, I want to understand and maintain my skin'),
  opt('other', 'Something else is bothering me'),
];
const CONCERN_GROUPS = [
  { label: 'Spots, marks and texture',
    values: ['acne_breakouts', 'blackheads_whiteheads', 'acne_scarring', 'post_acne_marks', 'texture_pores', 'visible_pores'] },
  { label: 'Skin tone and darker areas',
    values: ['pigmentation_dark_spots', 'melasma', 'uneven_skin_tone', 'tanning', 'dullness'] },
  { label: 'Dryness and sensitivity', values: ['dryness_dehydration', 'redness_sensitivity'] },
  { label: 'Eyes and ageing', values: ['dark_circles', 'puffy_eyes', 'fine_lines_aging'] },
];
const ACNE_PRIMARY = new Set(['acne_breakouts', 'blackheads_whiteheads']);
const PIGMENT_PRIMARY = new Set(['pigmentation_dark_spots', 'melasma', 'post_acne_marks', 'uneven_skin_tone', 'tanning']);

const ACNE_SEVERITY = [
  opt('mild', 'A few spots occasionally'), opt('moderate', 'Several spots or frequent breakouts'),
  opt('severe', 'Many, widespread, deep or painful bumps'), opt('unsure', 'I’m not sure'),
];
// The site shows six statements and stores a coarser value for each.
const BARRIERS = [
  { value: 'not_sure_what_skin_needs', backendValue: 'overwhelmed_by_skincare_choices', label: 'I’m not sure what my skin actually needs' },
  { value: 'unsure_current_routine_suits_skin', backendValue: 'overwhelmed_by_skincare_choices', label: 'I’m unsure whether my current routine suits my skin' },
  { value: 'tried_products_without_progress', backendValue: 'overwhelmed_by_skincare_choices', label: 'I’ve tried different products without seeing enough progress' },
  { value: 'inconsistent_product_use', backendValue: 'inconsistent_product_use', label: 'I find it difficult to follow my routine consistently' },
  { value: 'overwhelmed_by_skincare_choices', backendValue: 'overwhelmed_by_skincare_choices', label: 'I’m not sure which skincare advice or product recommendations to trust' },
  { value: 'too_busy_for_dermatologist_visit', backendValue: 'too_busy_for_dermatologist_visit', label: "Wish I could visit a dermatologist, but life's too hectic right now" },
];
const PREGNANCY = [
  opt('pregnant', 'Pregnant'), opt('trying_to_conceive', 'Trying to conceive'),
  opt('breastfeeding', 'Breastfeeding'), opt('no', 'Not pregnant / Not applicable'),
];
const IMPLIES_FEMALE = new Set(['pregnant', 'trying_to_conceive', 'breastfeeding']);
const GOALS = [
  opt('understand_skin_needs', 'Understand what my skin needs right now'),
  opt('find_better_products', 'Find products that are a better fit for my skin'),
  opt('improve_current_routine', 'Improve my current skincare routine'),
  opt('reduce_product_trial_and_error', 'Reduce trial and error with products'),
  opt('help_with_specific_concern', 'Get help with a specific skin concern'),
  opt('dermatologist_guidance', 'Get dermatologist guidance'), opt('other', 'Something else'),
];
const SKIN_CONDITIONS = [opt('eczema', 'Eczema'), opt('psoriasis', 'Psoriasis'), opt('rosacea', 'Rosacea'), opt('dermatitis', 'Dermatitis')];
const CITIES = ['mumbai', 'delhi', 'bengaluru', 'chennai', 'kolkata', 'hyderabad', 'pune', 'ahmedabad', 'jaipur', 'lucknow']
  .map((city) => opt(city, city[0].toUpperCase() + city.slice(1)));
const PRODUCTS = [
  opt('none', 'No products currently'), opt('cleanser', 'Cleanser'), opt('moisturizer', 'Moisturizer'),
  opt('sunscreen', 'Sunscreen'), opt('serum_treatment', 'Serum or treatment'), opt('exfoliant', 'Exfoliant'),
  opt('other', 'Something else'),
];
const REFERRALS = ['Google Search', 'ChatGPT', 'Claude', 'Instagram', 'Founder’s Social Media',
  'Doctor’s Social Media', 'LinkedIn', 'WhatsApp Message', 'Referral', 'Dermasutra Launch Event',
  'Pristine Community Expo', 'Other (please specify)'];
const PHOTO_LABELS = ['Front profile (eyes closed)', 'Left profile (affected area)', 'Right profile (affected area)'];
const PHOTO_TIPS = ['Remove makeup from the affected area where possible.',
  'Bring the affected area close enough to see clearly.', 'Use natural, even light.',
  'Tap the screen to keep the area in focus.', 'Avoid filters, beauty mode and portrait blur.',
  'Add a second or third photo only if it helps show the area more clearly.'];

// An "other" choice needs its free-text companion filled in.
const otherExplained = (values, text) => Array.isArray(values)
  && (!values.includes('other') || (typeof text === 'string' && text.trim().length > 0));

function phoneValid(raw, market) {
  const text = raw.trim();
  if (!text || /[a-z]/i.test(text)) return false;
  let digits = text.replace(/\D/g, '');
  if (market === 'india') {
    if (digits.length === 12 && digits.startsWith('91')) digits = digits.slice(2);
    if (digits.length === 11 && digits.startsWith('0')) digits = digits.slice(1);
    return /^[6-9]\d{9}$/.test(digits);
  }
  if (market === 'us') {
    if (digits.length === 11 && digits.startsWith('1')) digits = digits.slice(1);
    return /^[2-9]\d{2}[2-9]\d{6}$/.test(digits);
  }
  return /^\d{7,10}$/.test(digits);
}

// primaryGoals is stored as the chosen labels, one per line.
function goalsToText(values, custom) {
  const chosen = new Set(values);
  return GOALS.filter((g) => chosen.has(g.value))
    .map((g) => (g.value === 'other' && custom.trim() ? `${g.label}: ${custom.trim()}` : g.label)).join('\n');
}
function goalsFromText(text) {
  if (!text.trim()) return { selected: [], custom: '' };
  const selected = [], custom = [];
  for (const line of text.split('\n').map((l) => l.trim()).filter(Boolean)) {
    const known = GOALS.find((g) => g.label === line);
    if (known) { selected.push(known.value); continue; }
    selected.push('other');
    custom.push(line.startsWith('Something else:') ? line.slice('Something else:'.length).trim() : line);
  }
  return { selected: [...new Set(selected)], custom: custom.filter(Boolean).join(' ') };
}

export function stepValid(step, d, photos) {
  switch (step) {
    case 1: return !!(d.adultAttestation && d.ageGroup && d.ageGroup !== 'under_18');
    case 2:
      if (!d.currentConcerns.length || !otherExplained(d.currentConcerns, d.customConcern)
        || !d.primaryConcern || !d.currentConcerns.includes(d.primaryConcern)) return false;
      if (ACNE_PRIMARY.has(d.primaryConcern)) return !!(d.acneTypes.length && d.acneLocation.length && d.acneSeverity);
      return !PIGMENT_PRIMARY.has(d.primaryConcern)
        || !!(d.pigmentationTypes.length && d.pigmentationLocation.length
          && otherExplained(d.pigmentationLocation, d.customPigmentationLocation)
          && d.pigmentationDuration && d.pigmentationPersistence);
    case 3:
      return !!(d.feelAfterCleansing && d.skinFeelAsDayProgresses && d.currentSymptoms.length
        && otherExplained(d.currentSymptoms, d.customCurrentSymptoms) && d.skinReactivity
        && (d.feelAfterCleansing !== 'other' || d.customFeelAfterCleansing.trim())
        && (!['reacts_easily', 'sometimes_reacts'].includes(d.skinReactivity)
          || (d.skincareTriggers.length && otherExplained(d.skincareTriggers, d.customSkincareTrigger))));
    case 4: return !!(d.outdoorExposure && d.sunscreenUsage && d.productCategories.length && d.productBudgetRange);
    case 5:
      return !!(d.pregnancyStatus && d.healthIndicators.length
        && (!d.healthIndicators.includes('known_allergies') || d.knownAllergies.trim())
        && d.existingSkinConditions.length && otherExplained(d.existingSkinConditions, d.customSkinConditions)
        && d.medications.length && otherExplained(d.medications, d.customMedications));
    case 6: return !photos.some(Boolean) || d.photoConsent;
    case 7:
      return !!(d.name.trim() && d.gender && d.market && d.location.trim()
        && (d.location !== 'other' || d.customLocation.trim()) && d.climate && d.environment.length
        && otherExplained(d.environment, d.customEnvironment) && d.primaryGoals.trim());
    case 8:
      return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(d.email.trim()) && phoneValid(d.phoneNumber, d.market)
        && !!d.referralSource.trim()
        && (d.referralSource !== 'Other (please specify)' || d.customReferralSource.trim().length > 0)
        && d.clinicalPreviewConsent;
    default: return false;
  }
}

export function createQuiz(root, { onSubmit, samplePhotos = [], sampleAnswers = [] }) {
  let data = structuredClone(EMPTY_ANSWERS);
  let step = 0;                               // 0 is the welcome screen
  let photos = [null, null, null];            // { name, type, size, canvas, url }
  let barriers = [];                          // the statements ticked in step 4
  let openGroups = new Set();

  const set = (key, value) => { data[key] = value; };

  // Multi-select with the site's rule: "none" clears the rest, anything else clears "none".
  function toggle(key, value) {
    const current = data[key];
    let next = current.includes(value) ? current.filter((v) => v !== value) : [...current, value];
    if (value === 'none' && !current.includes(value)) next = ['none'];
    if (value !== 'none') next = next.filter((v) => v !== 'none');
    data[key] = next;
  }

  function clearFollowUps() {
    if (!ACNE_PRIMARY.has(data.primaryConcern)) { data.acneTypes = []; data.acneLocation = []; data.acneSeverity = ''; }
    if (!PIGMENT_PRIMARY.has(data.primaryConcern)) {
      data.pigmentationTypes = []; data.pigmentationLocation = []; data.customPigmentationLocation = '';
      data.pigmentationDuration = ''; data.pigmentationPersistence = '';
    }
  }

  // ---- building blocks ----
  const field = (label, { hint, required = true } = {}, ...children) => el('fieldset', { class: 'q-field' },
    el('legend', {}, label, required ? el('span', { class: 'req' }, ' *') : null),
    hint ? el('p', { class: 'q-hint' }, hint) : null, children);

  function choices({ options, value, multiple = false, onPick, compact = false }) {
    return el('div', { class: `q-options${compact ? ' compact' : ''}` }, options.map((option) => {
      const on = multiple ? value.includes(option.value) : value === option.value;
      return el('button', {
        type: 'button', class: `q-option${on ? ' on' : ''}`, 'aria-pressed': String(on),
        onclick: () => { onPick(option.value); render(); },
      }, el('span', { class: `q-mark${multiple ? ' box' : ''}` }), el('span', { class: 'q-label' }, option.label));
    }));
  }

  function text({ key, placeholder = '', required = false, area = false, type = 'text', rows = 2, maxLength, onInput }) {
    const input = el(area ? 'textarea' : 'input', {
      class: `q-input${required && !data[key].trim() ? ' missing' : ''}`, value: data[key], placeholder,
      type: area ? null : type, rows: area ? rows : null, maxLength: maxLength || null,
      oninput: (event) => {
        if (onInput) onInput(event); else data[key] = event.target.value;
        if (required) event.target.classList.toggle('missing', !data[key].trim());
        syncFooter();
      },
    });
    return input;
  }

  const companion = (label, props, required = true) => el('div', { class: 'q-companion' },
    el('label', {}, label, required ? el('span', { class: 'req' }, ' *') : null), text({ ...props, required }));

  const card = (title, subtitle, ...children) => el('section', { class: 'q-card' },
    el('h1', {}, title), subtitle ? el('p', { class: 'q-sub' }, subtitle) : null, children);

  const tick = (key, label) => el('label', { class: 'q-tick' },
    el('input', { type: 'checkbox', checked: data[key], onchange: (e) => { data[key] = e.target.checked; render(); } }),
    el('span', {}, label, el('span', { class: 'req' }, ' *')));

  // ---- the eight steps ----
  function stepEligibility() {
    const adult = ['18_25', '26_35', '36_45', '46_55', '56_plus'].includes(data.ageGroup);
    return card('Before we begin', 'Dermasutra currently provides assessments and paid services only to adults.',
      field('What is your age group?', {}, choices({
        value: data.ageGroup,
        options: [opt('under_18', 'Under 18'), opt('18_25', '18–25'), opt('26_35', '26–35'), opt('36_45', '36–45'),
          opt('46_55', '46–55'), opt('56_plus', '56+')],
        onPick: (v) => { set('ageGroup', v); set('adultAttestation', false); },
      })),
      data.ageGroup === 'under_18' ? el('div', { class: 'q-blocked', role: 'status' },
        el('p', {}, 'Dermasutra currently serves adults aged 18 and above.'),
        el('p', {}, 'We’re unable to collect your skin information or provide an assessment. Please speak with a '
          + 'parent or guardian and seek advice from a qualified healthcare professional.')) : null,
      adult ? tick('adultAttestation', 'I confirm that I am 18 years of age or older, I am completing this assessment '
        + 'for myself, and the information I provide will be accurate.') : null);
  }

  function pickConcern(value) {
    let next;
    if (value === 'maintenance') next = data.currentConcerns.includes('maintenance') ? [] : ['maintenance'];
    else {
      const rest = data.currentConcerns.filter((v) => v !== 'maintenance');
      next = rest.includes(value) ? rest.filter((v) => v !== value) : [...rest, value];
    }
    data.currentConcerns = next;
    if (!next.includes('other')) data.customConcern = '';
    if (value === 'maintenance') data.primaryConcern = next.includes('maintenance') ? 'maintenance' : '';
    else if (data.primaryConcern && !next.includes(data.primaryConcern)) data.primaryConcern = '';
    clearFollowUps();
  }

  function stepConcerns() {
    const acne = ACNE_PRIMARY.has(data.primaryConcern), pigment = PIGMENT_PRIMARY.has(data.primaryConcern);

    const groups = CONCERN_GROUPS.map((group) => {
      const open = openGroups.has(group.label);
      const count = group.values.filter((v) => data.currentConcerns.includes(v)).length;
      return el('section', { class: `q-group${open ? ' open' : ''}` },
        el('button', {
          type: 'button', class: 'q-group-head', 'aria-expanded': String(open),
          onclick: () => { if (open) openGroups.delete(group.label); else openGroups.add(group.label); render(); },
        }, el('span', {}, group.label), count ? el('em', {}, `${count} selected`) : null, el('i', {}, '⌄')),
        open ? choices({
          multiple: true, value: data.currentConcerns,
          options: group.values.map((v) => CONCERNS.find((c) => c.value === v)),
          onPick: (v) => { openGroups.add(group.label); pickConcern(v); },
        }) : null);
    });

    const acneBlock = acne ? el('div', { class: 'q-followup' },
      el('h3', {}, 'A little more about the bumps or spots'),
      field('What best describes what you see?', {}, choices({
        multiple: true, value: data.acneTypes, onPick: (v) => toggle('acneTypes', v),
        options: [opt('whiteheads_blackheads', 'Mostly blackheads or small white bumps'),
          opt('inflamed_pimples', 'Red or inflamed spots'), opt('deep_painful', 'Deep or painful bumps'),
          opt('other', 'A mixture of these / I’m not sure')],
      })),
      field('Where do you notice them?', {}, choices({
        multiple: true, value: data.acneLocation, onPick: (v) => toggle('acneLocation', v), compact: true,
        options: [opt('forehead', 'Forehead'), opt('cheeks', 'Cheeks'), opt('jawline_chin', 'Jawline or chin'),
          opt('nose', 'Nose'), opt('body', 'Body')],
      })),
      field('How much of a problem does this feel like right now?', {}, choices({
        value: data.acneSeverity, onPick: (v) => set('acneSeverity', v), options: ACNE_SEVERITY,
      }))) : null;

    const pigmentBlock = pigment ? el('div', { class: 'q-followup' },
      el('h3', {}, 'A little more about the darker or uneven areas'),
      field('Which description sounds closest to what you see?', {}, choices({
        multiple: true, value: data.pigmentationTypes, onPick: (v) => toggle('pigmentationTypes', v),
        options: [opt('post_acne_marks', 'Flat marks left after spots or irritation'),
          opt('sun_spots', 'Small individual darker spots'), opt('melasma_patches', 'Larger patchy areas'),
          opt('uneven_tone', 'Skin tone that looks uneven overall'), opt('other', 'I’m not sure')],
      })),
      field('Where do you notice it?', {}, choices({
        multiple: true, value: data.pigmentationLocation, compact: true,
        onPick: (v) => {
          const removing = v === 'other' && data.pigmentationLocation.includes('other');
          toggle('pigmentationLocation', v);
          if (removing) data.customPigmentationLocation = '';
        },
        options: [opt('forehead', 'Forehead'), opt('cheeks', 'Cheeks'), opt('upper_lip', 'Upper lip'),
          opt('jawline', 'Jawline'), opt('other', 'Another face or body area')],
      }), data.pigmentationLocation.includes('other')
        ? companion('Where else do you notice it?', { key: 'customPigmentationLocation', placeholder: 'Face or body area' }) : null),
      field('How long have you noticed it, or does it come and go?', {}, choices({
        value: data.pigmentationDuration, onPick: (v) => set('pigmentationDuration', v),
        options: [opt('less_than_3_months', 'It remains and started less than 3 months ago'),
          opt('3_to_12_months', 'It remains and started 3–12 months ago'),
          opt('more_than_1_year', 'It remains and started more than 1 year ago'),
          opt('comes_and_goes', 'It comes and goes')],
      })),
      field('Do marks tend to stay after spots, cuts or irritation?', {}, choices({
        value: data.pigmentationPersistence, onPick: (v) => set('pigmentationPersistence', v), compact: true,
        options: [opt('yes_often', 'Yes, often'), opt('sometimes', 'Sometimes'), opt('no', 'No'), opt('unsure', 'I’m not sure')],
      }))) : null;

    return card('What have you been noticing about your skin lately?',
      'You don’t need to know the medical term. Choose what looks or feels closest to what you’re experiencing.',
      field('Choose everything that feels familiar', {}, el('div', { class: 'q-groups' }, groups,
        el('section', { class: 'q-group open plain' }, el('h3', {}, 'Other goals'), choices({
          multiple: true, value: data.currentConcerns,
          options: CONCERNS.filter((c) => ['maintenance', 'other'].includes(c.value)),
          onPick: (v) => { if (v === 'maintenance') openGroups = new Set(); pickConcern(v); },
        })))),
      data.currentConcerns.includes('other') ? field('Tell us a little more about what is bothering you', {
        hint: 'You can mention where you notice it, when it started, whether it comes and goes, or anything else '
          + 'you think we should know.',
      }, text({ key: 'customConcern', required: true,
        placeholder: 'I keep getting bumps around my chin, and the dark marks stay for months…' })) : null,
      data.currentConcerns.length && !data.currentConcerns.includes('maintenance')
        ? field('What would you most like help with first?', {
          hint: 'We’ll consider everything you selected. This just tells us what matters most to you right now.',
        }, choices({
          value: data.primaryConcern, options: CONCERNS.filter((c) => data.currentConcerns.includes(c.value)),
          onPick: (v) => { set('primaryConcern', v); clearFollowUps(); },
        })) : null,
      acneBlock, pigmentBlock);
  }

  function stepSkin() {
    const reacts = ['reacts_easily', 'sometimes_reacts'].includes(data.skinReactivity);
    return card('Your skin and sensitivity', 'How your skin feels and reacts can tell us more than a skin-type label.',
      field('How does your skin feel 15 minutes after cleansing BEFORE applying any products?', {}, choices({
        value: data.feelAfterCleansing,
        onPick: (v) => { set('feelAfterCleansing', v); if (v !== 'other') data.customFeelAfterCleansing = ''; },
        options: [opt('tight_dry', 'Tight or dry'), opt('comfortable_balanced', 'Comfortable and balanced'),
          opt('oily_all_over', 'Oily all over'),
          opt('oily_t_zone', 'Oily around my forehead, nose or chin; drier elsewhere'), opt('other', 'Something else')],
      }), data.feelAfterCleansing === 'other'
        ? companion('How does your skin feel?', { key: 'customFeelAfterCleansing', placeholder: 'Describe how it feels after cleansing' }) : null),
      field('How does your skin usually feel through the day AFTER applying your current skincare products?', {}, choices({
        value: data.skinFeelAsDayProgresses, onPick: (v) => set('skinFeelAsDayProgresses', v), compact: true,
        options: [opt('stays_balanced', 'Stays balanced'), opt('gets_oily', 'Gets oily'),
          opt('gets_dry_tight', 'Gets dry or tight'), opt('oily_and_dry', 'Both oily and dry'), opt('varies', 'Varies')],
      })),
      field('Are you currently experiencing any of the below symptoms?', {}, choices({
        multiple: true, value: data.currentSymptoms, compact: true,
        onPick: (v) => {
          const removing = v === 'other' && data.currentSymptoms.includes('other');
          toggle('currentSymptoms', v);
          if (removing) data.customCurrentSymptoms = '';
        },
        options: [opt('none', 'None'), opt('itching', 'Itching'), opt('burning_stinging', 'Burning or stinging'),
          opt('redness', 'Redness'), opt('flaking', 'Flaking'), opt('swelling', 'Swelling'), opt('other', 'Other')],
      }), data.currentSymptoms.includes('other')
        ? companion('Please describe the other symptoms', { key: 'customCurrentSymptoms', placeholder: 'Describe your symptoms' }) : null),
      field('How does your skin usually react to new skincare products?', {}, choices({
        value: data.skinReactivity, compact: true,
        onPick: (v) => {
          set('skinReactivity', v);
          if (!['reacts_easily', 'sometimes_reacts'].includes(v)) {
            data.skincareTriggers = []; data.customSkincareTrigger = ''; data.productsReactedTo = '';
          }
        },
        options: [opt('reacts_easily', 'Reacts easily'), opt('sometimes_reacts', 'Sometimes reacts'),
          opt('rarely_reacts', 'Rarely reacts'), opt('unsure', 'Not sure')],
      })),
      reacts ? field('What tends to trigger a reaction?', {}, choices({
        multiple: true, value: data.skincareTriggers, compact: true,
        onPick: (v) => {
          const removing = v === 'other' && data.skincareTriggers.includes('other');
          toggle('skincareTriggers', v);
          if (removing) data.customSkincareTrigger = '';
        },
        options: [opt('fragrance', 'Fragrance'), opt('exfoliating_acids', 'Exfoliating acids'), opt('retinoids', 'Retinoids'),
          opt('vitamin_c', 'Vitamin C'), opt('sunscreen', 'Sunscreen'), opt('essential_oils', 'Essential oils'),
          opt('new_products', 'New products in general'), opt('unsure', 'Not sure'), opt('other', 'Other')],
      }), data.skincareTriggers.includes('other')
        ? companion('What else tends to trigger a reaction?', { key: 'customSkincareTrigger', placeholder: 'Product, ingredient, weather, or another trigger' }) : null) : null,
      reacts ? field('Anything else about the reaction?', { required: false },
        text({ key: 'productsReactedTo', area: true, placeholder: 'Product, ingredient, or reaction if known' })) : null);
  }

  function stepLifestyle() {
    return card('Your routine and lifestyle', null,
      field('Products you currently use', {}, choices({
        multiple: true, value: data.productCategories, compact: true, options: PRODUCTS,
        onPick: (v) => {
          const removingOther = v === 'other' && data.productCategories.includes('other');
          const choosingNone = v === 'none' && !data.productCategories.includes('none');
          toggle('productCategories', v);
          if (removingOther) data.customProductCategory = '';
          if (choosingNone) { data.customProductCategory = ''; data.currentProductNames = ''; }
        },
      }), data.productCategories.includes('other')
        ? companion('What else do you use?', { key: 'customProductCategory', placeholder: 'Other product category' }, false) : null),
      data.productCategories.some((v) => v !== 'none') ? field('Exact current product names', {
        required: false, hint: 'Enter the exact product names you currently use, separated by commas.',
      }, text({ key: 'currentProductNames', area: true,
        placeholder: 'For example, cleanser name, moisturizer name, sunscreen name' })) : null,
      field('Daily outdoor exposure', {}, choices({
        value: data.outdoorExposure, onPick: (v) => set('outdoorExposure', v), compact: true,
        options: [opt('under_30_minutes', 'Under 30 minutes'), opt('30_to_90_minutes', '30–90 minutes'),
          opt('over_90_minutes', 'Over 90 minutes'), opt('varies', 'Varies')],
      })),
      field('Sunscreen usage', {}, choices({
        value: data.sunscreenUsage, onPick: (v) => set('sunscreenUsage', v),
        options: [opt('daily_reapply', 'Daily, and I reapply'), opt('daily_once', 'Daily, usually once'),
          opt('sometimes', 'Sometimes'), opt('rarely_never', 'Rarely or never'),
          opt('does_not_suit_me', "I don't use sunscreen because it does not suit me")],
      })),
      field('Preferred budget per product', {}, choices({
        value: data.productBudgetRange, onPick: (v) => set('productBudgetRange', v), compact: true,
        options: [opt('under_500', 'Under ₹500'), opt('500_to_1000', '₹500–₹1,000'), opt('1000_to_2000', '₹1,000–₹2,000'),
          opt('over_2000', '₹2,000+'), opt('flexible', 'Flexible')],
      })),
      field('Typical sleep', { required: false }, choices({
        value: data.sleepHours, onPick: (v) => set('sleepHours', v), compact: true,
        options: [opt('under_6', 'Under 6 hours'), opt('6_to_7', '6–7 hours'), opt('7_to_9', '7–9 hours'), opt('over_9', 'Over 9 hours')],
      })),
      field('Daily water intake', { required: false }, choices({
        value: data.waterIntake, onPick: (v) => set('waterIntake', v), compact: true,
        options: ['Less than 1 bottle', '1–2 bottles', '3–4 bottles', '4+ bottles'].map((v) => opt(v, v)),
      })),
      field('Current stress level', { required: false }, choices({
        value: data.stressLevel, onPick: (v) => set('stressLevel', v), compact: true,
        options: [opt('low', 'Low'), opt('moderate', 'Moderate'), opt('high', 'High'), opt('very_high', 'Very high')],
      })),
      field('How does travel or weather change your skin?', { required: false }, choices({
        value: data.travelSkinChanges, onPick: (v) => set('travelSkinChanges', v),
        options: [opt('no_change', 'No noticeable change'), opt('more_dry', 'Gets drier'),
          opt('more_oily_breakouts', 'Gets oilier / breaks out'), opt('more_sensitive', 'Gets more sensitive'), opt('varies', 'Varies')],
      })),
      field('Which of these apply to you?', { required: false }, choices({
        multiple: true, value: barriers, options: BARRIERS,
        onPick: (v) => {
          barriers = barriers.includes(v) ? barriers.filter((b) => b !== v) : [...barriers, v];
          data.skincareBarriers = [...new Set(barriers.map((b) => BARRIERS.find((x) => x.value === b).backendValue))];
        },
      })));
  }

  function noneOrOther(key, customKey, label, options, required = true) {
    return field(label, { hint: 'Choose None if there is nothing to report.', required }, choices({
      multiple: true, value: data[key], compact: true,
      options: [opt('none', 'None'), ...options, opt('other', 'Other')],
      onPick: (v) => {
        const removing = v === 'other' && data[key].includes('other');
        toggle(key, v);
        if (removing) data[customKey] = '';
      },
    }), data[key].includes('other')
      ? companion('Please specify', { key: customKey, placeholder: 'Please specify' }, required) : null);
  }

  function stepHealth() {
    return card('Health and safety', 'These details help us recognize when professional review may be appropriate.',
      field('Pregnancy and breastfeeding status', {}, choices({
        value: data.pregnancyStatus, options: PREGNANCY,
        onPick: (v) => {
          set('pregnancyStatus', v);
          set('gender', IMPLIES_FEMALE.has(v) ? 'female' : (v === 'no' ? '' : data.gender));
        },
      })),
      field('Do any of these apply to you?', {}, choices({
        multiple: true, value: data.healthIndicators,
        options: [opt('known_allergies', 'Known allergies'), opt('low_iron', 'Low iron / iron deficiency'),
          opt('low_vitamin_b12', 'Low Vitamin B12'), opt('low_vitamin_d3', 'Low Vitamin D3'),
          opt('none', 'None of these'), opt('unsure', 'Not sure')],
        onPick: (v) => {
          const current = data.healthIndicators;
          let next = current.includes(v) ? current.filter((x) => x !== v) : [...current, v];
          if (['none', 'unsure'].includes(v) && !current.includes(v)) next = [v];
          else if (!['none', 'unsure'].includes(v)) next = next.filter((x) => !['none', 'unsure'].includes(x));
          data.healthIndicators = next;
          if (!next.includes('known_allergies')) data.knownAllergies = '';
        },
      }), data.healthIndicators.includes('known_allergies')
        ? companion('Please list your known allergies', { key: 'knownAllergies', area: true, maxLength: 500,
          placeholder: 'Include any known ingredient, medicine, or contact allergies' }) : null),
      noneOrOther('existingSkinConditions', 'customSkinConditions', 'Diagnosed skin conditions', SKIN_CONDITIONS),
      noneOrOther('medications', 'customMedications', 'Relevant current medications or prescription treatments',
        [opt('prescription_acne_treatment', 'Prescription acne treatment'),
          opt('hormonal_medication', 'Hormonal medication'), opt('steroids', 'Steroids')]),
      noneOrOther('healthConditions', 'customHealthConditions', 'Health conditions',
        [opt('pcos', 'PCOS'), opt('thyroid_condition', 'Thyroid condition'), opt('diabetes', 'Diabetes'),
          opt('autoimmune_condition', 'Autoimmune condition')], false));
  }

  async function toPhoto(source, name, type, size, url) {
    const sw = source.naturalWidth || source.width, sh = source.naturalHeight || source.height;
    const k = Math.min(1, 1280 / Math.max(sw, sh));
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(sw * k); canvas.height = Math.round(sh * k);
    canvas.getContext('2d', { willReadFrequently: true }).drawImage(source, 0, 0, canvas.width, canvas.height);
    return { name, type, size, canvas, url: url || canvas.toDataURL('image/jpeg', 0.7) };
  }

  function stepPhotos() {
    const slots = PHOTO_LABELS.map((label, i) => {
      const photo = photos[i];
      return el('div', { class: `q-photo${photo ? ' filled' : ''}` },
        photo ? el('img', { src: photo.url, alt: label }) : el('div', { class: 'q-photo-empty' }, '+'),
        el('span', {}, label),
        photo ? el('button', { type: 'button', class: 'q-link', onclick: () => {
          photos[i] = null;
          if (!photos.some(Boolean)) data.photoConsent = false;
          render();
        } }, 'Remove') : el('label', { class: 'q-link' }, 'Add photo', el('input', {
          type: 'file', accept: 'image/*', hidden: true,
          onchange: async (event) => {
            const file = event.target.files[0];
            if (!file) return;
            try {
              const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
              photos[i] = await toPhoto(bitmap, file.name, file.type, file.size);
              render();
            } catch (error) { /* not an image the browser can read; the slot stays empty */ }
          },
        })));
    });

    const loadSample = async (url, name) => {
      if (!url) return null;
      const image = new Image();
      image.src = url;
      await new Promise((resolve) => { image.onload = resolve; image.onerror = resolve; });
      return image.naturalWidth ? toPhoto(image, name, 'image/jpeg', 0, url) : null;
    };
    const samples = samplePhotos.length ? el('div', { class: 'q-demo' },
      el('b', {}, 'Demo only'), el('span', {}, ' · no photos to hand? Use a sample person (front, left and right):'),
      el('div', { class: 'q-samples' }, samplePhotos.map((sample) => el('button', {
        type: 'button', title: `Sample person ${sample.name}`,
        onclick: async () => {
          photos = await Promise.all([
            loadSample(sample.front, `sample-${sample.name}-front.jpg`),
            loadSample(sample.left, `sample-${sample.name}-left-side.jpg`),
            loadSample(sample.right, `sample-${sample.name}-right-side.jpg`),
          ]);
          render();
        },
      }, el('img', { src: sample.front, alt: 'Sample photo', loading: 'lazy' }))))) : null;

    return card('Show us what you’re noticing', null,
      el('p', { class: 'q-lead' }, 'Clear skin photos help the dermatologist assess your skin issues better.'),
      el('div', { class: 'q-photobox' },
        el('h3', {}, 'Add photos of the affected area'),
        el('p', { class: 'q-hint' }, 'Add up to three clear photos. Different angles are useful only when they help '
          + 'show the area more clearly.'),
        el('ul', { class: 'q-tips' }, PHOTO_TIPS.map((tip) => el('li', {}, tip))),
        el('div', { class: 'q-photos' }, slots)),
      samples,
      photos.some(Boolean) ? el('div', {},
        tick('photoConsent', 'I consent to Dermasutra using these photos for my skin assessment.'),
        el('p', { class: 'q-hint' }, 'In this demo the photo is examined inside your browser and is not uploaded.')) : null);
  }

  function stepAbout() {
    const goals = goalsFromText(data.primaryGoals);
    return card('Finally, a little about you', 'These details help us personalize your guidance.',
      field('First name', {}, text({ key: 'name', placeholder: 'Your first name' })),
      field('Gender', {}, choices({ value: data.gender, onPick: (v) => set('gender', v), compact: true,
        options: [opt('female', 'Female'), opt('male', 'Male')] })),
      field('Market', {}, choices({ value: data.market, compact: true,
        onPick: (v) => { set('market', v); set('location', ''); },
        options: [opt('india', 'India'), opt('us', 'United States'), opt('other', 'Other')] })),
      data.market ? field(data.market === 'india' ? 'City' : 'City and state / region', {},
        data.market === 'india'
          ? el('select', { class: 'q-input', onchange: (e) => { set('location', e.target.value); render(); } },
            el('option', { value: '' }, 'Select your city'),
            CITIES.map((c) => el('option', { value: c.value, selected: data.location === c.value }, c.label)),
            el('option', { value: 'other', selected: data.location === 'other' }, 'Other'))
          : text({ key: 'location', placeholder: 'e.g. Austin, Texas' })) : null,
      data.market === 'india' && data.location === 'other'
        ? field('Your city', {}, text({ key: 'customLocation', required: true })) : null,
      field('Climate', {}, choices({ value: data.climate, onPick: (v) => set('climate', v), compact: true,
        options: [opt('hot_humid', 'Hot and humid'), opt('hot_dry', 'Hot and dry'), opt('cold_dry', 'Cold and dry'),
          opt('temperate', 'Temperate / mixed')] })),
      field('Environment', {}, choices({
        multiple: true, value: data.environment, compact: true,
        onPick: (v) => {
          const removing = v === 'other' && data.environment.includes('other');
          toggle('environment', v);
          if (removing) data.customEnvironment = '';
        },
        options: [opt('none', 'None of these'), opt('urban_pollution', 'Urban / high pollution'), opt('coastal', 'Coastal'),
          opt('high_altitude', 'High altitude'), opt('air_conditioned', 'Mostly air-conditioned'), opt('other', 'Other / mixed')],
      }), data.environment.includes('other')
        ? companion('Please describe your environment', { key: 'customEnvironment',
          placeholder: 'For example, dusty, frequently outdoors, or mixed' }) : null),
      field('What would you most like Dermasutra to help you with?', {}, choices({
        multiple: true, value: goals.selected, options: GOALS,
        onPick: (v) => {
          const next = goals.selected.includes(v) ? goals.selected.filter((g) => g !== v) : [...goals.selected, v];
          data.primaryGoals = goalsToText(next, goals.custom);
        },
      }), goals.selected.includes('other') ? el('div', { class: 'q-companion' },
        el('label', {}, 'Tell us what else you’d like help with'),
        el('textarea', {
          class: 'q-input', rows: 3, maxLength: 300, value: goals.custom,
          placeholder: 'Add anything else you would like us to know',
          oninput: (e) => { data.primaryGoals = goalsToText(goals.selected, e.target.value); syncFooter(); },
        })) : null));
  }

  function stepContact() {
    const hint = data.market === 'india' ? 'Enter your 10-digit mobile number without the country code.'
      : data.market === 'us' ? 'Enter your 10-digit US number without the country code.'
        : 'Enter up to 10 digits without the country code.';
    const badPhone = data.phoneNumber.trim().length > 0 && !phoneValid(data.phoneNumber, data.market);
    return card('Contact and submit', null,
      el('p', { class: 'q-demo' }, el('b', {}, 'Demo only'),
        ' · these three answers are checked the same way as on the site, but they never leave this page.'),
      field('Email', {}, text({ key: 'email', type: 'email', placeholder: 'you@example.com' })),
      field('Phone number', { hint }, text({
        key: 'phoneNumber', type: 'tel', maxLength: 10,
        placeholder: data.market === 'india' ? '9876543210' : data.market === 'us' ? '4155550123' : 'Phone number',
        onInput: (e) => { e.target.value = e.target.value.replace(/\D/g, '').slice(0, 10); data.phoneNumber = e.target.value; },
      }), badPhone ? el('p', { class: 'q-error' }, 'Enter a valid phone number for your selected market.') : null),
      field('How did you hear about Dermasutra?', {},
        el('select', { class: 'q-input', onchange: (e) => {
          set('referralSource', e.target.value);
          if (e.target.value !== 'Other (please specify)') data.customReferralSource = '';
          render();
        } }, el('option', { value: '' }, 'Select an option'),
        REFERRALS.map((r) => el('option', { value: r, selected: data.referralSource === r }, r))),
        data.referralSource === 'Other (please specify)'
          ? companion('Please specify', { key: 'customReferralSource', area: true, maxLength: 250,
            placeholder: 'How did you hear about Dermasutra?' }) : null),
      el('div', { class: 'q-legal' },
        el('p', {}, 'Submitting this quiz creates your Dermasutra account so your responses and skin report can be saved securely.'),
        el('p', {}, 'By submitting, you agree to our Terms of Service and Privacy Policy.')),
      el('p', { class: 'q-care' }, 'Your answers help prepare a clinical review. Seek urgent medical care for severe, '
        + 'rapidly worsening, or emergency symptoms.'));
  }

  const STEPS = [stepEligibility, stepConcerns, stepSkin, stepLifestyle, stepHealth, stepPhotos, stepAbout, stepContact];

  // ---- frame ----
  let footerMessage = null, nextButton = null;

  function syncFooter() {
    if (!footerMessage) return;
    const ok = stepValid(step, data, photos);
    footerMessage.hidden = step === TOTAL || ok;
    nextButton.classList.toggle('waiting', !ok);
  }

  function go(delta) {
    if (delta === 1 && !stepValid(step, data, photos)) return;
    step = Math.min(TOTAL, Math.max(0, step + delta));
    render();
    root.scrollIntoView({ block: 'start' });
  }

  function submit() {
    if (!stepValid(TOTAL, data, photos)) return;
    // Every step is re-checked, so a result can never come from a half-filled quiz.
    for (let s = 1; s <= TOTAL; s++) {
      if (!stepValid(s, data, photos)) { step = s; render(); return; }
    }
    const images = photos.filter(Boolean).map((p) => ({
      fileName: encodeURIComponent(p.name), fileType: p.type, size: p.size, category: 'concern',
    }));
    // Contact details and attribution stay in the browser; they play no part in the result.
    const { email, phoneNumber, referralSource, customReferralSource, ...answers } = data;
    onSubmit({
      formData: { ...answers, images },
      photos: { front: photos[0] && photos[0].canvas, left: photos[1] && photos[1].canvas, right: photos[2] && photos[2].canvas },
    });
  }

  function welcome() {
    const shortcut = sampleAnswers.length ? el('div', { class: 'q-demo' },
      el('b', {}, 'Demo only'), el('span', {}, ' · start with every step already answered: '),
      sampleAnswers.map((sample) => el('button', {
        type: 'button', class: 'q-link',
        onclick: () => {
          data = { ...structuredClone(EMPTY_ANSWERS), ...structuredClone(sample.answers) };
          barriers = [...(sample.barriers || [])];
          photos = [null, null, null];
          openGroups = new Set(CONCERN_GROUPS.filter((g) => g.values.some((v) => data.currentConcerns.includes(v))).map((g) => g.label));
          step = 1;
          render();
        },
      }, sample.label))) : null;

    return el('div', { class: 'q-welcome' },
      el('h1', {}, 'Let’s understand what may be affecting your skin.'),
      el('p', {}, 'Developed with dermatologists to connect your concerns, current products and daily context, so '
        + 'your guidance starts with the full picture of your skin.'),
      el('ul', {}, ['Takes 5 minutes', 'Current products evaluated', 'Photos are optional', 'Information is private']
        .map((line) => el('li', {}, line))),
      el('button', { type: 'button', class: 'q-btn primary big', onclick: () => { step = 1; render(); } }, 'Begin My Assessment →'),
      shortcut);
  }

  function render() {
    if (step === 0) { footerMessage = nextButton = null; root.replaceChildren(welcome()); return; }
    const percent = Math.round(step / TOTAL * 100);
    footerMessage = el('p', { class: 'q-needed' }, 'Please answer the required questions above to continue.');
    nextButton = step === TOTAL
      ? el('button', { type: 'button', class: 'q-btn primary', onclick: submit }, 'Submit My Assessment')
      : el('button', { type: 'button', class: 'q-btn primary', onclick: () => go(1) }, `Next: ${NEXT_LABELS[step]} →`);

    root.replaceChildren(
      el('div', { class: 'q-bar' },
        el('span', { class: 'q-where' }, `${STEP_TITLES[step - 1]} · Step ${step} of ${TOTAL}`),
        el('div', { class: 'q-progress' }, el('span', {}, 'Progress'),
          el('div', { class: 'q-track' }, el('div', { class: 'q-fill', style: `width:${percent}%` })),
          el('span', {}, `${percent}%`))),
      STEPS[step - 1](),
      el('div', { class: 'q-foot' }, footerMessage,
        el('div', { class: 'q-nav' },
          el('button', { type: 'button', class: 'q-btn', onclick: () => go(-1) }, '← Previous'), nextButton)));
    syncFooter();
  }

  render();
  return {
    restart() { step = 0; render(); },
    backToQuiz() { step = TOTAL; render(); },
  };
}
