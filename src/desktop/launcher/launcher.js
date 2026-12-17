// This page has native setup access. The existing music web page does not.
const { invoke } = window.__TAURI__.core;
const $ = (id) => document.getElementById(id);
Object.assign(STRINGS, launcherTranslations);
let language = preferredLanguage(Object.keys(STRINGS), 'language');
const t = (key, values = {}) =>
  (STRINGS[language][key] ?? STRINGS.en[key] ?? key).replace(/\{(\w+)\}/g, (_, name) => values[name] ?? '');
// What the native side reports, in this page's language where it is a known message.
const localize = (message) => nativeText(message, t);

const STEPS = ['computer', 'configuration', 'models', 'launch'];
const SWITCHES = ['low_vram', 'split_vocab', 'decoder_half'];
const PRECISIONS = ['bf16', 'int8', 'int4', 'fp8', 'mxfp8'];
const gib = (bytes) => bytes / 2 ** 30;
const element = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
};
let polling = false;
let problem = null;         // why the start stopped, as the native side reported it
let lastLine = '';          // the latest line of the setup log
let started = 0;            // when the current launch began, for the elapsed time
let reached = 0;            // the furthest step the user has seen
let tuningChanged = false;
let onboarding = null;      // what the native side found: computer, recommendation, saved settings
let inspection = null;      // what the chosen models folder holds
// On Apple silicon only streamed or staged is chosen: MLX quantizes the language model
// when it loads it, and the memory switches belong to the NVIDIA runtime.
const mlx = () => onboarding?.recommended?.runtime === 'mlx';

// ---- the rail and the pages ----

function go(step) {
  const index = STEPS.indexOf(step);
  reached = Math.max(reached, index);
  const launching = step === 'launch';
  STEPS.forEach((name, position) => {
    $(`page-${name}`).hidden = name !== step;
    const entry = document.querySelector(`#steps [data-step="${name}"]`);
    entry.classList.toggle('current', position === index);
    entry.classList.toggle('done', position < index);
    // Steps already seen can be returned to; nothing can be changed while it starts.
    entry.querySelector('button').disabled = launching || position > reached || name === 'launch';
  });
  $(`page-${step}`).querySelector('.body').scrollTop = 0;
}

// ---- launch: the environment setup and the service start ----

function elapsed() {
  if (!polling) return;
  const seconds = Math.floor((Date.now() - started) / 1000);
  $('elapsed').textContent = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
  setTimeout(elapsed, 1000);
}

function showProgress() {
  go('launch');
  $('launch-title').textContent = t('title.preparing');
  $('description').textContent = t('description');
  $('message').textContent = t('starting');
  problem = null;
  lastLine = '';
  $('status-card').hidden = false;
  $('error-card').hidden = true;
  $('log-box').open = false;
}

function showError(error) {
  go('launch');
  $('launch-title').textContent = t('title.attention');
  $('description').textContent = t('attention.lead');
  problem = error;
  $('error-text').textContent = localize(error);
  $('status-card').hidden = true;
  $('error-card').hidden = false;
  $('log-box').open = Boolean($('log').textContent);
  polling = false;
}

async function begin(command, parameters) {
  showProgress();
  try {
    await invoke(command, parameters);
    if (!polling) {
      polling = true;
      started = Date.now();
      elapsed();
      await poll();
    }
  } catch (error) {
    showError(String(error));
  }
}

async function poll() {
  try {
    const state = await invoke('setup_status');
    const log = $('log');
    const follow = log.scrollTop + log.clientHeight >= log.scrollHeight - 8;
    log.textContent = state.lines.join('\n');
    if (follow) log.scrollTop = log.scrollHeight;
    lastLine = state.lines.at(-1) || '';
    $('message').textContent = lastLine ? localize(lastLine) : t('starting');
    if (state.error) {
      showError(state.error);
      return;
    }
    if (state.ready) {
      // The music page starts in a language chosen here, once per new choice; afterwards it
      // keeps its own saved choice.
      let sent = null;
      try { sent = localStorage.getItem('language-sent'); } catch { /* Storage is optional. */ }
      const chosen = sent !== chosenLanguage() ? chosenLanguage() : null;
      await invoke('open_studio', { language: chosen });
      try { if (chosen) localStorage.setItem('language-sent', chosen); } catch { /* Storage is optional. */ }
      polling = false;
      return;
    }
    setTimeout(poll, 300);
  } catch (error) {
    showError(String(error));
  }
}

// ---- the interface language ----

// The language picked on this page, or null while the page follows the system.
function chosenLanguage() {
  let saved = null;
  try { saved = localStorage.getItem('language'); } catch { /* Storage is optional. */ }
  return Object.hasOwn(STRINGS, saved ?? '') ? saved : null;
}

// Put every text on the page in the current language, including what is already shown.
function applyLanguage() {
  document.documentElement.lang = language === 'zh' ? 'zh-CN' : language;
  document.documentElement.dir = language === 'ar' ? 'rtl' : 'ltr';
  document.querySelectorAll('[data-text]').forEach((node) => { node.textContent = t(node.dataset.text); });
  $('language').value = language;
  $('language').setAttribute('aria-label', t('language'));
  $('token').placeholder = t('download.token');
  $('sheetsage2').title = t('models.sheet');
  $('models').placeholder = t('models.placeholder');
  if (onboarding) {
    for (const tile of document.querySelectorAll('.package-tile')) tile.refresh();
    languageFilter();
    showHardware();
    showPlan();
    showModels();
    if (!downloading) showOffer();
  }
  if (!$('page-launch').hidden) {
    $('launch-title').textContent = t(problem ? 'title.attention' : 'title.preparing');
    $('description').textContent = t(problem ? 'attention.lead' : 'description');
    if (problem) $('error-text').textContent = localize(problem);
    else $('message').textContent = lastLine ? localize(lastLine) : t('starting');
  }
}

function setLanguage(code) {
  language = code;
  try { localStorage.setItem('language', code); } catch { /* Storage is optional. */ }
  applyLanguage();
}

for (const [code, name] of Object.entries(LANGUAGE_NAMES)) {
  if (Object.hasOwn(STRINGS, code)) $('language').append(new Option(name, code));
}
// The native side keeps the choice too: its menus and dialogs follow it, and it is there when
// this page's storage is not.
$('language').addEventListener('change', () => {
  setLanguage($('language').value);
  invoke('set_language', { language }).catch(() => {});
});

// ---- this computer ----

function note(list, text, kind) {
  list.append(element('li', kind, text));
}

// One line of a card: what it is on the left, what was found on the right.
function fact(list, name, value, kind) {
  list.append(element('dt', '', name), element('dd', kind, value));
}

const shortName = (name) => name.replace(/^NVIDIA\s+/i, '').replace(/^GeForce\s+/i, '');

function showHardware() {
  const { hardware, recommended } = onboarding;
  const gpu = hardware.gpus[0];
  const notes = $('computer-notes');
  const facts = $('facts');
  notes.replaceChildren();
  facts.replaceChildren();
  $('vram').hidden = true;
  $('tier').hidden = true;
  if (!gpu) {
    $('gpu-name').textContent = t('hardware.none');
    note(notes, t('hardware.none.detail'));
  } else {
    const total = gib(gpu.total_bytes);
    $('gpu-name').textContent = shortName(gpu.name);
    if (recommended && !mlx()) {
      $('tier').hidden = false;
      $('tier').textContent = t(hardware.simulated ? 'tier.simulated' : 'tier', { tier: recommended.tier });
    }
    if (gpu.free_bytes != null && gpu.total_bytes > 0) {
      const used = gib(gpu.total_bytes - gpu.free_bytes);
      $('vram').hidden = false;
      $('vram-used').style.width = `${Math.min(100, (used / total) * 100)}%`;
      $('vram-used-text').textContent = t('hardware.used', { used: used.toFixed(1) });
      $('vram-free-text').textContent = t('hardware.free', { free: gib(gpu.free_bytes).toFixed(1) });
      if (used > 2) note(notes, t('other.programs', { used: used.toFixed(1) }), 'warning');
    }
    fact(facts, t(hardware.unified_memory ? 'hardware.unified' : 'hardware.vram'), `${total.toFixed(1)} GiB`);
    if (gpu.driver) fact(facts, t('hardware.driver'), gpu.driver);
  }
  hardware.gpus.slice(1).forEach((other) =>
    fact(facts, t('hardware.other'), `${shortName(other.name)} · ${Math.round(gib(other.total_bytes))} GiB`));
  if (hardware.ram_bytes) fact(facts, t('hardware.memory'), `${Math.round(gib(hardware.ram_bytes))} GiB`);
  fact(facts, t('hardware.system'), `${hardware.os} ${hardware.arch}`);
  if (recommended && !recommended.supported) note(notes, t('plan.unsupported'), 'warning');
}

// ---- how the models will run ----

// The choices as the form shows them, and the same from a plan or a saved launch object.
const choicesOf = (source) => (mlx() ? { staged: Boolean(source.staged) } : {
  precision: source.precision,
  staged: Boolean(source.staged),
  ...Object.fromEntries(SWITCHES.map((name) => [name, Boolean(source[name])])),
});
const radio = (name) => document.querySelector(`input[name="${name}"]:checked`)?.value;
const setRadio = (name, value) => {
  const input = document.querySelector(`input[name="${name}"][value="${value}"]`);
  if (input) input.checked = true;
};

function formChoices() {
  if (mlx()) return { staged: radio('staged') === 'true' };
  return {
    precision: radio('precision'),
    staged: radio('staged') === 'true',
    ...Object.fromEntries(SWITCHES.map((name) => [name, $(name).checked])),
  };
}

function fillForm(choices) {
  if (choices.precision) setRadio('precision', choices.precision);
  setRadio('staged', String(choices.staged));
  SWITCHES.forEach((name) => { $(name).checked = Boolean(choices[name]); });
}

const sameChoices = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const generation = (staged) => t(staged ? 'short.staged' : 'short.streamed');

function showPlan() {
  const plan = onboarding.recommended;
  const notes = $('notes');
  const facts = $('plan-facts');
  notes.replaceChildren();
  facts.replaceChildren();
  if (!plan) {
    $('plan-origin').textContent = t('origin.default');
    $('plan-title').textContent = t('plan.none.title');
    $('plan-text').textContent = t('plan.none');
    $('adjust').hidden = true;
    $('reset').hidden = true;
    return;
  }
  const chosen = formChoices();
  const recommended = choicesOf(plan);
  const same = sameChoices(chosen, recommended);
  const switches = SWITCHES.filter((name) => chosen[name]).map((name) => t(`switch.${name}`));
  const chip = mlx() ? '.mlx' : '';
  $('plan-origin').textContent = t(same ? 'origin.recommended' : 'origin.yours');
  $('plan-origin').classList.toggle('accent', same);
  $('plan-title').textContent = mlx()
    ? generation(chosen.staged)
    : `${chosen.precision.toUpperCase()} · ${generation(chosen.staged)}`;
  $('plan-text').textContent = same
    ? t(`plan.recommended${chip}`, { tier: plan.tier })
    : t(`plan.yours${chip}`, { tier: plan.tier, precision: plan.precision.toUpperCase(), generation: generation(plan.staged) });
  fact(facts, t('choice.precision'), mlx() ? t('precision.mlx', { bits: mlxBits() }) : t(`precision.${chosen.precision}`));
  fact(facts, t('choice.generation'), t(chosen.staged ? 'generation.staged' : 'generation.streamed'));
  if (!mlx()) fact(facts, t('choice.memory'), switches.length ? switches.join(t('separator')) : t('switch.none'));
  if (same) {
    fact(facts, t('basis'), t(`basis.${plan.basis}.badge${chip}`));
    if (plan.basis !== 'measured') note(notes, t(`basis.${plan.basis}${chip}`));
    if (mlx() && plan.staged) note(notes, t('plan.slow.mlx'));
  }
  $('reset').hidden = same;
  $('generation-note').textContent = t(chosen.staged ? 'generation.staged' : 'generation.streamed');
  if (mlx()) return;
  // Under the choices, what the selected one means.
  const missing = Boolean(inspection?.exists && !inspection.precisions.includes(chosen.precision));
  $('precision-note').textContent = t(`precision.${chosen.precision}`) + (missing ? ` ${t('mark.missing')}` : '');
  $('precision-note').classList.toggle('warning', missing);
}

function fillPrecisions() {
  const list = $('precisions');
  const current = radio('precision');
  list.replaceChildren();
  for (const precision of PRECISIONS) {
    const label = element('label', 'pill');
    const input = element('input');
    input.type = 'radio';
    input.name = 'precision';
    input.value = precision;
    label.append(input, element('span', '', precision.toUpperCase()));
    if (onboarding.recommended?.precision === precision) label.classList.add('recommended');
    if (inspection?.exists && !inspection.precisions.includes(precision)) label.classList.add('absent');
    list.append(label);
  }
  if (current) setRadio('precision', current);
}

// ---- model files ----

function stepChoices() {
  if (!$('step15').checked) return {};
  const prefix = radio('step-size') === '4B' ? 'xl-' : '';
  return { step_lm: radio('step-lm'), step_dit: prefix + radio('step-variant'), step_vae: radio('step-vae') };
}

// Cards reflect only recipes supported by the installed engine. Keep all
// panels mounted so that changing tabs never drops an explicit selection.
const modelNames = {
  flash: 'V1 Flash', yue2: 'YuE2', 'ace-step-1.5': 'ACE-Step 1.5', 'ace-step-1.0': 'ACE-Step 1.0',
  'flash-q4': 'Flash GGUF · Q4', 'flash-q8': 'Flash GGUF · Q8', 'flash-f16': 'Flash GGUF · F16',
  supertonic: 'Supertonic 3', 'moss-sfx': 'MOSS SoundEffect v2',
};
const tasks = ['music', 'tts', 'sfx', 'other'];
const featured = {
  music: ['ace_music', 'ace_step', 'yue2', 'heartmula'],
  tts: ['supertonic', 'pocket_tts', 'qwen3_tts', 'kokoro_tts'],
  sfx: ['moss_soundeffect', 'stable_audio', 'controlfoley', 'minimax_h3'],
  other: [],
};
let implicitFlash = false;
let currentTask = 'music';
let expanded = false;

function audioSelections() {
  return Object.keys(onboarding.audio_models || {}).filter(id => $(id)?.checked);
}

function playableModels() {
  return [
    $('flash').checked && 'flash', $('yue2').checked && 'yue2',
    $('step15').checked && 'ace-step-1.5', $('step10').checked && 'ace-step-1.0',
    ...audioSelections().filter(id => !onboarding.audio_models[id].download_only),
  ].filter(Boolean);
}

const grid = kind => $(kind === 'music' ? 'music-grid' : 'panel-' + kind);

// Show only declared family languages. Keep unlabelled packages in the unfiltered list.
function languageCodes(card) {
  if (!Array.isArray(card.languages)) return [];
  // Family specs mix locale tags, dialect names (ar-MSA) and free text.
  // Pass only the primary language to Intl, even for non-standard dialects.
  return card.languages.flatMap(value => {
    const match = /^([a-z]{2,3})(?:[-_][a-z]+)?$/i.exec(value);
    return match ? [match[1].toLowerCase()] : [];
  });
}

function languageFilter() {
  const menu = $('catalog-language');
  const current = menu.value;
  const codes = new Set();
  for (const card of Object.values(onboarding.audio_models || {})) {
    if (card.kind === currentTask) {
      for (const code of languageCodes(card)) codes.add(code);
    }
  }
  const names = new Intl.DisplayNames([language], { type: 'language' });
  menu.replaceChildren(new Option(t('models.any_language'), ''));
  for (const code of [...codes].sort()) menu.append(new Option(names.of(code) || code, code));
  if (codes.has(current)) menu.value = current;
  menu.hidden = !codes.size;
  menu.setAttribute('aria-label', t('models.any_language'));
  $('catalog-size').setAttribute('aria-label', t('models.any_size'));
}

function matchingPackages(variants, query, lang, limit) {
  return variants.filter(([id, card]) => {
    if (lang && !languageCodes(card).includes(lang)) return false;
    if (limit && (!card.size || card.size > limit * 2 ** 30)) return false;
    const text = [id, card.package, card.title, card.label, card.repo].join(' ').toLowerCase();
    return query.split(/\s+/).every(word => text.includes(word));
  });
}

function filterCatalog() {
  const cards = [...grid(currentTask).children];
  const query = $('catalog-search').value.trim().toLowerCase();
  const more = $('catalog-more');
  const limit = currentTask === 'other' ? 0 : 4;
  const all = expanded || !limit || cards.length <= limit;
  $('cpp-library').hidden = !cards.length;
  $('catalog-count').textContent = String(cards.length);
  more.hidden = cards.length <= limit || !limit;
  more.setAttribute('aria-expanded', String(all));
  more.textContent = t(expanded ? 'models.less' : 'models.more');
  $('catalog-search-row').hidden = !all || cards.length <= 4;
  $('catalog-search').placeholder = t('models.search');
  $('catalog-search').setAttribute('aria-label', t('models.search'));
  let visible = 0;
  cards.forEach((card, index) => {
    const chosen = card.querySelector('input').checked;
    const matches = card.filterPackages(query, $('catalog-language').value, Number($('catalog-size').value));
    card.hidden = all ? !matches : index >= limit && !chosen;
    if (!card.hidden) visible++;
  });
  $('catalog-empty').hidden = visible > 0;
}

function selectTask(task) {
  currentTask = task;
  $('catalog-language').value = '';
  $('catalog-size').value = '';
  languageFilter();
  expanded = false;
  $('catalog-search').value = '';
  $('music-options').hidden = task !== 'music';
  $('music-grid').hidden = task !== 'music';
  for (const kind of tasks) {
    const tab = $('tab-' + kind);
    tab.setAttribute('aria-selected', String(kind === task));
    tab.tabIndex = kind === task ? 0 : -1;
    $('panel-' + kind).hidden = kind !== task;
  }
  filterCatalog();
}

// One family per tile. Changing the package of a checked tile updates the
// download and the startup choice together, without selecting another task.
function familyCard(variants, active) {
  const tile = element('div', 'package-tile');
  const label = element('label');
  const check = element('input');
  check.type = 'checkbox';
  const title = element('strong');
  const meta = element('span', 'package-info');
  const menu = element('select');
  const link = element('a', 'package-link', '↗');
  link.target = '_blank';
  link.rel = 'noopener noreferrer';
  const rank = ([id, card]) => {
    if (id === active) return 0;
    if (['flash-q4','supertonic','moss-sfx'].includes(id)) return 1;
    if (card.download_only) return 5;
    if (card.recommended) return 2;
    return id.includes('q8_0') ? 3 : 4;
  };
  variants.sort((a, b) => rank(a) - rank(b));
  const first = variants[0][1];
  title.textContent = first.title;
  for (const [id, card] of variants) {
    const variant = card.label.replace(first.title, '').trim() || card.format.toUpperCase();
    menu.append(new Option(variant, id));
    modelNames[id] = card.label + ' · audio.cpp';
  }
  function updatePackage() {
    const card = onboarding.audio_models[menu.value];
    check.id = menu.value;
    menu.setAttribute('aria-label', first.title + ' · ' + t('step.models'));
    menu.title = card.label;
    link.href = 'https://huggingface.co/' + card.repo;
    link.title = card.repo;
    link.setAttribute('aria-label', card.title + ' · Hugging Face');
    meta.textContent = [card.download_only ? t('models.files_only') : card.backend.toUpperCase(),
      card.size ? amount(card.size) : card.format.toUpperCase(),
      ['experimental', 'community', 'testing'].includes(card.status) ? t('models.' + card.status) : '',
      card.gated ? t('models.access') : ''].filter(Boolean).join(' · ');
  }
  check.checked = menu.value === active;
  menu.onchange = event => {
    event.stopPropagation();
    updatePackage();
    if (check.checked) check.dispatchEvent(new Event('change', { bubbles: true }));
  };
  tile.filterPackages = (query, lang, limit) => {
    const matches = matchingPackages(variants, query, lang, limit);
    const ids = new Set(matches.map(([id]) => id));
    // Filtering must never change an existing download. Keep its option visible
    // until the user deliberately chooses a replacement in the same family.
    for (const option of menu.options) {
      option.hidden = !ids.has(option.value) && !(check.checked && option.selected);
    }
    if (!check.checked && matches.length && !ids.has(menu.value)) {
      menu.value = matches[0][0];
      updatePackage();
    }
    return matches.length > 0;
  };
  tile.refresh = updatePackage;
  updatePackage();
  label.append(check, title, meta);
  tile.append(label, menu, link);
  return tile;
}

function setupAudioCards(saved, explicit) {
  const catalog = onboarding.audio_models || {};
  const requested = new URLSearchParams(location.search).get('task');
  const active = !explicit && saved.model === 'audiocpp' && catalog[saved.audiocpp] ? saved.audiocpp : null;
  implicitFlash = !explicit && (!onboarding.settings.onboarded || Boolean(requested)) && $('flash').checked;
  if (active) $('flash').checked = false;
  $('startup-model').replaceChildren();
  for (const kind of tasks) {
    const groups = new Map();
    for (const [id, card] of Object.entries(catalog)) {
      if (card.kind !== kind || !card.family) continue;
      if (!groups.has(card.family)) groups.set(card.family, []);
      groups.get(card.family).push([id, card]);
    }
    const order = family => {
      const index = featured[kind].indexOf(family);
      return index < 0 ? 100 : index;
    };
    const families = [...groups].sort(([a], [b]) => order(a) - order(b) || a.localeCompare(b));
    grid(kind).replaceChildren(...families.map(([, variants]) => familyCard(variants, active)));
    $('tab-' + kind).hidden = kind !== 'music' && !families.length;
  }
  $('model-tabs').hidden = tasks.slice(1).every(kind => $('tab-' + kind).hidden);
  const task = tasks.includes(requested) && !$('tab-' + requested).hidden ? requested : catalog[active]?.kind;
  selectTask(task || 'music');
}

function refreshStartup(preferred) {
  if (!onboarding.audio_models) return;
  const selected = playableModels();
  const list = $('startup-model');
  const current = preferred || list.value;
  list.replaceChildren(...selected.map(id => new Option(modelNames[id], id)));
  if (selected.includes(current)) list.value = current;
  $('startup-row').hidden = selected.length < 2;
  const audio = audioSelections();
  const licenses = $('package-licenses');
  licenses.hidden = !audio.length;
  if (audio.length) {
    $('package-links').replaceChildren(...modelLicenses.audio(audio.map(id => onboarding.audio_models[id])));
  }
  const summary = $('selected-models');
  summary.replaceChildren();
  summary.hidden = !audio.length && currentTask === 'music';
  for (const id of [...selected.filter(id => !audio.includes(id)), ...audio]) {
    const item = element('button', '', modelNames[id] + '  ×');
    item.type = 'button';
    item.onclick = () => $({ 'ace-step-1.5': 'step15', 'ace-step-1.0': 'step10' }[id] || id).click();
    summary.append(item);
  }
  for (const kind of tasks) {
    const count = grid(kind).querySelectorAll('input:checked').length +
      (kind === 'music' ? $('panel-music').querySelectorAll('input:checked').length : 0);
    $('tab-' + kind).querySelector('.tab-count').textContent = count || '';
  }
  filterCatalog();
}

// The scan accounts for an existing checkpoint of a different width.
// With an empty folder, download the last selected width or the default.
function mlxBits() {
  return inspection?.mlx_bits ?? onboarding.settings?.mlx_bits ?? 4;
}

function showModels(preferred) {
  refreshStartup(preferred);
  const list = $('models-status');
  const notes = $('models-notes');
  list.replaceChildren();
  notes.replaceChildren();
  const lm = mlx() ? Boolean(inspection?.mlx_bits) : Boolean(inspection?.precisions.length);
  const flash = $('flash').checked;
  const step = stepChoices();
  const matchesStep = ([lm, dit, vae]) => lm === step.step_lm && dit === step.step_dit && vae === step.step_vae;
  const stepReady = inspection?.step15.some(matchesStep);
  $('step-options').hidden = !step.step_lm;
  const native = $('yue2').checked;
  const step10 = $('step10').checked;
  const sheet = $('sheetsage2').checked;
  // Keep the displayed rows and the Start button on the same selection.
  const extras = [];
  if (native) {
    extras.push(['YuE2', inspection?.weights.yue2, inspection?.yue2]);
  }
  if (step.step_lm) extras.push(['ACE-Step 1.5', inspection?.weights.step15.some(matchesStep), stepReady]);
  if (step10) extras.push(['ACE-Step 1.0', inspection?.weights.step10, inspection?.step10]);
  if (sheet) extras.push(['SheetSage2 + MERT', inspection?.weights.sheetsage2, inspection?.sheetsage2]);
  const audio = audioSelections();
  if (onboarding.saved_engine && audio.includes(onboarding.saved_engine[0])) {
    extras.push(['audio.cpp · ' + onboarding.saved_engine[1], true, true]);
  }
  if (audio.some(id => id !== onboarding.saved_engine?.[0] && !onboarding.audio_models[id].download_only)) {
    const ready = inspection?.audio_engine_ready;
    extras.push([`audio.cpp · ${onboarding.audio_pin}`, ready, ready, 'models.pending_engine']);
  }
  for (const id of audio) {
    const installed = inspection?.audiocpp?.includes(id);
    extras.push([modelNames[id], installed, installed, 'models.pending_weights']);
  }
  const flashReady = !flash || (lm && (!mlx() || inspection.drafter)
    && inspection.dit && inspection.decoder);
  const filesFound = flashReady && extras.every(([, present]) => present);
  const ready = playableModels().length > 0 && filesFound && extras.every(([, , usable]) => usable);
  $('third-party').hidden = !audio.length && !sheet && !step.step_lm && !step10 && !native;
  // Show each license only once, including dependencies of the selected recipe.
  $('weight-licenses').hidden = !flash && !sheet && !step.step_lm && !step10 && !native
    && !audio.some(id => id.startsWith('flash-') || id === 'supertonic' || id === 'moss-sfx');
  $('flash-license').hidden = !flash && !audio.some(id => id.startsWith('flash-'));
  $('supertonic-license').hidden = !audio.includes('supertonic');
  $('moss-license').hidden = !audio.includes('moss-sfx');
  $('step15-license').hidden = !step.step_lm;
  $('step10-license').hidden = !step10;
  $('scrag-license').hidden = step.step_vae !== 'scragvae';
  $('sheet-license').hidden = $('mert-license').hidden = !sheet;
  $('vae-license').hidden = !native;
  $('sheet-info').hidden = !sheet;
  $('yue2-license').hidden = !native;
  if (!inspection) {
    note(notes, t('models.none'));
  } else if (!inspection.exists) {
    note(notes, t('models.create_folder'));
  } else {
    // File detection is independent of the managed runtime on a new computer.
    const found = (present, usable = present) => {
      if (!present) return [t('models.missing'), 'warning'];
      return usable ? [t('models.found'), ''] : [t('models.runtime'), 'warning'];
    };
    if (flash) {
      if (mlx()) {
        fact(list, t('models.lm'), ...found(lm));
        fact(list, t('models.drafter'), ...found(inspection.drafter));
      } else {
        fact(list, t('models.lm'),
          lm ? inspection.precisions.map((name) => name.toUpperCase()).join(' · ') : t('models.missing'),
          lm ? '' : 'warning');
      }
      fact(list, t('models.dit'), ...found(inspection.dit));
      fact(list, t('models.decoder'), ...found(inspection.decoder));
      if (!lm) note(notes, t(mlx() ? 'models.lm.none.mlx' : 'models.lm.none'), 'warning');
      if (mlx() && !inspection.drafter) note(notes, t('models.drafter.none'), 'warning');
      const wanted = onboarding.recommended && !mlx() ? formChoices().precision : null;
      if (wanted && inspection.loads && inspection.loads !== wanted) {
        note(notes, inspection.loads === 'bf16'
          ? t('models.oversize', { wanted: wanted.toUpperCase() })
          : t('models.substitute', { wanted: wanted.toUpperCase(), loads: inspection.loads.toUpperCase() }), 'warning');
      }
    }
    for (const [name, present, usable, pending] of extras) {
      if (!present && pending) fact(list, name, t(pending));
      else fact(list, name, ...found(present, usable));
    }
  }
  $('begin').disabled = downloading || !ready;
  if (!playableModels().length) {
    $('begin-hint').textContent = t('models.pick_start');
    return;
  }
  $('begin-hint').textContent = t(ready ? 'begin.hint.ready'
    : filesFound ? 'begin.hint.runtime' : 'begin.hint.models');
}

let inspectTimer;
let scanNumber = 0;
async function inspect() {
  clearTimeout(inspectTimer);
  const scan = ++scanNumber;
  const path = $('models').value.trim();
  const result = path
    ? await invoke('inspect_models', { path, precision: onboarding.recommended && !mlx() ? formChoices().precision : null })
    : null;
  if (scan !== scanNumber || path !== $('models').value.trim()) return;
  inspection = result;
  fillPrecisions();
  if (onboarding.recommended) showPlan();
  showModels();
  askOffer();
}

// ---- downloading the model files ----

let offer = null;           // what the hub would send for the current choices
let asked = 0;              // the latest question to the hub; earlier answers are dropped
let downloading = false;
let failure = null;         // why the last download ended, shown until something is changed

// Reuse Flash both on first setup and when returning from Settings. A missing
// audio model or a new precision still goes through the full download plan.
function addonsOnly() {
  if (!$('flash').checked) return true;
  if (!inspection || inspection.path !== $('models').value.trim()) return false;
  if (!audioSelections().length && !$('sheetsage2').checked && !$('step15').checked && !$('step10').checked && !$('yue2').checked) return false;
  if (!(inspection.dit && inspection.decoder)) return false;
  if (mlx()) return inspection.drafter && Boolean(inspection.mlx_bits);
  return onboarding.recommended ? inspection.precisions.includes(formChoices().precision) : inspection.precisions.length > 0;
}

const downloadRequest = () => ({
  addons_only: addonsOnly(),
  audiocpp: audioSelections(),
  path: $('models').value.trim(),
  precision: mlx() ? (mlxBits() === 16 ? 'bf16' : `int${mlxBits()}`) : onboarding.recommended ? formChoices().precision : null,
  yue2: $('yue2').checked,
  step10: $('step10').checked,
  ...stepChoices(),
  sheetsage2: $('sheetsage2').checked,
  source: radio('source') || 'auto',
  token: $('token').value.trim() || null,
});

// Sizes as people read them: megabytes until there is a gigabyte.
const amount = (bytes) => (bytes < 2 ** 30 ? `${Math.round(bytes / 2 ** 20)} MiB` : `${gib(bytes).toFixed(2)} GiB`);

// A failure is {kind, message} from the native side, or anything else as text.
function showOffer(error = failure) {
  const runtimeOnly = offer?.needs_install && !offer.remaining_bytes && !offer.unknown_size;
  $('download-title').textContent = t(runtimeOnly ? 'download.runtime' : 'download.title');
  const kind = error?.kind || (error ? 'other' : null);
  const hubName = (error?.source || radio('source')) === 'modelscope' ? t('download.modelscope') : 'Hugging Face';
  // A complete local installation can go straight to Start.
  $('download-card').hidden = Boolean(offer && !offer.remaining_bytes && !offer.needs_install && !error && !downloading);
  $('download-error').hidden = !error;
  $('download-error-text').textContent = error ? t(`download.error.${kind}`, { hub: hubName }) : '';
  $('download-error-detail').textContent = error ? (error.message ?? String(error)) : '';
  // A private repository needs a token: it can be typed here.
  if (kind === 'private' || kind === 'forbidden') {
    $('token-row').hidden = false;
    if (kind === 'private') $('token').focus();
  }
  const retry = !offer && Boolean(error);
  $('download').disabled = !retry && (!offer || (!offer.remaining_bytes && !offer.needs_install));
  $('download').textContent = t(retry ? 'retry' : runtimeOnly ? 'download.runtime'
    : offer?.needs_install ? 'download.install' : 'download.begin');
  if (!offer) {
    $('download-size').textContent = '';
    $('download-text').textContent = error ? t('download.unavailable') : t('download.asking');
    return;
  }
  setRadio('source', offer.source);
  $('source-choices').hidden = addonsOnly();
  // A partial size (e.g. just the engine) would understate the download.
  $('download-size').textContent = !offer.unknown_size && offer.remaining_bytes ? amount(offer.remaining_bytes) : '';
  const folders = (offer.folders || []).map(id => onboarding.audio_models?.[id]?.label || modelNames[id] || id).join(t('separator'));
  if (offer.folders?.includes('audio.cpp')) {
    // The engine is installed separately from the user's weights folder.
    $('download-text').textContent = t('download.selection') + ' · ' + folders;
    return;
  }
  const message = offer.unknown_size ? 'download.offer' : !offer.remaining_bytes ? 'download.complete'
    : offer.remaining_bytes < offer.bytes ? 'download.partly' : 'download.offer';
  $('download-text').textContent = t(message, { folders, path: offer.path, remaining: amount(offer.remaining_bytes) });
}

async function askOffer() {
  if (downloading) return;
  const question = ++asked;
  if (!playableModels().length && !audioSelections().length) {
    $('download-card').hidden = true;
    return;
  }
  $('download-card').hidden = false;
  offer = null;
  showOffer();
  let timer;
  try {
    // Mixed native installs can still need a remote listing. A stalled hub
    // must leave a working Retry action, never a permanently disabled button.
    const timeout = new Promise((_, reject) => {
      timer = setTimeout(() => reject({ kind: 'unreachable', message: t('download.unavailable') }), 30000);
    });
    const answer = await Promise.race([invoke('models_offer', { request: downloadRequest() }), timeout]);
    if (question !== asked) return;
    offer = answer;
    showOffer();
  } catch (error) {
    if (question === asked) {
      failure = error;
      showOffer(error);
    }
  } finally {
    clearTimeout(timer);
  }
}

function showDownloading(on) {
  downloading = on;
  $('download-choices').hidden = on;
  $('download-progress').hidden = !on;
  ['models', 'browse', 'components'].forEach((id) => { $(id).disabled = on; });
  if (on) $('begin').disabled = true;
}

let marks = [];             // (time, bytes) of the last polls, for the rate

function downloadMessage(progress) {
  if (!progress.bytes) return t('download.connecting');
  const now = Date.now();
  if (marks.length && progress.bytes_done < marks[marks.length - 1][1]) marks = [];
  marks.push([now, progress.bytes_done]);
  if (marks.length > 12) marks.shift();
  const [then, before] = marks[0];
  const rate = now > then ? ((progress.bytes_done - before) * 1000) / (now - then) : 0;
  const values = {
    percent: ((100 * progress.bytes_done) / progress.bytes).toFixed(1),
    done: amount(progress.bytes_done), total: amount(progress.bytes),
    rate: `${(rate / 2 ** 20).toFixed(1)} MiB/s`, file: progress.file, retries: progress.retries,
  };
  if (progress.retries) return t('download.retrying', values);
  return t(progress.checking ? 'download.checking' : 'download.progress', values);
}

async function followDownload() {
  const status = await invoke('download_status');
  const { progress } = status;
  if (status.running) {
    $('download-bar').style.width = `${progress.bytes ? (100 * progress.bytes_done) / progress.bytes : 0}%`;
    const phase = progress.file?.startsWith('audio.cpp · ') ? 'audio.cpp' : t('step.models');
    $('download-message').textContent = status.installing || phase + ' · ' + downloadMessage(progress);
    setTimeout(() => followDownload().catch((error) => { showDownloading(false); showOffer(error); }), 500);
    return;
  }
  showDownloading(false);
  if (status.path && !$('models').value.trim()) $('models').value = status.path;
  failure = status.error || null;
  await inspect();
}

$('download').addEventListener('click', async () => {
  if (!offer) {
    failure = null;
    await askOffer();
    return;
  }
  // Downloading into the default folder makes it the chosen one.
  if (!$('models').value.trim() && offer) $('models').value = offer.path;
  const request = downloadRequest();
  showDownloading(true);
  $('download-bar').style.width = '0%';
  $('download-message').textContent = t('download.connecting');
  $('download-error').hidden = true;
  marks = [];
  failure = null;
  try {
    await invoke('download_models', { request });
    await followDownload();
  } catch (error) {
    showDownloading(false);
    showOffer(error);
  }
});
$('download-stop').addEventListener('click', () => invoke('stop_download'));
const changed = () => { failure = null; askOffer(); };
document.querySelectorAll('input[name="source"]').forEach((input) => input.addEventListener('change', changed));
$('token').addEventListener('change', changed);
$('catalog-search').addEventListener('input', filterCatalog);
for (const id of ['catalog-language', 'catalog-size']) {
  $(id).addEventListener('change', filterCatalog);
}
$('catalog-more').onclick = () => {
  expanded = !expanded;
  $('catalog-search').value = '';
  $('catalog-language').value = '';
  $('catalog-size').value = '';
  filterCatalog();
  if (expanded) $('catalog-search').focus({ preventScroll: true });
};
for (const kind of tasks) {
  const tab = $('tab-' + kind);
  tab.addEventListener('click', () => { selectTask(kind); showModels(); });
  tab.addEventListener('keydown', (event) => {
    if (!['ArrowRight', 'ArrowLeft', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const visible = tasks.filter(name => !$('tab-' + name).hidden);
    const forward = (event.key === 'ArrowRight') !== (document.documentElement.dir === 'rtl');
    const next = visible[(visible.indexOf(kind) + (forward ? 1 : -1) + visible.length) % visible.length];
    const target = event.key === 'Home' ? visible[0] : event.key === 'End' ? visible.at(-1) : next;
    selectTask(target);
    showModels();
    $('tab-' + target).focus();
  });
}
$('components').addEventListener('change', ({ target }) => {
  if (target.id === 'startup-model' || target.id.startsWith('catalog-')) return;
  // On first install, picking speech alone should not download Flash as well.
  if (implicitFlash && target.checked && onboarding.audio_models?.[target.id]) $('flash').checked = false;
  implicitFlash = false;
  if (!playableModels().length && !audioSelections().length) {
    showModels();
    ++asked;
    offer = null;
    $('download-card').hidden = true;
    return;
  }
  const id = { step15: 'ace-step-1.5', step10: 'ace-step-1.0' }[target.id] || target.id;
  showModels(target.checked && modelNames[id] ? id : undefined);
  changed();
});

async function showWizard() {
  tuningChanged = false;
  onboarding = await invoke('onboarding_state');
  reached = 0;
  $('models').value = onboarding.settings.models || '';
  const installed = onboarding.models;
  const launch = onboarding.settings.launch || {};
  const request = new URLSearchParams(location.search);
  const dit = request.get('step_dit') || launch.step_dit || 'xl-sft';
  const explicit = request.has('step_lm') || ['flash', 'yue2', 'step10'].includes(request.get('add'));
  $('step10').checked = request.get('add') === 'step10' || (!explicit && launch.model === 'ace-step-1.0');
  $('step15').checked = request.has('step_lm') || (!explicit && launch.model === 'ace-step-1.5');
  $('yue2').checked = request.get('add') === 'yue2' || (!explicit && launch.model === 'yue2');
  $('flash').checked = !$('step15').checked && !$('step10').checked && !$('yue2').checked;
  setupAudioCards(launch, explicit);
  setRadio('step-lm', request.get('step_lm') || launch.step_lm || '4B');
  setRadio('step-vae', request.get('step_vae') || launch.step_vae || 'official');
  setRadio('step-size', dit.startsWith('xl-') ? '4B' : '2B');
  setRadio('step-variant', dit.endsWith('turbo') ? 'turbo' : 'sft');
  $('sheetsage2').checked = request.get('add') === 'sheet' || Boolean(installed?.sheetsage2 && onboarding.settings.managed_sheet);
  $('choice-precision').hidden = mlx();
  $('choice-memory').hidden = mlx();
  fillPrecisions();
  if (onboarding.recommended) {
    const saved = onboarding.settings.launch;
    // Saved manual choices are laid over the recommendation, as the service does.
    fillForm(saved?.mode === 'manual'
      ? choicesOf({ ...onboarding.recommended, ...saved })
      : choicesOf(onboarding.recommended));
    $('choices').hidden = sameChoices(formChoices(), choicesOf(onboarding.recommended));
    $('adjust').hidden = !$('choices').hidden;
  }
  showHardware();
  showPlan();
  go(location.hash === '#models' ? 'models' : 'computer');
  await inspect();
  // A download started before the page was reopened is followed again.
  if ((await invoke('download_status')).running) {
    showDownloading(true);
    await followDownload();
  }
}

function launchChoices() {
  const saved = { ...onboarding.settings.launch };
  const step = stepChoices();
  const selected = playableModels();
  const model = selected.includes($('startup-model').value) ? $('startup-model').value : selected[0];
  if (onboarding.audio_models?.[model]) {
    const version = onboarding.saved_engine?.[0] === model ? onboarding.saved_engine[1] : onboarding.audio_pin;
    return { mode: 'auto', model: 'audiocpp', audiocpp: model, audiocpp_version: version };
  }
  delete saved.audiocpp;
  delete saved.audiocpp_version;
  const shared = {
    model,
    step_lm: step.step_lm || saved.step_lm,
    step_dit: step.step_dit || saved.step_dit,
    step_vae: step.step_vae || saved.step_vae,
    loop_depth: saved.loop_depth,
  };
  if (!onboarding.recommended) return { mode: 'auto', ...saved, ...shared };
  // Opening the download step directly should preserve hidden tuning values.
  if (location.hash === '#models' && !tuningChanged) return { mode: 'auto', ...saved, ...shared };
  const chosen = formChoices();
  if (sameChoices(chosen, choicesOf(onboarding.recommended))) {
    return { mode: saved.mode === 'off' ? 'off' : 'auto', ...shared };
  }
  return { ...saved, mode: 'manual', ...chosen, ...shared };
}

document.querySelectorAll('[data-go]').forEach((button) =>
  button.addEventListener('click', () => go(button.dataset.go)));
document.querySelectorAll('#steps button').forEach((button) =>
  button.addEventListener('click', () => go(button.parentElement.dataset.step)));
$('adjust').addEventListener('click', () => { $('choices').hidden = false; $('adjust').hidden = true; });
$('reset').addEventListener('click', () => { tuningChanged = true; fillForm(choicesOf(onboarding.recommended)); showPlan(); inspect(); });
$('choices').addEventListener('change', () => { tuningChanged = true; showPlan(); inspect(); });
// Pasting a folder should refresh the list without waiting for focus to move.
// Never allow Start or Download to apply the previous directory's result.
$('models').addEventListener('input', () => {
  clearTimeout(inspectTimer);
  ++asked;
  inspection = offer = failure = null;
  $('begin').disabled = $('download').disabled = true;
  $('models-status').replaceChildren();
  $('models-notes').replaceChildren();
  $('download-card').hidden = true;
  inspectTimer = setTimeout(inspect, 250);
});
$('browse').addEventListener('click', async () => {
  const folder = await invoke('pick_folder');
  if (folder) {
    $('models').value = folder;
    await inspect();
  }
});
$('begin').addEventListener('click', () =>
  begin('apply_setup', { models: $('models').value.trim() || null, sheetsage2: $('sheetsage2').checked, launch: launchChoices() }));
$('retry').addEventListener('click', () => begin('begin_setup'));
$('change').addEventListener('click', () => showWizard().catch((error) => showError(String(error))));

// The steps are shown the first time, and whenever the menu asks for them ("#setup").
// Afterwards, and when a service is already running, the page goes straight to it.
applyLanguage();
(async () => {
  try {
    const state = await invoke('onboarding_state');
    const saved = state.settings.language;
    if (Object.hasOwn(STRINGS, saved ?? '') && saved !== language) setLanguage(saved);
    if (['#setup', '#models'].includes(location.hash) || (!state.running && !state.settings.onboarded)) {
      await showWizard();
    } else {
      reached = STEPS.length - 1;
      await begin('begin_setup');
    }
  } catch (error) {
    showError(String(error));
  }
})();
