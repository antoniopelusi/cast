import { ModelManager, Wllama } from '../../vendor/wllama/index.min.js';

const local = path => new URL(path, import.meta.url).href;
const WASM = { default: local('../../vendor/wllama/wllama.wasm') };
const COMPAT = { wasm: local('../../vendor/wllama/compat/wllama.wasm') };

const MODEL_REPO = 'https://huggingface.co/antoniopelusi/cast/resolve/main/';
const character = (id, name, bytes) => ({ id, name, quant: 'Q4_0', bytes, file: `cast-Q4_0_${id}.gguf` });
const BASE = { id: 'base', name: 'Base', quant: 'F16', bytes: 224198144, file: 'cast-F16.gguf' };
const MODELS = [
  BASE,
  character('beethoven', 'Beethoven', 63667616),
  character('caesar', 'Caesar', 63667584),
  character('cleopatra', 'Cleopatra', 63667616),
  character('hermione', 'Hermione', 63667616),
  character('martin_luther_king', 'Martin Luther King', 63667616),
  character('newton', 'Newton', 63667584),
  character('socrates', 'Socrates', 63667616),
  character('spartacus', 'Spartacus', 63667616),
  character('voldemort', 'Voldemort', 63667616),
];
const TOTAL_BYTES = MODELS.reduce((sum, model) => sum + model.bytes, 0);
const CONTEXT_SIZE = 1472;
const TOKENS_PER_MESSAGE = 10;
const DEFAULTS = { temperature: 0.4, repeatPenalty: 1.1 };
const MAX_SEED = 4294967294; // 4294967295 means "random" in llama.cpp
const FADE = { duration: 200, easing: 'ease' };
const LOAD_FILL = { duration: 4000, easing: 'cubic-bezier(0.1, 0.6, 0.3, 1)', fill: 'forwards' };

const $ = id => document.getElementById(id);
const scroller = $('scroller');
const input = $('input');
const touchScreen = matchMedia('(pointer: coarse)').matches;
const fadeIn = element => element.animate({ opacity: [0, 1] }, FADE);

const turns = [];
const manager = new ModelManager();
const stored = new Map();
const downloads = new Map();
const rows = [];
let engine;
let selected = null;
let loadedId = null;
let queue = Promise.resolve();
let generating = Promise.resolve();
let armed = null;
let downloadingAll = false;
let view = 'checking';
let controller = null;
let conversation = 0;
let clearing = false;
let seed;
let pinned = true;

const VIEWS = {
  checking: 'Looking for the models…',
  none: () => 'Choose a model at the top to start chatting',
  missing: () => `Download ${selected.name} from the list at the top to start chatting`,
  downloading: () => `Downloading ${selected.name}…`,
  loading: () => `Loading ${selected.name}…`,
  ready: '',
  failed: () => 'The model could not be loaded',
  unsupported: 'This browser cannot run the model',
};

const megabytes = bytes => Math.round(bytes / 1e6);

function updateControls() {
  const label = selected?.name ?? 'Models';
  if ($('model-label').textContent !== label) {
    $('model-label').textContent = label;
    fadeIn($('model-label'));
  }
  $('model').disabled = view === 'unsupported';
  $('brand').classList.toggle('invisible', !$('welcome').hidden);
  $('new-chat').disabled = clearing || $('chat').childElementCount === 0;
  $('send').hidden = controller !== null;
  $('stop').hidden = controller === null;
  $('send').disabled = clearing || view !== 'ready' || !input.value.trim();
}

function updateWelcome() {
  $('about').textContent = !selected || selected === BASE
    ? 'CAST is a small English base model with just 100M parameters and no identity, built to be cast into a role through fine-tuning. It runs entirely on your device, in your browser.'
    : `${selected.name}, a character fine-tuned from CAST and quantized to ${selected.quant} (${megabytes(selected.bytes)} MB). It runs entirely on your device, in your browser.`;
  input.placeholder = `Message ${!selected || selected === BASE ? 'CAST' : selected.name}`;
  input.setAttribute('aria-label', input.placeholder);
}

function statusText() {
  const status = VIEWS[view];
  const text = typeof status === 'function' ? status() : status;
  const progress = view === 'downloading' && downloads.get(selected.id);
  return progress?.total
    ? `${text} ${Math.floor((progress.loaded / progress.total) * 100)}% · ${megabytes(progress.loaded)} of ${megabytes(progress.total)} MB`
    : text;
}

function setView(next) {
  view = next;
  const ready = view === 'ready';
  $('composer').classList.toggle('muted', !ready);
  input.disabled = !ready;
  $('status').hidden = ready;
  const status = statusText();
  if ($('status').textContent !== status) {
    $('status').textContent = status;
    fadeIn($('status'));
  }
  $('bar').classList.toggle('active', view === 'loading');
  $('bar').setAttribute('aria-hidden', String(view !== 'loading'));
  updateWelcome();
  renderModels();
  fitInput();
  updateControls();
  if (ready && !touchScreen) input.focus();
}

function showError(message, { retry = false } = {}) {
  $('error-text').textContent = message;
  $('error').hidden = !message;
  $('retry').hidden = !retry;
}

function setProgress(fraction) {
  $('bar').firstElementChild.style.transform = `scaleX(${fraction})`;
  $('bar').setAttribute('aria-valuenow', Math.round(fraction * 100));
}

function resetProgress() {
  $('bar').replaceChildren(document.createElement('div'));
  setProgress(0);
}

// wllama reports no progress while loading: fill up to 90% as an estimate
function fakeProgress() {
  resetProgress();
  const line = $('bar').firstElementChild;
  const fill = line.animate({ transform: ['scaleX(0)', 'scaleX(0.9)'] }, LOAD_FILL);
  return () => {
    fill.commitStyles();
    fill.cancel();
    getComputedStyle(line).transform;
  };
}

function createEngine() {
  const instance = new Wllama(WASM);
  instance.setCompat(COMPAT);
  return instance;
}

const urlOf = model => MODEL_REPO + model.file;

async function findStoredModels() {
  try {
    const found = await manager.getModels();
    stored.clear();
    for (const model of MODELS) {
      const match = found.find(entry => entry.url === urlOf(model));
      if (match) stored.set(model.id, match);
    }
  } catch (error) {
    console.warn(error);
  }
}

async function unloadModel() {
  if (loadedId === null) return;
  controller?.abort();
  await generating;
  await engine.exit().catch(() => {});
  engine = createEngine();
  loadedId = null;
}

async function loadModel(model) {
  setView('loading');
  const stopProgress = fakeProgress();
  try {
    await engine.loadModel(stored.get(model.id), { n_ctx: CONTEXT_SIZE, ctx_shift: true });
    stopProgress();
    setProgress(1);
    loadedId = model.id;
    if (selected === model) setView('ready');
  } catch (error) {
    stopProgress();
    console.error(error);
    await engine.exit().catch(() => {});
    engine = createEngine();
    if (selected !== model) return;
    showError(`Could not load the model: ${error.message}`, { retry: true });
    setView('failed');
  }
}

// brings the engine in line with the selected model, one change at a time
function sync() {
  queue = queue.then(async () => {
    if (view === 'unsupported') return;
    const model = selected;
    if (loadedId !== null && loadedId === model?.id && stored.has(loadedId)) {
      setView('ready');
      return;
    }
    await unloadModel();
    if (!model) setView('none');
    else if (stored.has(model.id)) await loadModel(model);
    else setView(downloads.has(model.id) ? 'downloading' : 'missing');
  }).catch(error => console.error(error));
  return queue;
}

async function download(model) {
  if (stored.has(model.id) || downloads.has(model.id)) return;
  const task = { loaded: 0, total: model.bytes, abort: new AbortController() };
  downloads.set(model.id, task);
  showError('');
  if (selected === model) setView('downloading');
  else renderModels();
  try {
    const result = await manager.getModelOrDownload(
      { url: urlOf(model) },
      {
        signal: task.abort.signal,
        progressCallback: ({ loaded, total }) => {
          task.loaded = loaded;
          task.total = total || model.bytes;
          renderModels();
          if (selected === model && view === 'downloading') $('status').textContent = statusText();
        },
      },
    );
    stored.set(model.id, result);
  } catch (error) {
    if (!task.abort.signal.aborted) {
      console.error(error);
      showError(`Download of ${model.name} failed: ${error.message}`);
    }
  }
  downloads.delete(model.id);
  if (!downloads.size) downloadingAll = false;
  renderModels();
  if (selected === model) sync();
}

async function deleteModel(model) {
  showError('');
  try {
    if (loadedId === model.id) await unloadModel();
    await stored.get(model.id)?.remove();
    stored.delete(model.id);
  } catch (error) {
    console.error(error);
    showError(`Could not delete ${model.name}: ${error.message}`);
  }
  renderModels();
  if (selected === model) sync();
}

function disarmDelete() {
  clearTimeout(armed?.timer);
  armed = null;
  renderModels();
}

function onRowButton(model, event) {
  if (downloads.has(model.id)) {
    downloads.get(model.id).abort.abort();
  } else if (!stored.has(model.id)) {
    download(model);
  } else if (armed?.id !== model.id) {
    disarmDelete();
    armed = { id: model.id, timer: setTimeout(disarmDelete, 2000) };
    renderModels();
  } else if (event.detail <= 1) {
    disarmDelete();
    deleteModel(model);
  }
}

function onAllButton() {
  if (downloadingAll) {
    for (const task of downloads.values()) task.abort.abort();
    return;
  }
  downloadingAll = true;
  MODELS.forEach(download);
  renderModels();
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function createRow(model) {
  const row = element('li', 'model-row');
  const main = element(model ? 'button' : 'div', model ? 'model-pick' : 'model-all');
  if (model) main.type = 'button';
  const bar = element('span', 'model-bar');
  const fill = element('div', '');
  bar.append(fill);
  main.append(
    element('span', 'model-name', model?.name ?? 'Download all'),
    element('span', 'model-quant', model?.quant ?? ''),
    element('span', 'model-size', `${megabytes(model?.bytes ?? TOTAL_BYTES)} MB`),
    bar,
  );
  const button = element('button', 'model-action');
  button.type = 'button';
  const icon = element('span', 'icon');
  icon.setAttribute('aria-hidden', 'true');
  button.append(icon);
  row.append(main, button);
  if (model) {
    main.addEventListener('click', () => select(model));
    button.addEventListener('click', event => onRowButton(model, event));
  } else {
    button.addEventListener('click', onAllButton);
  }
  rows.push({ model, row, main, fill, button, icon });
  return row;
}

function buildModels() {
  for (const list of document.querySelectorAll('.models')) {
    const separator = element('li', 'model-separator');
    separator.setAttribute('role', 'separator');
    list.append(createRow(null), separator, ...MODELS.map(createRow));
  }
}

function renderModels() {
  for (const { model, row, main, fill, button, icon } of rows) {
    const task = model && downloads.get(model.id);
    const busy = model ? Boolean(task) : downloadingAll;
    const saved = model ? stored.has(model.id) : stored.size === MODELS.length;
    const confirming = Boolean(model) && armed?.id === model.id;
    let fraction = 0;
    if (task) {
      fraction = task.loaded / task.total;
    } else if (!model && busy) {
      const done = MODELS.reduce((sum, item) => sum + (stored.has(item.id) ? item.bytes : downloads.get(item.id)?.loaded ?? 0), 0);
      fraction = done / TOTAL_BYTES;
    }
    fill.style.transform = `scaleX(${fraction})`;
    row.classList.toggle('downloading', busy);
    row.classList.toggle('selected', Boolean(model) && model === selected);
    if (model) {
      main.setAttribute('aria-current', String(model === selected));
      main.disabled = !stored.has(model.id);
    }
    let name = busy ? 'stop' : saved && model ? 'delete' : 'download';
    icon.className = `icon icon-${name}`;
    const action = { stop: 'Cancel download', delete: confirming ? 'Confirm delete' : 'Delete', download: 'Download' }[name];
    button.title = `${action} ${model?.name ?? 'all'}`;
    button.setAttribute('aria-label', button.title);
    button.classList.toggle('danger', confirming);
    button.disabled = view === 'checking' || (saved && !model)
      || (name === 'delete' && model === selected && (view === 'loading' || controller !== null));
  }
}

function toggleMenu(open = $('menu').hidden) {
  $('menu').hidden = !open;
  $('model').setAttribute('aria-expanded', String(open));
}

const modelFromUrl = () => new URLSearchParams(location.search).get('model');

function select(model, { push = true } = {}) {
  toggleMenu(false);
  if (model !== selected) {
    selected = model;
    if (push) {
      const url = new URL(location.href);
      if (model) url.searchParams.set('model', model.id);
      else url.searchParams.delete('model');
      window.history.pushState(null, '', url);
    }
    showError('');
    if ($('chat').childElementCount) newChat();
    if (view !== 'checking') setView(!model ? 'none' : loadedId === model.id ? 'ready' : 'loading');
  }
  return view === 'checking' ? queue : sync();
}

function selectFromUrl({ push = false } = {}) {
  const id = modelFromUrl();
  const model = MODELS.find(item => item.id === id) ?? null;
  select(model, { push });
  if (id && !model) showError(`There is no model called “${id}”.`);
}

async function start() {
  showError('');
  setView('checking');
  try {
    engine = createEngine();
  } catch (error) {
    console.error(error);
    showError(`This browser cannot run the model: ${error.message}`);
    setView('unsupported');
    return;
  }
  selectFromUrl();
  await findStoredModels();
  setView(selected ? 'loading' : 'none');
  sync();
}

async function retry() {
  showError('');
  await unloadModel();
  sync();
}

function fitInput() {
  input.style.height = 'auto';
  if (view === 'ready') input.style.height = `${input.scrollHeight}px`;
}

const atBottom = () => scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 48;
const scrollToBottom = () => { scroller.scrollTop = scroller.scrollHeight; };

function addMessage(role, text) {
  const element = document.createElement('div');
  element.className = `msg ${role}`;
  element.textContent = text;
  $('welcome').hidden = true;
  $('chat').append(element);
  return element;
}

function typingIndicator() {
  const dots = document.createElement('span');
  dots.className = 'typing';
  dots.setAttribute('aria-label', 'CAST is writing');
  dots.append(...Array.from({ length: 3 }, () => document.createElement('i')));
  return dots;
}

async function messagesThatFit() {
  let room = CONTEXT_SIZE - 16;
  let first = turns.length;
  while (first > 0) {
    const tokens = await engine.tokenize(turns[first - 1].content);
    room -= tokens.length + TOKENS_PER_MESSAGE;
    if (room < 0) break;
    first -= 1;
  }
  if (turns[first]?.role === 'assistant') first += 1;
  return turns.slice(first);
}

function setSeed(value) {
  seed = value;
  $('seed').value = value;
}

const randomSeed = () => crypto.getRandomValues(new Uint32Array(1))[0] % (MAX_SEED + 1);

function showSettings() {
  for (const id of ['temperature', 'repeat-penalty']) {
    $(`${id}-value`).textContent = Number($(id).value).toFixed(2);
  }
}

function resetSettings() {
  $('temperature').value = DEFAULTS.temperature;
  $('repeat-penalty').value = DEFAULTS.repeatPenalty;
  showSettings();
}

// the page makes room for the panel, so the content above moves up with it
function makeRoom() {
  const open = $('drawer').classList.contains('open');
  scroller.style.marginBottom = open ? `${$('drawer').offsetHeight}px` : '';
}

function toggleSettings(open = !$('drawer').classList.contains('open')) {
  $('drawer').classList.toggle('open', open);
  $('drawer').inert = !open;
  $('settings-toggle').setAttribute('aria-expanded', String(open));
  pinned = atBottom();
  makeRoom();
}

function sendMessage(text) {
  if (controller) return;
  generating = reply(text).catch(error => console.error(error));
}

async function reply(text) {
  const content = text.trim();
  if (!content || view !== 'ready' || controller || clearing) return;

  const current = conversation;
  const abort = new AbortController();
  controller = abort;
  showError('');
  disarmDelete();
  input.value = '';
  fitInput();

  turns.push({ role: 'user', content });
  const sent = addMessage('user', content);
  const bubble = addMessage('assistant', '');
  bubble.append(typingIndicator());
  $('chat').setAttribute('aria-busy', 'true');
  updateControls();
  renderModels();
  scrollToBottom();

  let answer = '';
  let failed = false;
  try {
    const messages = await messagesThatFit();
    if (!messages.length) throw new Error('the message is too long for this model');
    const stream = await engine.createChatCompletion({
      messages,
      stream: true,
      abortSignal: abort.signal,
      temperature: Number($('temperature').value),
      repeat_penalty: Number($('repeat-penalty').value),
      seed,
    });
    for await (const chunk of stream) {
      const piece = chunk.choices[0]?.delta?.content;
      if (!piece || current !== conversation) continue;
      const follow = atBottom();
      answer += piece;
      bubble.textContent = answer;
      if (follow) scrollToBottom();
    }
  } catch (error) {
    if (!abort.signal.aborted) {
      failed = true;
      console.error(error);
      showError(`Error: ${error.message}`);
    }
  }

  controller = null;
  if (current === conversation) {
    $('chat').removeAttribute('aria-busy');
    if (answer) {
      turns.push({ role: 'assistant', content: answer });
    } else {
      turns.pop();
      bubble.remove();
      if (failed) {
        sent.remove();
        $('welcome').hidden = $('chat').childElementCount > 0;
        input.value ||= content;
        fitInput();
      }
    }
  }
  updateControls();
  renderModels();
}

async function newChat() {
  if (clearing) return;
  clearing = true;
  conversation += 1;
  controller?.abort();
  turns.length = 0;
  input.value = '';
  fitInput();
  updateControls();

  const chat = $('chat');
  const fadeOut = chat.animate({ opacity: 0 }, { ...FADE, fill: 'forwards' });
  await fadeOut.finished;
  chat.replaceChildren();
  chat.removeAttribute('aria-busy');
  fadeOut.cancel();
  $('welcome').hidden = false;

  clearing = false;
  if (view === 'ready') {
    showError('');
    if (!touchScreen) input.focus();
  }
  updateControls();
}

$('composer').addEventListener('submit', event => {
  event.preventDefault();
  sendMessage(input.value);
});

input.addEventListener('input', () => {
  fitInput();
  updateControls();
});

input.addEventListener('keydown', event => {
  if (event.key !== 'Enter' || event.shiftKey || event.isComposing || touchScreen) return;
  event.preventDefault();
  sendMessage(input.value);
});

window.addEventListener('resize', fitInput);
window.addEventListener('resize', makeRoom);
// keeps the last message in view while the chat area changes height
scroller.addEventListener('scroll', () => { pinned = atBottom(); });
new ResizeObserver(() => {
  if (pinned && $('chat').childElementCount) scrollToBottom();
}).observe(scroller);

$('stop').addEventListener('click', () => controller?.abort());
document.addEventListener('keydown', event => {
  if (event.key !== 'Escape') return;
  if (!$('menu').hidden) toggleMenu(false);
  else if (controller) controller.abort();
  else toggleSettings(false);
});
document.addEventListener('pointerdown', event => {
  if (!$('menu').contains(event.target) && !$('model').contains(event.target)) toggleMenu(false);
});
$('composer').addEventListener('click', () => {
  if (view === 'none' || view === 'missing') $('model').animate({ opacity: [1, 0.35, 1] }, { duration: 450, iterations: 2 });
});
$('new-chat').addEventListener('click', newChat);
$('model').addEventListener('click', () => toggleMenu());
window.addEventListener('popstate', () => selectFromUrl());
$('retry').addEventListener('click', retry);
$('settings-toggle').addEventListener('click', () => toggleSettings());
$('reset-settings').addEventListener('click', resetSettings);
$('temperature').addEventListener('input', showSettings);
$('repeat-penalty').addEventListener('input', showSettings);
$('seed').addEventListener('input', () => {
  const value = $('seed').valueAsNumber;
  if (!Number.isInteger(value) || value < 0 || value > MAX_SEED) return;
  seed = value;
});
// an empty or invalid seed falls back to the last valid one
$('seed').addEventListener('change', () => setSeed(seed));

buildModels();
setSeed(randomSeed());
showSettings();
start();
