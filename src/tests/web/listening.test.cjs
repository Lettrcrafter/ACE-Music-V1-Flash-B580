// Exercise the shared playback controls without a sound device.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const read = file => fs.readFileSync(path.resolve(__dirname, '../../web', file), 'utf8');

test('muting before playback preserves the last level for both players across reloads', () => {
  const saved = new Map();
  function reload() {
    const fields = new Map();
    const get = id => {
      if (!fields.has(id)) fields.set(id, {
        dataset: {}, setAttribute() {},
        get valueAsNumber() { return Number(this.value); },
      });
      return fields.get(id);
    };
    const levels = {};
    const source = read('app.js');
    const volume = source.slice(source.indexOf('function setupVolume()'), source.indexOf('\nsetupVolume();'));
    vm.runInNewContext(volume + '\nsetupVolume();', {
      $: get,
      stored: key => saved.get(key),
      store: (key, value) => saved.set(key, value),
      document: { addEventListener() {} },
      player: { setVolume(value) { levels.audio = value; } },
      score: { setVolume(value) { levels.score = value; } },
    });
    return { get, levels };
  }
  const first = reload();
  assert.deepEqual(first.levels, { audio: 1, score: 1 });
  const slider = first.get('volume');
  slider.value = 42;
  slider.oninput();
  first.get('volume-mute').onclick();
  const second = reload();
  assert.deepEqual(second.levels, { audio: 0, score: 0 });
  second.get('volume-mute').onclick();
  assert.deepEqual(second.levels, { audio: 0.42, score: 0.42 });
});

test('listener volume multiplies the service gain without changing the recording', async () => {
  const { AudioPlayer } = await import('data:text/javascript;base64,' + Buffer.from(read('player.js')).toString('base64'));
  const player = Object.create(AudioPlayer.prototype);
  player.setVolume(0.25, 0.8);
  const levels = [];
  player.context = { currentTime: 12 };
  player.output = { gain: { setTargetAtTime(level) { levels.push(level); } } };
  player.setVolume(0.5);
  player.setVolume(0);
  player.setVolume(1);
  assert.deepEqual(levels, [0.4, 0, 0.8]);
});

test('buffered playback without AudioWorklet uses the same volume control', async () => {
  // A plain HTTP page has no AudioWorklet. Exercise the actual fallback
  // connection, including audio queued before the first click.
  const levels = [];
  const output = {
    gain: { setTargetAtTime(level) { levels.push(level); } },
    connect() {},
  };
  let connected;
  class AudioContext {
    resume() {}
    createGain() { return output; }
    createAnalyser() { return { frequencyBinCount: 1 }; }
    createBuffer() { return { getChannelData: () => new Float32Array(1) }; }
    createBufferSource() {
      return { connect(node) { connected = node; }, start() {} };
    }
  }
  const source = read('player.js').replace(/^export /gm, '');
  const player = vm.runInNewContext(source + '\nnew AudioPlayer({}, () => {});', {
    AudioContext,
    ResizeObserver: class { observe() {} },
    setInterval() { return 1; },
    clearInterval() {},
    console: { warn() {} },
  });
  player.setVolume(0.25, 0.8);
  player.draw = () => {};
  player.data.push({ kind: 'chunk', start: 0, end: 1, samples: new Float32Array(2) });
  await player.toggle();
  assert.equal(connected, output);
  assert.equal(output.gain.value, 0.2);
  player.setVolume(0);
  assert.deepEqual(levels, [0]);
});

test('prompt source filters compose with search, language and genre, and leave saved prompts alone', () => {
  const source = read('prompts.js');
  const section = source.slice(source.indexOf('function collectionRows()'), source.indexOf('function fill('));
  const base = { language: 'en', family: 'Jazz', caption: 'Bright piano' };
  const page = vm.createContext({
    examples: [{ ...base, collection: 'Flash' }, { ...base, collection: 'YuE2 · WSB' }],
    mine: [{ ...base, name: 'Original' }],
    filters: { source: 'examples', collection: 'YuE2 · WSB', query: 'PIANO', family: 'Jazz', language: 'en' },
  });
  vm.runInContext(section, page);
  assert.deepEqual(page.pool(), [page.examples[1]]);
  page.filters.language = 'fr';
  assert.equal(page.pool().length, 0);
  page.filters.language = '';
  page.filters.source = 'mine';
  assert.deepEqual(page.pool(), page.mine);
});
