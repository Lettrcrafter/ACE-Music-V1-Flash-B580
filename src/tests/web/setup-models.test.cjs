// Exercise the desktop picker without invoking a hub, Python or the local service.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const launcher = path.resolve(__dirname, '../../desktop/launcher');
const source = fs.readFileSync(path.join(launcher, 'launcher.js'), 'utf8');
const picker = source.slice(source.indexOf('function stepChoices()'), source.indexOf('async function askOffer()'));

function setup() {
  const fields = new Map();
  const choices = { 'step-lm':'4B', 'step-size':'4B', 'step-variant':'sft', 'step-vae':'official' };
  const weights = { step15:[['4B','xl-sft','official']], yue2:true, step10:true, sheetsage2:true };
  const inspection = {
    ...weights, weights, path:'/models', exists:true, dit:true, decoder:true, drafter:true,
    precisions:[], mlx:['int4'], mlx_bits:4, sheetsage2:false,
  };
  const page = vm.createContext({
    onboarding: { recommended: { runtime: "mlx" } },
    inspection, choices, mlx:()=>true, radio:name=>choices[name], setRadio:()=>{},
    t:key=>key, note:()=>{}, fact:(list,name,status)=>{list.rows[name]=status;},
    $(id) {
      if (!fields.has(id)) fields.set(id, { value:'', replaceChildren(){ this.rows={}; } });
      return fields.get(id);
    },
  });
  vm.runInContext(picker,page);
  page.$('models').value=inspection.path;
  page.$('flash').checked=true;
  return page;
}

test('Setup keeps existing Flash files and expands only the selected recipes', () => {
  const page=setup();
  page.showModels();
  assert.equal(page.$('step-options').hidden,true);
  page.$('step15').checked=true;
  page.$('step10').checked=true;
  page.$('yue2').checked=true;
  page.showModels();
  assert.equal(page.$('step-options').hidden,false);
  assert.equal(page.$('begin').disabled,false);
  assert.equal(page.addonsOnly(),true);
  page.choices['step-vae']='scragvae';
  page.showModels();
  assert.equal(page.$('models-status').rows['ACE-Step 1.5'],'models.missing');
  assert.equal(page.$('begin').disabled,true);
  page.$('step15').checked=false;
  page.$('sheetsage2').checked=true;
  page.showModels();
  assert.equal(page.$('models-status').rows['SheetSage2 + MERT'],'models.runtime');
  assert.equal(page.$('begin').disabled,true);
  page.inspection.sheetsage2=true;
  page.showModels();
  assert.equal(page.$('begin').disabled,false);
  vm.runInContext('offer={remaining_bytes:0,needs_install:false}; showOffer()',page);
  assert.equal(page.$('download-card').hidden,true);
});

test('MLX Setup reuses the scanned width and requests the saved width for empty folders', () => {
  const page = setup();
  page.onboarding.settings = { mlx_bits: 8 };
  page.$('yue2').checked = true;
  for (const bits of [4, 8, 16, null]) {
    page.inspection.mlx_bits = bits;
    page.showModels();
    assert.equal(page.$('begin').disabled, bits === null);
    assert.equal(page.addonsOnly(), bits !== null);
    assert.equal(vm.runInContext('downloadRequest().precision', page),
      bits === 16 ? 'bf16' : bits === 4 ? 'int4' : 'int8');
  }
});

test('both pickers order the models consistently and only Setup offers transcription', () => {
  for (const [file,type] of [['index.html','checkbox'],['../../web/index.html','radio']]) {
    const markup=fs.readFileSync(path.join(launcher,file), 'utf8');
    const tiles=[...markup.matchAll(/<label class="model-tile">([\s\S]+?)<\/label>/g)];
    const names = ['V1 Flash','YuE2','ACE-Step 1.5','ACE-Step 1.0'];
    if (type==='checkbox') names.push('SheetSage2');
    assert.deepEqual(tiles.map(([,tile])=>tile.match(/<bdi>(.*?)<\/bdi>/)[1]),names);
    for (const [,tile] of tiles) {
      assert.ok(tile.includes('type="'+type+'"'));
      const image=tile.match(/<img[^>]+src="\/?([^"]+)"/)[1];
      assert.ok(fs.statSync(path.join(launcher,image)).size>0);
    }
  }
});

test('weight links track each selection and its third-party dependencies', () => {
  const page = setup();
  const visible = () => {
    page.showModels();
    return ['flash','step15','step10','yue2','scrag','sheet'].filter(name=>!page.$(name+'-license').hidden);
  };
  assert.deepEqual(visible(), ['flash']);
  page.$('yue2').checked = true;
  assert.deepEqual(visible(), ['flash','yue2']);
  page.$('step15').checked = true;
  page.$('step10').checked = true;
  assert.deepEqual(visible(), ['flash','step15','step10','yue2']);
  page.choices['step-vae'] = 'scragvae';
  page.$('sheetsage2').checked = true;
  assert.deepEqual(visible(), ['flash','step15','step10','yue2','scrag','sheet']);
  page.$('flash').checked = page.$('yue2').checked = page.$('step15').checked = false;
  assert.deepEqual(visible(), ['step10','sheet']);
  const html = fs.readFileSync(path.join(launcher,'index.html'),'utf8');
  assert.ok(html.indexOf('id="weight-licenses"') > html.indexOf('src="sheetsage.svg"'));
  assert.ok(html.indexOf('id="weight-licenses"') < html.indexOf('id="step-options"'));
  const links = [...html.matchAll(/<a id="\w+-license" href="https:\/\/[^"]+"([^>]+)>/g)];
  assert.equal(links.length,10);
  for (const link of links) assert.match(link[1],/target="_blank" rel="noopener noreferrer"/);
});

test('a late model inspection cannot replace the latest folder or its download plan', async () => {
  const page = setup();
  const pending = [];
  let plans = 0;
  Object.assign(page, {
    clearTimeout, fillPrecisions() {}, showPlan() {},
    invoke: () => new Promise(resolve => pending.push(resolve)),
    askOffer: () => { plans++; },
  });
  const old = page.inspect();
  page.$('models').value = '/new';
  const latest = page.inspect();
  pending[1]({...page.inspection,path:'/new'});
  await latest;
  pending[0]({...page.inspection,path:'/models'});
  await old;
  assert.equal(plans,1);
  assert.equal(page.inspection.path,'/new');
});

test('a download-only package is fetched without becoming a startup choice', () => {
  const page = setup();
  page.onboarding.audio_models = { 'cpp-other-demo': { kind: 'other', download_only: true } };
  page.$('cpp-other-demo').checked = true;
  const request = vm.runInContext('downloadRequest()', page);
  assert.deepEqual([...request.audiocpp], ['cpp-other-demo']);
  assert.deepEqual([...page.playableModels()], ['flash']);
  page.$('flash').checked = false;
  assert.deepEqual([...page.playableModels()], []);
});

test('speech and effects share a download but only the chosen model starts', () => {
  const page = setup();
  page.onboarding.settings = { launch: { model: 'flash', mode: 'manual', lora: '/old' } };
  page.onboarding.audio_pin = 'test-pin';
  page.onboarding.audio_models = { supertonic: { kind: 'tts' }, 'moss-sfx': { kind: 'sfx' } };
  page.$('flash').checked = false;
  page.$('supertonic').checked = true;
  page.$('moss-sfx').checked = true;
  page.$('sheetsage2').checked = true;
  const request = vm.runInContext('downloadRequest()', page);
  assert.equal(request.addons_only, true);
  assert.deepEqual([...request.audiocpp], ['supertonic', 'moss-sfx']);
  assert.deepEqual([...page.playableModels()], ['supertonic', 'moss-sfx']);
  vm.runInContext(source.slice(source.indexOf('function launchChoices()'),
    source.indexOf("document.querySelectorAll('[data-go]")), page);
  page.$('startup-model').value = 'moss-sfx';
  assert.deepEqual({ ...page.launchChoices() }, {
    mode: 'auto', model: 'audiocpp', audiocpp: 'moss-sfx', audiocpp_version: 'test-pin',
  });
  page.$('moss-sfx').checked = false;
  assert.equal(page.launchChoices().audiocpp, 'supertonic');
  page.onboarding.saved_engine = ['supertonic', 'custom1'];
  assert.equal(page.launchChoices().audiocpp_version, 'custom1');
  page.onboarding.saved_engine = ['moss-sfx', 'custom1'];
  assert.equal(page.launchChoices().audiocpp_version, 'test-pin');
});

test('a stalled plan offers retry, then an unpriced package can start a download', async () => {
  const page = setup();
  page.onboarding.audio_models = { kokoro: { kind: 'tts', label: 'Kokoro 82M' } };
  page.$('flash').checked = false;
  page.$('kokoro').checked = true;
  let expire;
  Object.assign(page, {
    setTimeout: callback => { expire = callback; },
    clearTimeout() {},
    invoke: () => new Promise(() => {}),
  });
  vm.runInContext(source.slice(source.indexOf('async function askOffer()'),
    source.indexOf('function showDownloading(')), page);
  const pending = page.askOffer();
  expire();
  await pending;
  assert.equal(page.$('download').textContent, 'retry');
  assert.equal(page.$('download').disabled, false);
  page.invoke = async () => ({
    folders: ['kokoro'], unknown_size: true, needs_install: true, remaining_bytes: 0, bytes: 0,
  });
  vm.runInContext('failure=null', page);
  await page.askOffer();
  assert.equal(page.$('download').disabled, false);
  assert.equal(page.$('download').textContent, 'download.install');
  assert.equal(page.$('download-size').textContent, '');
  assert.equal(page.$('download-text').textContent, 'download.offer');
});

test('Catalog search matches one package, including its language and known download size', () => {
  const page = setup();
  const family = { title:'Qwen3-TTS', languages:['zh-CN','en','ar-MSA','auto','50+ languages'] };
  const variants = [
    ['custom', { ...family, package:'custom_voice_q8' }],
    ['base', { ...family, package:'qwen3_tts_0_6b_base_bf16', size:2 ** 31 }],
  ];
  const ids = (...args) => page.matchingPackages(variants, ...args).map(([id]) => id);
  assert.deepEqual(ids('qwen3_tts_0_6b_base_bf16', '', 0), ['base']);
  assert.deepEqual(ids('qwen3 bf16', 'zh', 4), ['base']);
  assert.deepEqual(ids('', 'ar', 4), ['base']);
  assert.deepEqual(ids('', 'fr', 0), []);
  assert.deepEqual(ids('', 'zh', 1), []);
});
