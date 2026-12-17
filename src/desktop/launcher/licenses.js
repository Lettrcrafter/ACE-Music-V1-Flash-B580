// Both pages use the same family anchors. Never accept links from a recipe.
const modelLicenses = (() => {
  const catalog = 'https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/catalog/models.md';
  const engine = 'https://github.com/0xShug0/audio.cpp/blob/97ec89001d49c9b51e4f15d659e5175195c04af7/LICENSE';
  const native = {
    flash: 'ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE',
    yue2: 'm-a-p/YuE2-3B',
    'ace-step-1.5': 'ACE-Music/Ace-Step1.5',
    'ace-step-1.0': 'ACE-Music/ACE-Step-v1-3.5B',
  };

  function link(label, url) {
    const node = document.createElement('a');
    node.textContent = label;
    node.href = url;
    node.target = '_blank';
    node.rel = 'noopener noreferrer';
    return node;
  }

  function audio(cards) {
    const links = [link('audio.cpp · Apache-2.0', engine)];
    const seen = new Set();
    for (const { family, title } of cards) {
      if (seen.has(family)) continue;
      seen.add(family);
      const anchor = /^[a-z0-9_]+$/.test(family || '') ? '#' + family : '';
      links.push(link(title || family || 'GGUF', catalog + anchor));
      if (family === 'kokoro_tts') {
        links.push(link('eSpeak NG', 'https://github.com/espeak-ng/espeak-ng/blob/master/COPYING'));
      }
    }
    return links;
  }

  function running(info, title) {
    if (info.model === 'audiocpp') return audio([{ family: info.family, title }]);
    const repo = native[info.model || 'flash'];
    const links = [link(title, repo ? 'https://huggingface.co/' + repo : catalog)];
    if (info.model === 'yue2') links.push(link('VAE', 'https://huggingface.co/m-a-p/YuE2-Vae'));
    if (info.step_vae === 'scragvae') links.push(link('ScragVAE', 'https://huggingface.co/scragnog/Ace-Step-1.5-ScragVAE'));
    return links;
  }
  return { audio, running };
})();
