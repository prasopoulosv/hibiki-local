"""Persistent settings panel and shared, safe voice capability rendering."""

PANEL = r'''<div id="settings-flow" hidden>
<section class="card"><h2>Settings</h2><p id="settingsPersona"></p>
<label>Voice model <select id="settingsVoice"></select></label>
<div id="settingsVoiceInfo" class="muted voice-info"></div>
<p class="muted">The voice is heard only in talking video, so a voice model downloads when video is on. Changing choices keeps models that were already downloaded.</p>
<label><input type="checkbox" id="settingsVideo"> Talking video</label>
<p class="muted" id="settingsVideoHelp"></p>
<button id="saveSettings">Apply settings</button>
<button class="quiet" data-personas="1">Change persona or video settings</button>
<div id="settingsMessage" role="status"></div></section>
<section class="card"><h2>API key</h2><p id="settingsKeyStatus" class="muted"></p>
<label class="muted" for="settingsProvider">Key for</label>
<select id="settingsProvider"></select>
<input type="password" id="settingsKey" placeholder="Paste a replacement key" autocomplete="off">
<button id="settingsSaveKey">Check and save key</button>
<p class="muted">Checking sends one small request to the provider (for OpenAI, a fraction of a cent). The key is kept on this computer only. Building a new persona and checking hosted videos still need an OpenAI key.</p>
<div id="settingsKeyMessage" role="status"></div></section>
<button id="closeSettings" class="quiet">Back to Hibiki</button>
</div>'''

SCRIPT = r'''<script>
(() => {
const el = id => document.getElementById(id);
let current = null, busy = false, signature = '';
globalThis.languageName = code => ({en: 'English', el: 'Greek', zh: 'Chinese'}[code] || code);
// The backend sends, for every voice model, why video can't be on with it ("" if it can).
// Both the persona list and Settings use this, so neither offers a choice that would be refused.
globalThis.videoSwitch = (reasons, model, wanted) => {
  const reason = (reasons && reasons[model]) || '';
  return {disabled: Boolean(reason), checked: !reason && Boolean(wanted), reason};
};
globalThis.showVideoSwitch = (box, help, reasons, model, wanted) => {
  const state = videoSwitch(reasons, model, wanted);
  box.disabled = state.disabled; box.checked = state.checked;
  help.textContent = state.reason || 'Answers come as a talking video in this voice. The first time, about 26 GB of video models download.';
};
globalThis.fillVoiceChoices = (select, info, models, chosen, onChange) => {
  select.replaceChildren();
  for (const model of models) {
    const option = document.createElement('option'); option.value = model.id;
    option.textContent = model.name + ' — ' + model.language_support + (model.compatible ? '' : ' (unavailable)');
    option.disabled = !model.compatible; select.append(option);
  }
  select.value = models.some(m => m.id === chosen && m.compatible) ? chosen : 'none';
  const describe = () => {
    info.replaceChildren();
    const model = models.find(m => m.id === select.value);
    if (!model) return;
    for (const text of [model.features, model.hardware, 'License: ' + model.license,
                        model.id === 'none' ? 'No model download.' : model.installed ? 'Already installed on this computer.' : 'Not installed. Downloads when talking video is turned on.']) {
      const p = document.createElement('p'); p.textContent = text; info.append(p);
    }
    if (model.source) {
      const link = document.createElement('a'); link.href = model.source; link.textContent = 'Official model documentation';
      link.target = '_blank'; link.rel = 'noopener'; info.append(link);
    }
  };
  select.onchange = () => { describe(); if (onChange) onChange(select.value); };
  describe();
};
function say(id, text, ok) {
  el(id).textContent = text || '';
  el(id).className = text ? 'msg ' + (ok ? 'ok' : 'err') : '';
}
async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} : {method:'POST',headers:{'Content-Type':'application/json','X-Hibiki-Token':TOKEN},body:JSON.stringify(body)});
  const data = await response.json();
  if (!response.ok || data.ok === false) throw Error(data.error || data.message || 'Could not apply settings.');
  return data;
}
const showVideo = (model, wanted) => showVideoSwitch(el('settingsVideo'), el('settingsVideoHelp'), current.video_blockers, model, wanted);
globalThis.refreshSettings = async () => {
  if (busy) return; busy = true;
  try {
    const data = await api('/api/settings'); current = data;
    const next = JSON.stringify([data.persona,data.tts,data.models,data.video,data.video_blockers]);
    if (next !== signature) {
      signature = next;
      el('settingsPersona').textContent = data.name + ' · ' + languageName(data.language);
      fillVoiceChoices(el('settingsVoice'),el('settingsVoiceInfo'),data.models,data.tts,
                       model => showVideo(model, el('settingsVideo').checked));
      showVideo(el('settingsVoice').value, data.video);
    }
    const blocked = !snap || ['checking','install','installing','persona_build','stopping'].includes(snap.phase);
    el('saveSettings').disabled = blocked;
    const providers = snap?.key?.providers || [];
    const select = el('settingsProvider');
    if (!select.options.length) {
      for (const provider of providers) {
        const option = document.createElement('option');
        option.value = provider.id;
        option.textContent = provider.name;
        select.append(option);
      }
    }
    const saved = providers.filter(p => p.masked).map(p => p.name + ' ' + p.masked);
    el('settingsKeyStatus').textContent = saved.length
      ? 'Saved: ' + saved.join(', ') + '. Answers are written by ' + snap.key.answering + '.'
      : 'No key saved.';
  } catch (e) { say('settingsMessage', e.message, false); }
  finally { busy = false; }
};
el('saveSettings').onclick = async () => {
  if (!current) return;
  el('saveSettings').disabled = true;
  try {
    await api('/api/personas/settings',{persona:current.persona,tts:el('settingsVoice').value,video:el('settingsVideo').checked});
    settingsOpen = false; personaOpen = false; signature = ''; say('settingsMessage', '');
    await refreshSetup();
  } catch(e) { say('settingsMessage', e.message, false); }
  finally { el('saveSettings').disabled = false; }
};
el('settingsSaveKey').onclick = async () => {
  el('settingsSaveKey').disabled = true;
  try {
    const result = await api('/api/key',{key:el('settingsKey').value, provider:el('settingsProvider').value});
    el('settingsKey').value = ''; say('settingsKeyMessage', result.message, true);
    await refreshSetup();
  } catch(e) { say('settingsKeyMessage', e.message, false); }
  finally { el('settingsSaveKey').disabled = false; }
};
})();
</script>'''
