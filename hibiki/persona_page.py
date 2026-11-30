"""Persona step embedded in the setup page; imported content is rendered as text."""

PANEL = r'''
<style>
#persona-flow section{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:20px;margin-bottom:16px}
#persona-flow label{display:block;margin:12px 0}
#persona-flow input,#persona-flow select{font:inherit;padding:8px;max-width:100%;background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:6px}
#persona-flow input[type=text]{display:block;width:100%}
#persona-flow textarea{min-height:65px}
#persona-flow small{display:block;color:var(--muted)}
#persona-flow #message{white-space:pre-wrap}
#persona-flow .err{color:var(--err)}
#persona-flow .speaker,#persona-flow .persona-row{padding:12px 0;border-bottom:1px solid var(--line)}
#persona-flow .persona-row:last-child{border-bottom:0}
#persona-flow .persona-row>p{font-weight:600;margin-bottom:4px}
#persona-flow progress{width:100%}
#persona-flow table{border-collapse:collapse;width:100%;margin:8px 0 12px;font-size:14px}
#persona-flow th,#persona-flow td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}
#persona-flow blockquote{margin:8px 0;padding-left:10px;border-left:3px solid var(--line)}
</style>
<div id="persona-flow" hidden>
<section id="personaChoice"><h2>Choose a persona</h2>
<p>Use an existing persona below, or create one from transcripts. No configuration files to edit.</p>
<div id="personas"></div>
<button id="addPersona" class="quiet">Create a new persona</button>
</section>
<section id="personaIntake" hidden><h2>Create a persona</h2>
<label>Person's name<input id="name" type="text" maxlength="160"></label>
<label>Transcript folder on this computer<input id="folder" type="text" placeholder="Path to a folder containing .txt files"></label>
<label>Or choose a ZIP of transcripts<input id="archive" type="file" accept=".zip"></label>
<small>UTF-8 .txt files, up to 24 MB uncompressed. Existing sources.json citations are imported automatically.</small>
<button id="preview">Read transcripts</button>
<div id="review" hidden>
<label>Language<select id="language"><option value="en">English</option><option value="el">Greek</option></select></label>
<label>Voice model<select id="newVoice"><option value="none">Text only</option></select></label>
<div id="newVoiceInfo" class="muted voice-info"></div>
<small>Nothing downloads while you choose. The voice is heard only in talking video, so its model downloads when you turn video on for this persona (an NVIDIA GPU and the persona's reference media are needed).</small>
<h3>Who is speaking?</h3><div id="speakers"></div>
<label id="singleWrap" hidden><input id="single" type="checkbox"> These transcripts contain only this person's words.</label>
<h3>Source credits</h3><div id="credits"></div>
<label>Source or rights note (optional)<textarea id="rights" rows="2"></textarea></label>
<label><input id="paid" type="checkbox"> Build the prompt and draft questions using my OpenAI key (billed usage).</label>
<small>Greek uses a multilingual index. For Greek speech choose OmniVoice; IndexTTS-2 does not support Greek. English style scores are not available for Greek.</small>
<button id="build">Build persona</button>
</div></section>
<p id="message" role="status"></p>
<section id="personaProgress" hidden><h2>Build progress</h2><p id="stage">No build running.</p><progress id="bar" max="5" value="0"></progress><details><summary>Details</summary><pre id="personaLog"></pre></details></section>
<section id="questionReview" hidden><h2>Review evaluation questions</h2><p>Check that each question is answerable from its quoted evidence. Correct the question or leave it unreviewed.</p><div id="questionRows"></div><button id="saveQuestions">Save review</button></section>
<section id="reportView" hidden><h2>Evaluation report</h2><p id="reportStatus" class="muted"></p><table id="reportSummary"></table><div id="reportItems"></div><button id="closeReport" class="quiet">Close report</button></section>
</div>'''

SCRIPT = r'''<script>
(() => {
const byId = id => document.getElementById(id);
const token = document.querySelector('meta[name=hibiki-token]').content;
let preview = null, lastRows = '', busy = false, reviewPersona = null, pendingLaunch = null;
byId('addPersona').onclick = () => { byId('personaIntake').hidden = false; byId('name').focus(); };
byId('closeReport').onclick = () => { byId('reportView').hidden = true; };
window.refreshPersonas = poll;
async function voiceChoices() {
  const data = await api('/api/voice-models?language=' + encodeURIComponent(byId('language').value));
  fillVoiceChoices(byId('newVoice'),byId('newVoiceInfo'),data.models,byId('newVoice').value);
}
byId('language').onchange = () => voiceChoices().catch(fail);
async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {method:'POST',headers:{'Content-Type':'application/json','X-Hibiki-Token':token},body:JSON.stringify(body)});
  const data = await res.json();
  if (!res.ok || data.ok === false) throw Error(data.error || 'The operation could not start.');
  return data;
}
// Progress and confirmations in the normal colour; only problems in red.
function message(text, isError = false) { byId('message').textContent = text; byId('message').classList.toggle('err', isError); }
function fail(e) { message(e.message, true); }
function button(label, action, parent) {
  const b = document.createElement('button'); b.textContent = label;
  b.onclick = async () => { b.disabled = true; try { await action(); await poll(); } catch(e) { fail(e); } finally { b.disabled = false; } };
  parent.append(b); return b;
}
// Media goes up as the file itself, written to disk as it arrives (up to 500 MB).
async function upload(persona, kind, file) {
  if (!file) return;
  if (file.size > 500 * 1024 * 1024) throw Error('Choose a file smaller than 500 MB.');
  message('Uploading ' + file.name + '…');
  const query = new URLSearchParams({persona, kind});
  let res;
  try {
    res = await fetch('/api/personas/asset-upload?' + query, {method:'POST', body:file,
      headers:{'Content-Type':'application/octet-stream','X-Hibiki-Token':token}});
  } catch (e) { throw Error('The upload was cut off. Try again.'); }
  const data = await res.json().catch(() => ({}));
  if (!res.ok || data.ok === false) throw Error(data.error || 'The file could not be saved.');
}
function base64(file) {
  if (file.size > 24 * 1024 * 1024) throw Error('Choose a file smaller than 24 MB.');
  return new Promise((resolve,reject) => { const reader = new FileReader(); reader.onerror = reject; reader.onload = () => resolve(reader.result.split(',')[1]); reader.readAsDataURL(file); });
}
byId('preview').onclick = async () => {
  byId('preview').disabled = true; message('Reading transcripts…');
  try {
    const file = byId('archive').files[0];
    preview = await api('/api/personas/preview', {name:byId('name').value,folder:file ? '' : byId('folder').value,archive:file ? await base64(file) : ''});
    byId('review').hidden = false; byId('language').value = preview.language;
    await voiceChoices();
    byId('speakers').replaceChildren(); byId('credits').replaceChildren();
    for (const entry of preview.speakers) {
      const row = document.createElement('div'); row.className = 'speaker';
      const label = document.createElement('label'); label.textContent = entry.label + ' (' + entry.count + ' passages) ';
      const select = document.createElement('select'); select.dataset.label = entry.label;
      for (const [value,text] of [['persona','This person'],['interviewer','Interviewer'],['other','Other speaker'],['unknown','Unknown']]) {
        const option = document.createElement('option'); option.value = value; option.textContent = text; select.append(option);
      }
      select.value = entry.role; label.append(select); row.append(label);
      const sample = document.createElement('small'); sample.textContent = entry.sample; row.append(sample); byId('speakers').append(row);
    }
    byId('singleWrap').hidden = preview.speakers.length !== 0;
    for (const source of preview.sources) {
      const label = document.createElement('label'); label.textContent = source.original;
      const input = document.createElement('input'); input.type = 'text'; input.value = source.source; input.dataset.file = source.file;
      label.append(input); byId('credits').append(label);
    }
    message('Review the detected speakers and source credits, then build.');
  } catch(e) { fail(e); } finally { byId('preview').disabled = false; }
};
byId('build').onclick = async () => {
  if (!preview) return;
  if (!byId('paid').checked) return message('Confirm the billed model work before building.', true);
  byId('build').disabled = true;
  try {
    const roles = Object.fromEntries([...byId('speakers').querySelectorAll('select')].map(el => [el.dataset.label,el.value]));
    const credits = Object.fromEntries([...byId('credits').querySelectorAll('input')].map(el => [el.dataset.file,el.value]));
    const result = await api('/api/personas/create',{token:preview.token,roles,credits,language:byId('language').value,tts:byId('newVoice').value,single_speaker:byId('single').checked,rights_note:byId('rights').value,paid:true});
    pendingLaunch = result.persona;
    message('Build started. Chat will open automatically when ready.'); await poll();
  } catch(e) { fail(e); } finally { byId('build').disabled = false; }
};
async function reviewQuestions(persona) {
  const draft = await api('/api/personas/questions?persona=' + encodeURIComponent(persona));
  reviewPersona = persona; byId('questionReview').hidden = false; byId('questionRows').replaceChildren();
  for (const item of draft.items) {
    const row = document.createElement('div'); row.dataset.id = item.id;
    const question = document.createElement('textarea'); question.value = item.question; question.rows = 2; row.append(question);
    const evidence = document.createElement('blockquote'); evidence.textContent = item.evidence.quote; row.append(evidence);
    const source = document.createElement('small'); source.textContent = item.evidence.source; row.append(source);
    const label = document.createElement('label'); const check = document.createElement('input'); check.type = 'checkbox'; check.checked = item.reviewed;
    label.append(check,document.createTextNode(' I checked this question against the evidence.')); row.append(label); byId('questionRows').append(row);
  }
  byId('questionReview').scrollIntoView({behavior:'smooth'});
}
byId('saveQuestions').onclick = async () => {
  try {
    const items = [...byId('questionRows').children].map(row => ({id:row.dataset.id,question:row.querySelector('textarea').value,reviewed:row.querySelector('input').checked}));
    await api('/api/personas/review',{persona:reviewPersona,items}); message('Evaluation review saved.');
  } catch(e) { fail(e); }
};
// Mean judge scores for each prompt, over the questions that have been judged.
globalThis.summarizeReport = report => ['active','baseline'].map(variant => {
  const judged = (report.items || []).map(item => item.answers?.[variant]?.judge).filter(Boolean);
  const mean = key => judged.length ? judged.reduce((sum, judge) => sum + Number(judge[key] || 0), 0) / judged.length : null;
  return {variant, groundedness: mean('groundedness'), relevance: mean('relevance'), count: judged.length};
});
const PROMPTS = {active: 'Persona prompt', baseline: 'Baseline prompt'};
const percent = value => value === null || value === undefined ? '–' : Math.round(Number(value) * 100) + '%';
async function showReport(persona) {
  const report = await api('/api/personas/report?persona=' + encodeURIComponent(persona));
  byId('reportStatus').textContent = (report.complete ? '' : 'Unfinished: run the evaluation again to continue. ') +
    (report.status === 'development_report_reviewed_questions' ? 'The questions were reviewed.'
      : 'The questions were not reviewed, so these scores are for development only.');
  const table = byId('reportSummary'); table.replaceChildren();
  const head = table.insertRow();
  for (const text of ['Prompt', 'Grounded', 'Relevant', 'Answers judged']) { const th = document.createElement('th'); th.textContent = text; head.append(th); }
  for (const row of summarizeReport(report)) {
    const line = table.insertRow();
    for (const text of [PROMPTS[row.variant], percent(row.groundedness), percent(row.relevance), String(row.count)]) line.insertCell().textContent = text;
  }
  const items = byId('reportItems'); items.replaceChildren();
  for (const item of report.items || []) {
    const details = document.createElement('details');
    const summary = document.createElement('summary'); summary.textContent = item.question; details.append(summary);
    for (const variant of ['active','baseline']) {
      const answer = item.answers?.[variant]; if (!answer) continue;
      const title = document.createElement('p'); title.textContent = PROMPTS[variant]; title.style.fontWeight = '600'; details.append(title);
      const text = document.createElement('blockquote'); text.textContent = answer.answer; details.append(text);
      const scores = document.createElement('small'); const judge = answer.judge || {};
      scores.textContent = 'Grounded ' + percent(judge.groundedness) + ' · Relevant ' + percent(judge.relevance) + (judge.explanation ? ' · ' + judge.explanation : '');
      details.append(scores);
    }
    items.append(details);
  }
  byId('reportView').hidden = false;
  byId('reportView').scrollIntoView({behavior:'smooth'});
}
async function poll() {
  if (busy) return; busy = true;
  try {
    const data = await api('/api/personas');
    const progress = data.build.progress;
    const running = !!(progress && progress.running);
    byId('personaChoice').hidden = running;
    if (running) byId('personaIntake').hidden = true;
    byId('personaProgress').hidden = !progress;
    if (!data.personas.length && !running) byId('personaIntake').hidden = false;
    if (progress) {
      byId('stage').textContent = progress.failed ? progress.failed.message : progress.finished ? 'Complete. See the persona below for chat and evaluation.' : progress.title || 'Working…';
      byId('stage').classList.toggle('err', !!progress.failed);
      byId('bar').value = progress.finished ? 5 : progress.index;
      byId('personaLog').textContent = progress.lines.join('\n');
      if (pendingLaunch && !running && data.active === pendingLaunch && data.personas.some(p => p.id === pendingLaunch && p.ready)) {
        pendingLaunch = null; personaOpen = false;
        if (!progress.failed) message('');
        await window.refreshSetup();
      }
    }
    const signature = JSON.stringify([data.personas,data.active,data.voice_models,data.video]);
    if (signature !== lastRows) {
      lastRows = signature; byId('personas').replaceChildren();
      for (const persona of data.personas) {
        const row = document.createElement('div'); row.className = 'persona-row';
        const p = document.createElement('p');
        p.textContent = [persona.name, languageName(persona.language), persona.id === data.active ? 'Selected' : '',
                         persona.ready ? 'Text ready' : 'Build incomplete'].filter(Boolean).join(' · ');
        row.append(p);
        if (persona.ready) {
          const modelSelect = document.createElement('select');
          const label = document.createElement('label'); label.textContent = 'Voice model '; label.append(modelSelect); row.append(label);
          const info = document.createElement('div'); info.className = 'muted voice-info'; row.append(info);
          // Talking video is chosen per persona, next to the voice it speaks with.
          const videoBox = document.createElement('input'); videoBox.type = 'checkbox';
          const videoLabel = document.createElement('label'); videoLabel.append(videoBox, document.createTextNode(' Talking video')); row.append(videoLabel);
          const videoHelp = document.createElement('small'); row.append(videoHelp);
          fillVoiceChoices(modelSelect,info,data.voice_models[persona.language],persona.tts,
                           model => showVideoSwitch(videoBox,videoHelp,persona.video_blockers,model,videoBox.checked));
          showVideoSwitch(videoBox,videoHelp,persona.video_blockers,modelSelect.value,persona.id === data.active && data.video);
          button('Use this persona', async () => {
            await api('/api/personas/select',{persona:persona.id,tts:modelSelect.value,video:videoBox.checked});
            personaOpen = false; message(''); await window.refreshSetup();
          }, row);
        }
        if (persona.managed && persona.needs_build) button('Retry remaining setup', async () => {
          if (!confirm('Resume this build? Remaining model steps use your billed OpenAI key.')) return;
          const result = await api('/api/personas/build',{persona:persona.id,paid:true}); pendingLaunch = result.persona;
        }, row);
        if (persona.managed && persona.ready) {
          const details = document.createElement('details');
          const summary = document.createElement('summary'); summary.textContent = 'Optional media and evaluation'; details.append(summary);
          const help = document.createElement('small'); help.textContent = 'Text chat needs no media. Talking video needs all three voice/video files (up to 500 MB each), a voice model and an NVIDIA GPU. Choose Use this persona again after adding them.'; details.append(help);
          for (const [kind,label,accept] of [['portrait','Portrait (JPEG)','.jpg,.jpeg'],['voice','Voice reference (WAV)','.wav'],['reference','Talking reference (MP4)','.mp4'],['listening','Listening loop (MP4)','.mp4']]) {
            const input = document.createElement('input'); input.type = 'file'; input.accept = accept;
            const field = document.createElement('label'); field.textContent = label; field.append(input); details.append(field);
            input.onchange = async () => { try { await upload(persona.id, kind, input.files[0]); message('Saved. Choose Use this persona again to apply it.'); } catch(e) { fail(e); } };
          }
          button('Review questions', () => reviewQuestions(persona.id), details);
          button('Run evaluation', async () => {
            if (!confirm('Evaluate both prompts and judge answers using your billed OpenAI key? Questions are unreviewed drafts; scores are for development.')) return;
            await api('/api/personas/evaluate',{persona:persona.id,paid:true});
          }, details);
          button('Latest report', () => showReport(persona.id), details);
          row.append(details);
        }
        byId('personas').append(row);
      }
    }
  } catch(e) { fail(e); } finally { busy = false; }
}
setInterval(() => { if (!byId('persona-flow').hidden) poll(); },2000);
})();
</script>'''
