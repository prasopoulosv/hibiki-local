"""The setup page's Saved videos panel: every answer saved with a video, to play or
delete (hibiki/saved_videos.py). It sits outside the runner card, which redraws every
poll, so a video plays through."""

PANEL = r'''<div id="videos-flow" hidden>
<section class="card"><h2 id="videosTitle">Saved videos</h2>
<p class="muted">An answer saved with a video plays straight away for anyone who asks
something similar. Delete one you don't want shown again: the next person who asks gets a
new answer.</p>
<div id="videosMessage" role="status"></div>
<div id="videosList"><p class="muted">Loading&hellip;</p></div></section>
<button id="closeVideos" class="quiet">Back to Hibiki</button>
</div>'''

SCRIPT = r'''<script>
(() => {
const el = id => document.getElementById(id);
const when = seconds => new Date(seconds * 1000).toLocaleString(undefined, {dateStyle: 'medium', timeStyle: 'short'});
const short = text => (text.length > 180 ? text.slice(0, 180).trimEnd() + '…' : text);

// Questions can come from the public (hosted mode): always text through esc(), never markup.
globalThis.videoRows = videos => videos.length ? videos.map(v => `
  <div class="saved-video">
    <div class="saved-video-head">
      <div><b>${esc(v.question || '(no question)')}</b>
        <div class="muted">${esc(short(v.answer || ''))}</div>
        <div class="muted saved-video-when">${esc(when(v.created))}</div></div>
      <div class="saved-video-actions">
        ${v.has_video ? `<button class="quiet" data-play-video="${esc(v.id)}">Play</button>` : '<span class="muted">No video</span>'}
        <button class="quiet danger" data-delete-video="${esc(v.id)}">Delete</button>
      </div>
    </div>
    <div class="saved-video-player" data-player="${esc(v.id)}"></div>
  </div>`).join('') : '<p class="muted">No saved videos yet. An answer is saved here once its video is made.</p>';

globalThis.refreshVideos = async () => {
  try {
    const data = await (await fetch('/api/videos', {cache: 'no-store'})).json();
    el('videosTitle').textContent = `Saved videos for ${data.persona}`;
    el('videosList').innerHTML = videoRows(data.videos || []);
  } catch (e) {
    el('videosList').innerHTML = '<p class="muted">Couldn’t load the saved videos. Try again.</p>';
  }
};

document.addEventListener('click', async event => {
  const t = event.target.closest('button');
  if (!t) return;
  if (t.dataset.playVideo) {
    const box = document.querySelector(`[data-player="${CSS.escape(t.dataset.playVideo)}"]`);
    if (box.firstChild) { box.replaceChildren(); t.textContent = 'Play'; return; }
    const video = document.createElement('video');
    video.controls = true;
    video.autoplay = true;
    video.src = '/api/videos/file?id=' + encodeURIComponent(t.dataset.playVideo);
    box.replaceChildren(video);
    t.textContent = 'Close';
  }
  if (t.dataset.deleteVideo) {
    if (!confirm('Delete this saved answer and its video? The next person who asks gets a new answer.')) return;
    const result = await post('/api/videos/delete', {id: t.dataset.deleteVideo});
    el('videosMessage').className = result.ok ? 'msg ok' : 'msg err';
    el('videosMessage').textContent = result.ok ? 'Deleted.' : (result.error || 'Couldn’t delete it. Try again.');
    await refreshVideos();
  }
});

if (globalThis.location?.hash === '#videos') refreshVideos();
})();
</script>'''
