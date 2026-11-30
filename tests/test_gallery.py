"""The gallery keeps every question asked in this browser tab, with the answer, its
photo and its video (client/src/gallery.js). Kept in the tab's session storage, so a
refresh keeps it, closing the tab clears it, and nothing leaves the browser."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GALLERY = (REPO / "client" / "src" / "gallery.js").as_uri()

# A stand-in for the browser's sessionStorage; tooBig makes larger saves fail, as a full one does.
STORAGE = """
function storage(tooBig = Infinity) {
  const data = {};
  return {
    data,
    getItem: (key) => (key in data ? data[key] : null),
    setItem: (key, value) => {
      if (value.length > tooBig) throw new Error('QuotaExceededError');
      data[key] = value;
    },
  };
}
"""


def run(script):
    code = f"import * as g from {json.dumps(GALLERY)};\n{STORAGE}\n{script}"
    result = subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    return json.loads(result.stdout)


@unittest.skipUnless(shutil.which("node"), "needs Node.js to run the page's code")
class GalleryTests(unittest.TestCase):
    def test_each_answer_becomes_an_entry(self):
        entries = run("""
          const a = g.newEntry({question: 'Who are you?', answer: "I'm Fred.", jobUuid: 'u1'});
          const b = g.newEntry({question: 'Who are you?', answer: "I'm Fred.", jobUuid: 'u1'});
          console.log(JSON.stringify([a, b]));""")
        self.assertEqual(entries[0]["question"], "Who are you?")
        self.assertIsNone(entries[0]["videoUrl"])
        self.assertNotEqual(entries[0]["id"], entries[1]["id"])  # the same question twice is two entries

    def test_a_video_that_arrives_later_fills_in_its_entry(self):
        history = run("""
          let h = [g.newEntry({question: 'one', answer: 'a', jobUuid: 'u1', videoStatus: 'recording'}),
                   g.newEntry({question: 'two', answer: 'b', jobUuid: 'u2', videoStatus: 'recording'})];
          h = g.updateByJob(h, 'u2', {videoUrl: 'http://x/v.mp4', videoStatus: null});
          console.log(JSON.stringify(h));""")
        self.assertEqual([(e["videoUrl"], e["videoStatus"]) for e in history],
                         [(None, "recording"), ("http://x/v.mp4", None)])

    def test_it_survives_a_refresh(self):
        loaded = run("""
          const s = storage();
          g.saveGallery(s, 'fred', [g.newEntry({question: 'one', answer: 'a'})]);
          console.log(JSON.stringify(g.loadGallery(s, 'fred')));""")
        self.assertEqual([e["question"] for e in loaded], ["one"])

    def test_each_persona_has_its_own(self):
        loaded = run("""
          const s = storage();
          g.saveGallery(s, 'fred', [g.newEntry({question: 'one', answer: 'a'})]);
          console.log(JSON.stringify(g.loadGallery(s, 'setsu')));""")
        self.assertEqual(loaded, [])

    def test_when_photos_dont_fit_the_questions_are_still_kept(self):
        loaded = run("""
          const s = storage(2000);
          const photo = {src: 'data:image/jpeg;base64,' + 'x'.repeat(5000), caption: 'Fresno'};
          console.log(JSON.stringify([g.saveGallery(s, 'fred', [g.newEntry({question: 'one', answer: 'a', photo})]),
                                      g.loadGallery(s, 'fred')]));""")
        saved, entries = loaded
        self.assertTrue(saved)
        self.assertEqual([(e["question"], e["photo"]) for e in entries], [("one", None)])

    def test_broken_or_missing_storage_means_an_empty_gallery(self):
        loaded = run("""
          const s = storage();
          s.setItem('hibiki-gallery:fred', '{not json');
          console.log(JSON.stringify([g.loadGallery(s, 'fred'), g.loadGallery(null, 'fred'),
                                      g.saveGallery(null, 'fred', [])]));""")
        self.assertEqual(loaded, [[], [], False])


if __name__ == "__main__":
    unittest.main()
