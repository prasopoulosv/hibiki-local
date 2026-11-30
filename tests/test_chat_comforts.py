"""Small comforts on the chat page: the conversation survives a refresh
(client/src/conversation.js), and each answer suggests what to ask next
(client/src/suggestions.js: followUps)."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "client" / "src"
QUESTIONS = json.loads((REPO / "service/data/fred_hirasuna/visitor_questions.json").read_text(encoding="utf-8"))["suggestions"]

STORAGE = """
function storage() {
  const data = {};
  return { data, getItem: (k) => (k in data ? data[k] : null), setItem: (k, v) => { data[k] = v; } };
}
const greeting = { sender: 'Fred', message: 'Hello.' };
"""


def run(script):
    code = (f"import * as c from {json.dumps((SRC / 'conversation.js').as_uri())};"
            f"import * as s from {json.dumps((SRC / 'suggestions.js').as_uri())};\n{STORAGE}\n{script}")
    result = subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    return json.loads(result.stdout)


@unittest.skipUnless(shutil.which("node"), "needs Node.js to run the page's code")
class ConversationTests(unittest.TestCase):
    def test_a_new_visit_starts_with_the_greeting(self):
        self.assertEqual(run("console.log(JSON.stringify(c.loadConversation(storage(), 'fred', greeting)))"),
                         {"messages": [{"sender": "Fred", "message": "Hello."}], "pendingVideo": None})

    def test_a_refresh_keeps_the_conversation_and_the_video_being_recorded(self):
        loaded = run("""
          const st = storage();
          const messages = [greeting, { sender: 'User', message: 'Who are you?' },
                            { sender: 'Fred', message: "I'm Fred.", videoJob: 'u1', videoStatus: 'recording' }];
          c.saveConversation(st, 'fred', { messages, pendingVideo: { uuid: 'u1', startedAt: 5 } });
          console.log(JSON.stringify(c.loadConversation(st, 'fred', greeting)));""")
        self.assertEqual(len(loaded["messages"]), 3)
        self.assertEqual(loaded["pendingVideo"], {"uuid": "u1", "startedAt": 5})
        self.assertEqual(loaded["messages"][2]["videoStatus"], "recording")

    def test_a_recording_nobody_is_watching_any_more_isnt_shown_as_recording(self):
        loaded = run("""
          const st = storage();
          c.saveConversation(st, 'fred', { messages: [greeting, { sender: 'Fred', message: 'a', videoJob: 'old', videoStatus: 'recording' }],
                                          pendingVideo: null });
          console.log(JSON.stringify(c.loadConversation(st, 'fred', greeting).messages[1].videoStatus));""")
        self.assertEqual(loaded, "late")

    def test_broken_or_missing_storage_starts_fresh(self):
        loaded = run("""
          const st = storage(); st.setItem('hibiki-chat:fred', '{oops');
          console.log(JSON.stringify([c.loadConversation(st, 'fred', greeting).messages.length,
                                      c.loadConversation(null, 'fred', greeting).messages.length,
                                      c.saveConversation(null, 'fred', { messages: [], pendingVideo: null })]));""")
        self.assertEqual(loaded, [1, 1, False])


@unittest.skipUnless(shutil.which("node"), "needs Node.js to run the page's code")
class FollowUpTests(unittest.TestCase):
    def follow(self, text, asked=()):
        return run(f"console.log(JSON.stringify(s.followUps({json.dumps(text)}, {json.dumps(QUESTIONS)}, {json.dumps(list(asked))})))")

    def test_an_answer_suggests_questions_about_what_it_mentions(self):
        answer = ("During the war, we stayed in Mankato, Minnesota, where we ran the chick-sexing business "
                  "for about six and a half years.")
        found = self.follow(answer, asked=["Where did your family go during the war?"])
        self.assertTrue(1 <= len(found) <= 3, found)
        self.assertTrue(any("Minnesota" in q or "chick" in q for q in found), found)
        self.assertNotIn("Where did your family go during the war?", found)

    def test_questions_already_asked_arent_suggested_again(self):
        found = self.follow("Chick sexing is separating the male and female chicks.",
                            asked=["What exactly is chick sexing?"])
        self.assertNotIn("What exactly is chick sexing?", found)

    def test_nothing_in_common_means_no_suggestions(self):
        self.assertEqual(self.follow("Hi. Yeah, how are you?"), [])


if __name__ == "__main__":
    unittest.main()
