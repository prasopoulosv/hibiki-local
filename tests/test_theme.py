"""Light and dark mode for the chat page (client/src/theme.js): the visitor's choice,
remembered in their browser, or their system's setting until they choose."""

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
THEME = (REPO / "client" / "src" / "theme.js").as_uri()

BROWSER = """
const root = { dataset: {} };
globalThis.document = { documentElement: root };
const saved = {};
globalThis.localStorage = { getItem: (k) => (k in saved ? saved[k] : null), setItem: (k, v) => { saved[k] = v; } };
let listener = null;
let systemDark = false;
globalThis.matchMedia = () => ({ get matches() { return systemDark; }, addEventListener: (_, f) => { listener = f; } });
"""


def run(script):
    code = f"{BROWSER}\nconst t = await import({json.dumps(THEME)});\n{script}"
    result = subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    return json.loads(result.stdout)


@unittest.skipUnless(shutil.which("node"), "needs Node.js to run the page's code")
class ThemeTests(unittest.TestCase):
    def test_choosing_a_theme_applies_and_remembers_it(self):
        result = run("""
          t.setTheme('dark');
          console.log(JSON.stringify([root.dataset.theme, root.dataset.bsTheme, saved['hibiki-theme'], t.currentTheme()]));""")
        self.assertEqual(result, ["dark", "dark", "dark", "dark"])

    def test_until_a_choice_is_made_the_page_follows_the_system(self):
        result = run("""
          root.dataset.theme = 'light';
          t.followSystem();
          systemDark = true; listener({ matches: true });
          const followed = root.dataset.theme;
          t.setTheme('light');
          systemDark = false; listener({ matches: true });
          console.log(JSON.stringify([followed, root.dataset.theme]));""")
        self.assertEqual(result, ["dark", "light"])  # after choosing, the system no longer decides


class PageTests(unittest.TestCase):
    def test_the_theme_is_set_before_the_page_draws(self):
        # Otherwise a dark-mode visitor sees a white flash on every load.
        page = (REPO / "client" / "index.html").read_text(encoding="utf-8")
        head = page.split("</head>")[0]
        self.assertIn("hibiki-theme", head)
        self.assertIn("prefers-color-scheme: dark", head)
        self.assertLess(head.find("hibiki-theme"), page.find('type="module"'))

    def test_dark_colours_are_defined(self):
        css = (REPO / "client" / "src" / "App.css").read_text(encoding="utf-8")
        dark = re.search(r':root\[data-theme="dark"\]\s*\{([^}]*)\}', css)
        self.assertIsNotNone(dark)
        for token in ("--page-bg", "--surface", "--text", "--text-muted", "--border"):
            self.assertIn(token, dark.group(1))


if __name__ == "__main__":
    unittest.main()
