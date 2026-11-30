"""Tests for the leak scan. Forbidden strings are built at runtime so this file never trips the scan."""

import gzip
import hashlib
import io
import subprocess
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path

import leak_scan

KEY = "sk-" + "A1b2C3d4E5f6G7h8I9j0K1l2"
NAME = "Sab" + "uro"
HOME = "/ho" + "me/alice/project"
WIN_HOME = "C:" + "\\\\Users\\\\alice"  # as it appears inside JSON


class TreeCase(unittest.TestCase):
    """A temp folder to write files into and scan."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rel, content):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, str):
            content = content.encode()
        path.write_bytes(content)
        return path

    def rules(self, allowed=frozenset()):
        return sorted((f.path, f.rule) for f in leak_scan.scan(self.root, allowed=set(allowed)))


class ScanTests(TreeCase):
    def test_clean_tree_has_no_findings(self):
        self.write("README.md", "Talk to Fred.\n")
        self.write("service/config.yaml", "api_key: null\n")
        self.assertEqual(self.rules(), [])

    def test_finds_an_openai_key(self):
        self.write("config.yaml", f"api_key: {KEY}\n")
        self.assertEqual(self.rules(), [("config.yaml", "api-key")])

    def test_finds_the_name_inside_a_binary_in_any_case(self):
        self.write("video.mp4", b"\x00\x00\x00\x18ftypmp42\x00" + NAME.upper().encode() + b"\xff\x00")
        self.assertEqual(self.rules(), [("video.mp4", "withdrawn-persona")])

    def test_finds_linux_and_windows_home_paths(self):
        self.write("a.json", f'{{"path": "{HOME}/x.json"}}')
        self.write("b.json", f'{{"path": "{WIN_HOME}\\\\x.json"}}')
        self.assertEqual(self.rules(), [("a.json", "home-path"), ("b.json", "home-path")])

    def test_flags_env_files_but_not_the_example(self):
        self.write("client/.env", "VITE_X=1\n")
        self.write("client/.env.example", "VITE_X=1\n")
        self.assertEqual(self.rules(), [("client/.env", "env-file")])

    def test_flags_files_over_ten_megabytes(self):
        self.write("big.bin", b"0" * (leak_scan.MAX_BYTES + 1))
        self.write("ok.bin", b"0" * leak_scan.MAX_BYTES)
        self.assertEqual(self.rules(), [("big.bin", "large-file")])

    def test_allow_list_matches_exact_path_and_rule_only(self):
        self.write("a.txt", NAME)
        self.write("b.txt", NAME)
        self.assertEqual(self.rules(allowed={("a.txt", "withdrawn-persona")}), [("b.txt", "withdrawn-persona")])

    def test_outside_git_skips_venv_node_modules_and_git(self):
        self.write(".venv/lib/x.py", KEY)
        self.write("client/node_modules/x.js", KEY)
        self.write(".git/config", KEY)
        self.assertEqual(self.rules(), [])

    def test_inside_git_scans_tracked_and_untracked_but_not_ignored(self):
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        self.write(".gitignore", "ignored.txt\n")
        self.write("ignored.txt", KEY)
        self.write("new.txt", KEY)
        self.assertEqual(self.rules(), [("new.txt", "api-key")])

    def test_key_detail_is_redacted(self):
        self.write("config.yaml", KEY)
        [finding] = leak_scan.scan(self.root, allowed=set())
        self.assertNotIn(KEY, finding.detail)
        self.assertTrue(finding.detail.startswith("sk-A1b"))

    def test_allow_file_lines_are_parsed(self):
        allow = self.write("allow.txt", "# why\nsome dir/a.txt  withdrawn-persona  # vendored\n\n")
        self.assertEqual(leak_scan.load_allowed(allow), {("some dir/a.txt", "withdrawn-persona")})

    def test_main_exit_codes(self):
        self.write("clean.txt", "fine")
        self.assertEqual(leak_scan.main([str(self.root)]), 0)
        self.write("bad.txt", KEY)
        self.assertEqual(leak_scan.main([str(self.root)]), 1)


class WiderCoverageTests(TreeCase):
    """What the first version missed (final review, 2026-10-04)."""

    def one(self, rel, content):
        self.write(rel, content)
        return self.rules()

    def test_more_key_shapes(self):
        for name, key in [
            ("hf.txt", "hf_" + "a" * 34),
            ("ghp.txt", "ghp_" + "b" * 36),
            ("aws.txt", "AKIA" + "C" * 16),
            ("proj.txt", "sk-proj-" + "d" * 24),
            ("pat.txt", "github_pat_" + "e" * 30),
            ("google.txt", "AIza" + "f" * 35),
            ("google-auth.txt", "AQ." + "g" * 40),
            ("pem.txt", "-----BEGIN RSA " + "PRIVATE KEY-----"),
        ]:
            self.write(name, key)
        self.assertEqual({rule for _, rule in self.rules()}, {"api-key"})
        self.assertEqual(len(self.rules()), 8)

    def test_name_in_the_file_path(self):
        self.assertEqual(self.one(f"driving_samples/{NAME.lower()}_x/clip.mp4", b"\x00\x01"),
                         [(f"driving_samples/{NAME.lower()}_x/clip.mp4", "withdrawn-persona")])

    def test_name_with_a_macron(self):
        self.assertEqual(self.one("a.txt", ("Sab" + "ur\u014d").encode()), [("a.txt", "withdrawn-persona")])

    def test_name_in_utf16(self):
        self.write("le.wav", b"RIFF" + NAME.encode("utf-16-le"))
        self.write("be.bin", NAME.upper().encode("utf-16-be"))
        self.assertEqual(self.rules(), [("be.bin", "withdrawn-persona"), ("le.wav", "withdrawn-persona")])

    def test_name_inside_zip_gzip_and_pdf_streams(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("word/document.xml", "<w:t>" + NAME + "</w:t>")
        self.write("doc.docx", buf.getvalue())
        self.write("notes.gz", gzip.compress(NAME.encode()))
        stream = zlib.compress(("BT (" + NAME + ") Tj ET").encode())
        self.write("paper.pdf", b"%PDF-1.4\n1 0 obj<</Filter/FlateDecode>>stream\n" + stream + b"\nendstream\nendobj")
        self.assertEqual(self.rules(), [("doc.docx", "withdrawn-persona"), ("notes.gz", "withdrawn-persona"),
                                        ("paper.pdf", "withdrawn-persona")])

    def test_more_home_path_shapes(self):
        self.write("a.json", '"C:/' + 'Users/alice/x"')
        self.write("b.json", '"/' + 'Users/alice/x"')
        self.write("c.txt", "/mnt/c/" + "Users/alice")
        self.write("d.txt", "cd " + HOME.rsplit("/", 1)[0])
        self.assertEqual({rule for _, rule in self.rules()}, {"home-path"})
        self.assertEqual(len(self.rules()), 4)

    def test_named_env_files(self):
        self.write("prod.env", "X=1")
        self.write("client/.env.local", "X=1")
        self.assertEqual(self.rules(), [("client/.env.local", "env-file"), ("prod.env", "env-file")])

    def test_withdrawn_blob_hash(self):
        data = b"an innocently named clip"
        sha = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        self.write("generation/clip.mp4", data)
        found = leak_scan.scan(self.root, allowed=set(), withdrawn={sha})
        self.assertEqual([(f.path, f.rule) for f in found], [("generation/clip.mp4", "withdrawn-persona")])


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        git = lambda *a: subprocess.run(["git", *a], cwd=self.root, check=True, capture_output=True)  # noqa: E731
        git("init", "-q")
        git("config", "user.email", "t@example.com")
        git("config", "user.name", "t")
        (self.root / "config.yaml").write_text("api_key: " + KEY)
        git("add", "-A")
        git("commit", "-qm", "oops")
        (self.root / "config.yaml").write_text("api_key: null")
        git("commit", "-qam", "remove it")

    def tearDown(self):
        self.tmp.cleanup()

    def test_working_tree_is_clean_but_history_is_not(self):
        self.assertEqual(leak_scan.scan(self.root, allowed=set()), [])
        found = leak_scan.scan_history(self.root, ["HEAD"], allowed=set())
        self.assertEqual([(f.path, f.rule) for f in found], [("config.yaml", "api-key")])

    def test_range_only_scans_new_commits(self):
        self.assertEqual(leak_scan.scan_history(self.root, ["HEAD~1..HEAD"], allowed=set()), [])

    def test_cli_history_flag(self):
        self.assertEqual(leak_scan.main(["--history", "HEAD", str(self.root)]), 1)
        self.assertEqual(leak_scan.main(["--history", "HEAD~1..HEAD", str(self.root)]), 0)


if __name__ == "__main__":
    unittest.main()
