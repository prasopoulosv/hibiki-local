"""Render Markdown to a portable HTML file with bundled CSS and figure assets."""
from base64 import b64encode
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent


def embed_asset(match):
    path = ROOT / match.group(1)
    payload = b64encode(path.read_bytes()).decode('ascii')
    return f'src="data:image/svg+xml;base64,{payload}"'


def main():
    report = subprocess.run(
        ['pandoc', '--from=markdown-implicit_figures', '--to=html5', '--standalone',
         '--css=report.css', 'Mikis-Evaluation.md'],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout
    css = (ROOT / 'report.css').read_text()
    report, count = re.subn(r'<link[^>]+href="report\.css"[^>]*>', lambda _: f'<style>{css}</style>', report)
    assert count == 1
    report, count = re.subn(r'src="(figures/[^"]+\.svg)"', embed_asset, report)
    assert count == 5
    (ROOT / 'Mikis-Evaluation.html').write_text(report)


if __name__ == '__main__':
    main()
