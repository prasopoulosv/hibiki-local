"""Print the self-contained HTML report using local headless Chromium."""
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent


def main():
    report = (ROOT / 'Mikis-Evaluation.html').read_text()
    with sync_playwright() as playwright:
        executable = Path(playwright.chromium.executable_path)
        if not executable.is_file():
            executable = Path('/usr/bin/chromium')
        browser = playwright.chromium.launch(
            executable_path=str(executable), args=['--no-sandbox', '--disable-background-networking'],
        )
        page = browser.new_page()
        page.set_content(report, wait_until='load', timeout=20000)
        page.emulate_media(media='print')
        page.evaluate('document.fonts.ready')
        assert page.locator('.page').count() == 8
        assert page.locator('img').evaluate_all(
            '(images) => images.length === 5 && images.every(i => i.complete && i.naturalWidth > 0)'
        )
        assert page.locator('.page').evaluate_all("""sections => sections.every(section => {
            const footer = section.querySelector('.page-id');
            const final = footer.previousElementSibling;
            return (final.offsetTop + final.offsetHeight) < footer.offsetTop;
        })""")
        page.pdf(path=ROOT / 'Mikis-Evaluation.pdf', prefer_css_page_size=True, print_background=True)
        browser.close()


if __name__ == '__main__':
    main()
