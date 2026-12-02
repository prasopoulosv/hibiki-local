# Mikis Theodorakis evaluation report

Open the PDF for the eight-page print report or the HTML for a portable browser copy. The HTML embeds all figures and styling. Edit the Markdown source to revise the text.

The five figures are available individually as SVG and PNG. The included JSON contains the aggregate score tables, per-question summary, dense retrieval checks, and SHA-256 values of the scoring inputs. The CSV lists packed witness ranks, essential-fact coverage and applicable boundary results for each question.

## Rebuild

- Run figures.py with Python and Matplotlib to regenerate the charts from data/results.json.
- Run build_html.py with Pandoc installed to generate the report HTML from the Markdown, SVG figures and report.css.
- Run build_pdf.py with Playwright for Python and Chromium installed to print the HTML report.
- Run collect.py only inside the original evaluation workspace alongside the four saved trial folders. It re-exports the data from those scoring inputs.

The package contains derived data. Original corpus excerpts, response logs, and private review mappings are stored with the original trials.
