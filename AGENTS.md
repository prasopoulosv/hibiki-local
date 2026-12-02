# Hibiki

Hibiki answers questions in the voice of a real person, using only their oral
history interviews. `README.md` covers what each folder does and how people run
it. Start with its "How it works" table.

This repo is public, and everything committed here is published. A local note
(a plan or meeting notes) goes in a file listed in `.git/info/exclude`.

## Checks

The jobs in `.github/workflows/ci.yml` are the source of truth. `service/`,
`generation/` and `utils/` each have their own uv environment, so run their
tests from that folder:

| Changed | Run |
| --- | --- |
| `hibiki/`, launchers, `tests/` | `python -m unittest discover -s tests` from the repo root (standard `unittest`; pytest isn't installed) |
| `service/` | `uv run python -m unittest discover -s eval -t .` in `service/` |
| `generation/` | `uv run python -m unittest discover -p "test_*.py"` in `generation/` |
| `utils/` | `uv run python -m unittest discover -s Hibiki-AI-Database-Helpers/docs_db/preproccesing -p "test_*.py"` in `utils/` |
| `client/` | `npm run build` in `client/` |
| Anything | `python tools/leak_scan.py` |

## Rules that aren't obvious from the code

- **Fred ships with an empty answer cache.** Chatting locally saves answers into
  `service/data/fred_hirasuna/service_db/`, and then
  `service/eval/test_shipped_data.py` fails. Before committing, restore
  `service/data/fred_hirasuna/service_db/collection/1/storage.sqlite` with
  `git restore`. That drops the local answers, so check with the person first.
- **Fred's interviews, voice and face stay unchanged.** They are CC BY-NC-ND 4.0
  (`LICENSE-FRED.md` lists the files). Fred is the only bundled persona.
  Imported personas live in `service/data/<id>/`. Their definitions, prompts,
  and source media can be tracked in Git. Generated answers and prompt drafts
  are gitignored.
- **The leak scan guards every push.** It rejects API keys, home-directory paths
  and the names of a withdrawn persona, and it checks history too. Turn the hook
  on with `git config core.hooksPath tools/hooks`. Write repo-relative paths. A
  real false positive goes in `tools/leak_scan_allow.txt` with a comment saying
  why it is safe.
- **Bootstrap and setup use only the standard library** (`rich` is optional).
  The terminal dashboard in `hibiki/terminal_app.py` may use optional Textual;
  import it only when opening that dashboard. `requirements-tui.txt` pins its
  version. Setup and `--plain` must work without it on a fresh machine.
- **A release is a ZIP with no git, Node.js or system Python needed.** The release
  ships the built chat page, which `hibiki/static_client.py` serves. The
  launchers install uv's Python 3.12. CI unzips and starts the release on
  Windows, macOS and Linux, with Windows long paths turned off. Keep paths short,
  use `pathlib`, and pass subprocess arguments as lists.
- **Every part binds to 127.0.0.1.** Default ports are `DEFAULT_PORTS` in
  `hibiki/config.py`. When a port is busy the launcher picks another and passes
  it on as `HIBIKI_<NAME>_PORT`, so read ports from config.
- **Calls between parts are authenticated.** Generation's callbacks to the
  Service carry `X-Hibiki-Internal: $HIBIKI_INTERNAL_TOKEN`. The answer API
  accepts only the chat page (`service/core/local_access.py`).
- **Hosted mode exposes a fixed list of routes.** `hibiki/hosted.py` forwards only
  questions, video progress, finished videos and the portrait. A new route is
  private unless it is added there on purpose.

## Writing

Write anything a person reads (page text, check messages, errors, READMEs) in
plain words: what happened, then what to do next. A commit subject is one plain
sentence about the change's effect, for example "Make the Service listen on this
computer only".

The evaluation code behind the paper is in `service/eval/`; see its README.
