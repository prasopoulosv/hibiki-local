# Hibiki

Talk with a person from history, in their own words.

Hibiki answers questions in the voice of a real person, using only what they
said in their oral history interviews. It ships with **Fred Hirasuna**, a Nisei
farmer and JACL leader from Fresno, California, whose interviews are held by
the Henry Madden Library at California State University, Fresno.

<!-- Add a short clip of a conversation with Fred here (docs/fred-demo.gif). -->

## Get started

You need an API key from OpenAI, Anthropic, Gemini, or OpenRouter for chat answers.
Your provider may charge for each answer. Building a persona and moderating hosted
videos require an OpenAI key. [OpenAI API keys](https://platform.openai.com/api-keys)

**From the Hibiki download (a ZIP).** Unzip it, open the new folder, and
double-click **Start Hibiki** (`Start Hibiki.cmd` on Windows, `Start Hibiki.command`
on a Mac; on Linux run `bash "Start Hibiki.command"`). It installs what it needs,
including Python, and opens a page in your browser that walks you through the
rest. The download needs no git, Python or Node.js of your own.

- **Mac:** the first time, macOS may refuse to open it because it was downloaded
  from the internet. Open **System Settings → Privacy & Security**, scroll down,
  and press **Open Anyway** next to "Start Hibiki.command". On older macOS,
  right-click it and choose **Open** instead.
- **Windows:** if a "publisher could not be verified" or SmartScreen window
  appears, choose **Run** (or **More info → Run anyway**).

**From the source code.** You also need [git](https://git-scm.com) and
[Node.js](https://nodejs.org) 20 or newer, for the chat page:

```bash
git clone https://github.com/AIISLab/Hibiki
cd Hibiki
./hibiki.sh             # on Windows: hibiki.cmd
```

The shortcuts run Hibiki with [uv](https://docs.astral.sh/uv/)'s Python 3.12
(double-click **Start Hibiki** once to install uv). Without uv they fall back to
your own Python, which must be 3.10 or newer; a Mac's built-in `python3` is older.

One page takes you through **computer check → install → API key → persona → chat**.
Choose Fred or create a persona from transcripts; Hibiki handles the remaining
setup and opens chat at http://127.0.0.1:5173. Later launches reuse your choices.
If another program is using one of Hibiki's ports, Hibiki uses the next free one
for that run, and the page's **Open chat** button follows it.

- **Text chat works on any computer.**
- **Talking video** needs an NVIDIA GPU or a compatible AMD Radeon GPU and downloads about 26 GB of models the
  first time. Turn on **Talking video** next to the persona's voice model when
  you choose a persona, or later in **Settings**. Setup starts in text, with no
  video or voice-model download.

If anything is missing, the page explains what needs attention and lets you
retry there. Reopen Hibiki after an interruption to resume setup.
For terminal diagnostics, `./hibiki.sh check` (Windows: `hibiki.cmd check`)
lists every problem at once.

Once setup is complete, the same command starts the
services with **both the terminal log dashboard and the browser monitor**.
You can also use `python ./hibiki.py` from the repository folder.
Keep the terminal open while using Hibiki; press **q** or **Ctrl+C** there to stop
the runner and its services. Closing the browser tab does not stop them.

### Chat providers and fallback

Hibiki starts with `LLM_PROVIDER` if you set it. Otherwise it uses the first
provider with a saved key in this order: OpenAI, Anthropic, Gemini, OpenRouter.
If the provider returns an error or an empty answer, Hibiki tries the other
providers with saved keys in that same order. If a provider explicitly blocks
the answer, Hibiki asks you to rephrase the question.

To choose a model, set its variable in the `.env` file next to `hibiki.py` and
restart Hibiki. Each provider uses its own model setting when it serves an
answer, including during fallback.

| Provider | Model variable | Default |
| --- | --- | --- |
| OpenAI | `OPENAI_MODEL` | `model.name` in `service/config/config.yaml` |
| Anthropic | `ANTHROPIC_MODEL` | `claude-sonnet-5-5` |
| Gemini | `GEMINI_MODEL` | `gemini-3.6-flash` |
| OpenRouter | `OPENROUTER_MODEL` | `openrouter/free` |

### Use OpenRouter for chat

Choose **OpenRouter** in setup or **Settings**, then paste and save your key.
You can also set `OPENROUTER_API_KEY` in the `.env` file next to `hibiki.py`.
[Create an OpenRouter key](https://openrouter.ai/keys)

If you also have an OpenAI, Anthropic, or Gemini key, add `LLM_PROVIDER=openrouter`
to `.env` to select OpenRouter for chat answers. The default model is
`openrouter/free`, which routes each request to an available free model.
In **Settings → OpenRouter model**, pick a specific free model or enter another
model’s full ID. Custom models can have usage charges. OpenRouter applies rate
limits to free models.

You can also set `OPENROUTER_MODEL` in `.env`. Hibiki keeps any model you already
configured. Restart Hibiki after editing `.env` by hand. Model changes apply to
new answers. Hibiki reuses saved answers made with the current prompt, model,
source collection, and retrieval settings. In local chat, select **Generate again**
under an answer to get a fresh response and keep both answers in the conversation.

### Try page retrieval for Mikis

If you have the Mikis persona and its page-level transcripts, add
`HIBIKI_MIKIS_PAGE_RETRIEVAL=1` to the `.env` file next to `hibiki.py` and
restart Hibiki. The Service can include up to two complete pages and fills
the rest of the evidence budget with passages. Remove the setting and restart
to return to passage retrieval.

## Make your own persona

Choose **Create a new persona** during setup. After setup, use
**Change persona or video settings** on the same page. No extra command is needed.

Enter the person's name and choose a folder or ZIP of UTF-8 `.txt` transcripts.
Confirm the detected speakers and source credits, then press **Build persona**.
Hibiki creates the metadata, databases, prompt, and draft evaluation questions.
Existing `sources.json` citations are imported; otherwise filenames supply the
initial credits. There are no configuration files to edit.

Builds use your billed OpenAI key. Progress and completed steps are saved; use
**Retry remaining setup** after an interruption. A completed build automatically
selects the persona and opens chat. You can track persona definitions, prompts,
and source media under `service/data/<id>/` in Git. Prompt drafts and generated
answers stay local.

English and Greek text are supported. Greek uses a multilingual embedding model
and Greek speech-input locale; English style statistics are unavailable for Greek.
Choose a voice model during persona setup or later under **Settings**:

| Voice model | Languages in Hibiki | Attributes |
| --- | --- | --- |
| Text only | English, Greek | No speech-model download |
| IndexTTS-2 (v2.0.0) | English; **not Greek** | Reference-audio cloning; IndexTTS model license |
| [OmniVoice](https://github.com/k2-fsa/OmniVoice) | English, Greek | Reference-audio cloning, automatic reference transcription; Apache-2.0 |

Incompatible choices are disabled and rejected by the backend. The voice is heard
only in talking video, so a voice model installs only when talking video is on for
that persona; text chat never downloads one, and browsing choices downloads nothing.
Each voice model has an isolated environment. Settings also lets you replace an
API key and turn talking video on or off. Previously downloaded models are kept,
but an unselected model is not used.

Talking video needs a voice model, a compatible GPU, and the persona's WAV voice
reference, MP4 talking reference and listening clip (Fred's are included). When
something is missing, the **Talking video** switch stays off and says what to add.
Optional JPEG portraits can be uploaded too. Greek OmniVoice synthesis and the
complete video pipeline still need a live hardware smoke test; automated tests do
not validate voice quality.

### Talking video on AMD Radeon

Radeon video support is experimental and currently uses **OmniVoice**. Use a
64-bit x86 system and an AMD driver compatible with the ROCm versions below.
Hibiki checks that PyTorch can run a GPU operation before downloading video
models.

| Platform | PyTorch runtime |
| --- | --- |
| Linux | ROCm 6.2 for Generation and ROCm 6.4 for OmniVoice |
| Native Windows | AMD's ROCm 7.2.1 wheels with Python 3.12 for both |

On Linux, Hibiki can select Radeon automatically when the AMD compute device
is exposed through `/dev/kfd` and no NVIDIA GPU is detected. On Windows, Hibiki
can select a Radeon listed in AMD's ROCm 7.2.1 PyTorch support matrix when no
NVIDIA GPU is detected. Older models such as the Radeon RX 570 can run text
chat. On either platform, open Settings, select **OmniVoice**, and turn on
**Talking video** with a compatible GPU.

To select Radeon explicitly on a compatible Windows machine:

```powershell
$env:HIBIKI_GPU_BACKEND = "rocm"
.\hibiki.cmd go
```

Check your GPU and driver against AMD's [Windows PyTorch support matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html).

#### Low-VRAM DirectML preview on Windows

The experimental preview makes a short clip using Wav2Lip and DirectML. It is
intended to test cards such as the 4 GB Radeon RX 570. Run this command from
the repository folder.

```powershell
.\hibiki.cmd video-preview
```

The first run downloads about 140 MB of Wav2Lip weights plus the preview
environment. It uses Fred's bundled audio and video and writes a three-second
clip to `.hibiki/low-vram/preview.mp4`. The JSON next to it records which ONNX
provider ran the model, render time, and peak dedicated and shared GPU memory
when Windows exposes those counters. A DirectML render fails if ONNX Runtime
needs to run the model on the CPU.

Pass `--adapter 1` to try the second DirectML adapter, or pass `--device cpu`
to test the same clip on the CPU. Use a new `--output` filename for each run.
Use this command to test a line generated by OmniVoice.

```powershell
.\hibiki.cmd video-preview --text "I remember working on the farm." --output preview-voice.mp4
```

The speech test uses OmniVoice on the CPU with a six-second voice reference
and eight decoding steps. It may download about 5.4 GiB of speech-model
files on its first run. The Wav2Lip checkpoint is for personal,
academic, and research use. Keep previews made with Fred’s source media
private under its media license.
[Wav2Lip terms](https://github.com/Rudrabha/Wav2Lip#disclaimer)
and [Fred's media license](LICENSE-FRED.md).

Under **Optional media and evaluation**, choose **Review questions** to check the generated question/evidence pairs, then
**Run evaluation** to compare active and baseline answers and save a development
report. Generation and judging use your API key; generated questions and automated
scores do not substitute for a reviewed evaluation set.

### Cutaways in Mikis’s videos

New Mikis videos can show a gallery image for up to four seconds as he speaks
the phrase it illustrates. The video shows an archival title and the documented
date when available. It labels contextual images in Greek. Photos are used when
the answer supports the match and OmniVoice can time the phrase from the audio.

If the answer names a configured song, the video plays up to eight seconds after
the narration and shows the song title and performer, then returns to the
listening loop. A playable song takes priority when both media match. Source
credits are included in the exported MP4 metadata.

Place recordings you have permission to use in
`service/data/mikis_theodorakis/assets/cutaways/` with a `songs.json` catalog.
Use aliases for other spellings or grammatical forms that Mikis might say.
Specify the excerpt start and end in seconds, or omit `excerpt` for a file
that already contains just the chosen passage. Each file can be up to 10 MiB.

```json
[
  {
    "title": "Το γελαστό παιδί",
    "aliases": ["Γελαστό παιδί", "του γελαστού παιδιού"],
    "file": "gelasto-paidi.mp3",
    "performer": "Performer credited on the recording",
    "source": "Recording and source credit",
    "permission": "Where the permission for this recording is documented",
    "excerpt": {"start": 12.5, "end": 19.5}
  }
]
```

## Put it online

Hosted mode serves the chat page to the public through a
[Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/),
which connects out from your computer, so no firewall ports need to open.

```bash
./hibiki.sh run --hosted          # Windows: hibiki.cmd run --hosted
```

It starts Hibiki without the setup page; point the tunnel at the chat page (it
prints the address). In hosted mode:

- Visitors reach only questions, finished videos, how a video is coming along and
  the portrait. The setup page isn't started, the page shows no Settings link, and
  nothing else answers.
- Each question is limited to 500 characters, each visitor to 20 questions an hour,
  and the day to 300 new answers (the ones OpenAI is paid for). At most 4 are
  answered at once. Change these with `HIBIKI_HOSTED_MAX_CHARS`, `HIBIKI_HOSTED_PER_HOUR`,
  `HIBIKI_HOSTED_PER_DAY` and `HIBIKI_HOSTED_AT_ONCE`.
- Video works as usual, with two checks first: each new answer goes through
  OpenAI's moderation check (free), and answers it flags for hate, harassment,
  sexual content, self-harm, graphic violence or illicit content aren't recorded.
  When 3 videos are already waiting (`HIBIKI_HOSTED_VIDEO_QUEUE`), new answers stay
  text only. Visitors always get the text, and the page says when there's no video.
  To remove a video you don't want shown again, delete its folder under
  `service/data/<persona>/service_db/entries/`.
- `logs/hosted.jsonl` records when each question was asked, by whom and what
  happened, never the question. To show visitors a note under the question box,
  set `HIBIKI_HOSTED_NOTICE`.

Before you share the address, give this computer an OpenAI key from a project with
a monthly budget, so spending can't run past it.

To have visitors sign in with their email first, put
[Cloudflare Access](https://developers.cloudflare.com/cloudflare-one/identity/one-time-pin/)
(one-time PIN) in front of the tunnel, make `cloudflared` check its tokens
(`access: required: true` with your team name and the application's AUD tag, under
[originRequest](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/configure-tunnels/cloudflared-parameters/origin-parameters/)),
and run with `--hosted --access`. Each visitor is then their sign-in email, in the
limits and the log. Without `--access`, visitors are told apart by a scrambled
network address. Cloudflare's free plan covers 50 people.

## Watch application and GPU logs in the terminal

Choose how to open Hibiki from the repository folder:

| Command | What opens |
| --- | --- |
| `python ./hibiki.py` | Guided browser setup if needed, otherwise the terminal log dashboard and browser monitor |
| `python ./hibiki.py run` | Terminal log dashboard only |
| `python ./hibiki.py run --dashboard` | Terminal log dashboard and browser monitor, explicitly |
| `python ./hibiki.py go` | Guided browser setup and browser runner |
| `python ./hibiki.py run --plain` | Plain terminal logs, without the dashboard |

You can replace `python ./hibiki.py` with `./hibiki.sh` on Linux/macOS or
`hibiki.cmd` on Windows. Double-clicking **Start Hibiki** opens the guided browser
flow. The default command opens that same flow automatically when something
still needs to be set up.

The terminal dashboard appears when input and output are attached to a terminal.
It uses Textual, whose
version is pinned in `requirements-tui.txt`. If it is missing, `run` uses uv to
prepare a cached, isolated environment before starting services. The first run
needs an internet connection. Without uv, install that requirements file into
the Python environment you use for Hibiki, or use `--plain`.

The terminal and browser monitor share one set of running services. The browser
opens automatically; if it does not, use the monitor address printed in the
terminal. Closing its tab leaves the runner active. Press **q** or **Ctrl+C** in
the terminal to stop the services and browser monitor together.

Each application has a pane in a
2×2 grid, with four panes per page. The **Generation Pipeline** pane represents
the generation engine; the generation API has its own application pane.
Select the pipeline and press **Enter** to see GPU panes, using the same GPU IDs
as the existing job allocator. Idle GPUs appear after the engine reports its
device count. Worker output includes the job ID, including concurrent jobs on
the same GPU. Opening this view does not start or schedule work.
The pipeline reports job and GPU usage changes once, rather than printing the
same status table every polling cycle. Worker output continues to stream as it arrives.

| Key | Action |
| --- | --- |
| Arrow keys | Move focus between panes in the grid |
| Ctrl+PageUp / Ctrl+PageDown | Previous / next page (wraps around) |
| Tab / Shift+Tab | Focus the next / previous pane on this page |
| Enter | Open GPU logs from the Generation Pipeline pane |
| Esc | Return to application logs |
| r | Read captured runner messages and background errors; Esc returns |
| PageUp / PageDown | Scroll the focused pane and pause automatic scrolling |
| k / j | Scroll one line up / down |
| End | Follow the latest logs again |
| q / Ctrl+C | Stop the runner and its managed processes |

The focused pane has a heavy, highlighted border. The dashboard uses a dark
purple-gray palette, with pale text and focus borders. Status
labels use green for running, yellow for paused history, red for a failed
process, and orange for a process that exited successfully. Labels keep the
state readable without relying on color. Terminal-size warnings also use orange.
Mouse scrolling and scrollbars are also available. Application and
GPU pages keep their focus and scroll positions when switching views. Panes
retain the latest 2,000 lines; once older lines leave this buffer, paused views
move forward to the oldest remaining lines. Long lines are clipped to the pane
width (and display history limits each line to 8,192 characters). ANSI styles
and terminal controls are removed from display. Full application output stays
in `logs/`; GPU records are also saved in `logs/generation-engine.log`. Recent
runner messages are saved to `logs/runner.log` when the dashboard closes.

Resize the terminal to change the pane sizes. Below 50 columns or 16 rows, a
small message replaces the grid; navigation and quitting still work. Use
`--plain` or `HIBIKI_PLAIN=1` for the original text stream, also used automatically
for redirected output and terminals with `TERM=dumb`. Bootstrap, setup and plain
output do not require Textual. With the default command, `--plain` keeps the
browser monitor and replaces the TUI with plain logs; use `run --plain` for
terminal output alone. When the browser monitor is running, a service crash
leaves the runner open so you can inspect logs and restart that service.
Terminal-only runs stop on a service exit; hosted runs restart failed services.

## How it works

![How Hibiki answers a question](service/diagram.png)

| Folder | What it does |
| --- | --- |
| `hibiki.py`, `hibiki/` | Checks your machine, installs everything, starts and watches the services |
| `service/` | Finds the interview passages that answer a question and writes the answer in the persona's voice; also the evaluation code |
| `generation/` | Turns an answer into speech and a talking video using a compatible GPU |
| `client/` | The chat web page |
| `utils/` | Turns transcripts into a searchable knowledge base; a simulated visitor for testing |

## Research

The evaluation behind our paper is in `service/eval/`. The exact result files
are attached to the [paper release](https://github.com/AIISLab/Hibiki/releases/tag/paper-2026).

## Credits

- **Interviews:** Hirasuna, F. (1980, December 19). Oral history interview. Success Through Perseverance, Special Collections Research Center, Henry Madden Library, California State University, Fresno. (ddr-csujad-8-88). Hirasuna, F., & Hirasuna, S. (1999, January 13). Fred & Setsu Hirasuna interview [conducted by I. Taniguchi]. JACL-CCDC Japanese American Oral History Collection, Special Collections, Henry Madden Library, California State University, Fresno.
- With thanks to the Hirasuna family.
- Built at the AIIS Lab, California State University, Fresno. See [CONTRIBUTORS.md](CONTRIBUTORS.md).
- Includes [LatentSync](https://github.com/bytedance/LatentSync) (Apache-2.0) and [RIFE](https://github.com/hzwer/ECCV2022-RIFE) (MIT), with their licenses in `generation/models/`. [IndexTTS-2](https://github.com/index-tts/index-tts) is downloaded during setup and is under its own license; read it before using Hibiki commercially.

## Contributing

Before your first push, turn on the leak check. It scans every commit you push
for API keys, personal paths and material that must not be published, and
stops the push if it finds any:

```bash
git config core.hooksPath tools/hooks
```

## License

The code is Apache-2.0. See [LICENSE](LICENSE).

Fred Hirasuna's interviews, voice and face are not: they are CC BY-NC-ND 4.0
(free to share unchanged, with credit, for non-commercial use).
[LICENSE-FRED.md](LICENSE-FRED.md) lists the files it covers.
