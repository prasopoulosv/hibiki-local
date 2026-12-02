"""Edit optional archive photos or music into a finished response MP4."""

import json
import math
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .cutaway_alignment import TIMING_FILE

MEDIA_MEMBERS = {"photo": "cutaway-photo.jpg", "song": "cutaway-song.audio"}
MEDIA_FOLDER = "cutaway_inputs"
MAX_MEDIA_BYTES = 10 * 1024 * 1024
MAX_SONG_SECONDS = 8.0
MAX_PHOTO_SECONDS = 4.0
CAPTION_FONT = Path(__file__).with_name("assets") / "captions.ttf"


def _label(path: Path, width: int, height: int, title: str, detail: str, *, song: bool):
    image = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(image)
    margin = max(3, round(height * 0.045))
    size = max(4, round(height * (0.065 if song else 0.047)))
    lines = []
    for text, line_size, color in [(title, size, "white"), (detail, max(3, round(size * 0.75)), "#d8dfdf")]:
        if not text:
            continue
        font = ImageFont.truetype(str(CAPTION_FONT), line_size)
        row = ""
        for word in text.split():
            joined = f"{row} {word}".strip()
            if row and draw.textlength(joined, font=font) > width - 4 * margin:
                lines.append((row, font, color))
                row = word
            else:
                row = joined
        if row:
            lines.append((row, font, color))

    line_height = [round(font.size * 1.35) for _, font, _ in lines]
    top = margin if song else height - sum(line_height) - 2 * margin
    if not song:
        draw.rectangle((0, top, width, height), fill=(14, 19, 22, 225))
    baseline = top + margin // 2
    for (row, font, color), step in zip(lines, line_height):
        draw.text((width // 2, baseline), row, fill=color, font=font, anchor="mt")
        baseline += step
    image.save(path)


def _probe(path: Path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-protocol_whitelist", "file",
         "-show_streams", "-show_format", "-of", "json", str(path)],
        check=True, capture_output=True, timeout=15,
    )
    return json.loads(result.stdout)


def _duration(probe: dict) -> float:
    return float(probe["format"]["duration"])


def _photo_interval(folder: Path, speech: float, credit: dict):
    if "anchor_start" in credit:
        try:
            start, end = json.loads((folder / MEDIA_FOLDER / TIMING_FILE).read_text(encoding="utf-8"))
            end = min(end, speech, start + MAX_PHOTO_SECONDS)
        except (OSError, ValueError, TypeError):
            return None
        reading_time = max(1.2, min(2.5, len(credit.get("title", "").split()) / 3.5))
        if math.isfinite(start) and math.isfinite(end) and 0 <= start <= end - reading_time:
            return start, end
        return None
    # Jobs queued by an older Service do not carry a sentence anchor.
    hold = min(MAX_PHOTO_SECONDS, speech - 1.5)
    return ((speech - hold) / 2, (speech + hold) / 2) if hold >= 1 else None


def _photo_filters(width: int, height: int, start: float, end: float, label: bool):
    caption = "[photo][2:v]overlay[credited];" if label else ""
    photo = "credited" if label else "photo"
    return (
        f"[1:v]scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1[photo];{caption}"
        f"[0:v][{photo}]overlay=enable='gte(t,{start:.6f})*lt(t,{end:.6f})'[v]",
        ["-map", "0:a?", "-c:a", "copy"],
    )


def _song_filters(width: int, height: int, fps: str, speech: float, total: float, media: Path, credit: dict, label: bool):
    song = _probe(media)
    audio = next((stream for stream in song["streams"] if stream["codec_type"] == "audio"), None)
    if audio is None:
        return None
    available = float(audio.get("duration") or _duration(song))
    excerpt = credit.get("excerpt", {})
    start = excerpt.get("start", 0)
    end = min(available, excerpt.get("end", available))
    duration = min(MAX_SONG_SECONDS, end - start)
    if duration < 0.5:
        return None
    fade = min(0.35, duration / 3)
    wave_height = (height // 4) * 2
    wave = "wavecard" if label else "v1"
    caption = "[wavecard][2:v]overlay=format=yuv420[v1];" if label else ""
    return (
        f"[0:v]setsar=1,split[before][after];"
        f"[before]trim=end={speech},setpts=PTS-STARTPTS[v0];"
        f"[after]trim=start={speech},setpts=PTS-STARTPTS[v2];"
        f"[0:a]apad=whole_dur={total},asplit[before_a][after_a];"
        f"[before_a]atrim=end={speech},asetpts=PTS-STARTPTS[a0];"
        f"[after_a]atrim=start={speech}:end={total},asetpts=PTS-STARTPTS[a2];"
        f"[1:a]asetpts=PTS-STARTPTS,atrim=start={start}:duration={duration},asetpts=PTS-STARTPTS,"
        # Archive masters can be louder than the narration.
        f"volume=-5dB,afade=d={fade},afade=t=out:st={duration - fade}:d={fade},asplit[wave][a1];"
        # Rebuild waveform timestamps before converting to the response frame rate.
        f"[wave]showwaves=s={width}x{wave_height}:mode=cline:colors=0x75DDD2:r=25,"
        f"setpts=N/(25*TB),fps={fps},tpad=stop_mode=clone:stop_duration={duration},"
        f"trim=duration={duration},pad={width}:{height}:0:(oh-ih)/2:black,setsar=1,format=yuv420p[{wave}];"
        f"{caption}"
        f"[v0][a0][v1][a1][v2][a2]concat=n=3:v=1:a=1[v][a]",
        ["-map", "[a]", "-c:a", "aac", "-r", fps],
    )


def render_cutaway(folder: str, candidates: dict) -> str | None:
    """Use a named song if available, otherwise a photo. Keep the MP4 if either fails."""
    if not candidates:
        return None
    folder = Path(folder)
    final_video = folder / "final_video.mp4"
    output = folder / "final_video_cutaway.mp4"
    try:
        final = _probe(final_video)
        video = next(stream for stream in final["streams"] if stream["codec_type"] == "video")
        total = _duration(final)
        speech = _duration(_probe(folder / "generated_video.mp4"))
        if not 0 < speech < total:
            return None
    except (OSError, ValueError, KeyError, StopIteration, subprocess.SubprocessError) as exc:
        print(f"[WARN] Couldn't read the response video for a cutaway: {type(exc).__name__}")
        return None

    width, height = video["width"], video["height"]
    for kind in ("song", "photo"):
        if kind not in candidates:
            continue
        media = folder / MEDIA_FOLDER / MEDIA_MEMBERS[kind]
        if not media.is_file():
            continue
        label = folder / MEDIA_FOLDER / "caption.png"
        try:
            credit = candidates[kind]
            title = credit.get("title", "")
            if kind == "song":
                detail = credit.get("performer", "")
                edit = _song_filters(width, height, video["avg_frame_rate"], speech, total, media, credit, bool(title))
            else:
                interval = _photo_interval(folder, speech, credit)
                if interval is None:
                    continue
                edit = _photo_filters(width, height, *interval, bool(title))
                detail = " · ".join(part for part in (
                    "Ενδεικτική εικόνα" if credit.get("match_kind") == "context" else "", credit.get("date", ""),
                ) if part)
            if edit is None:
                continue
            label_input = []
            if title:
                _label(label, width, height, title, detail, song=kind == "song")
                label_input = ["-i", str(label)]
            filters, audio_options = edit
            comment = "\n".join(str(credit[key]) for key in ("title", "performer", "date", "caption", "source") if credit.get(key))
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(final_video), "-protocol_whitelist", "file", "-i", str(media),
                 *label_input, "-filter_complex_threads", "1", "-filter_complex", filters, "-map", "[v]", *audio_options,
                 "-metadata", f"comment={comment}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)],
                check=True, capture_output=True, timeout=120,
            )
            output.replace(final_video)
            return kind
        except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
            print(f"[WARN] Couldn't add the {kind} cutaway: {type(exc).__name__}")
        finally:
            output.unlink(missing_ok=True)
            label.unlink(missing_ok=True)
    return None
