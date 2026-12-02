"""Edit optional archive photos or music into a finished response MP4."""

import json
import subprocess
from pathlib import Path

MEDIA_MEMBERS = {"photo": "cutaway-photo.jpg", "song": "cutaway-song.audio"}
MEDIA_FOLDER = "cutaway_inputs"
MAX_MEDIA_BYTES = 10 * 1024 * 1024
MAX_SONG_SECONDS = 8.0
MAX_PHOTO_SECONDS = 4.0


def _probe(path: Path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-protocol_whitelist", "file",
         "-show_streams", "-show_format", "-of", "json", str(path)],
        check=True, capture_output=True, timeout=15,
    )
    return json.loads(result.stdout)


def _duration(probe: dict) -> float:
    return float(probe["format"]["duration"])


def _photo_filters(width: int, height: int, speech: float):
    hold = min(MAX_PHOTO_SECONDS, speech - 1.5)
    if hold < 1:
        return None
    start = (speech - hold) / 2
    end = start + hold
    return (
        f"[1:v]scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1[photo];"
        f"[0:v][photo]overlay=enable='gte(t,{start:.6f})*lt(t,{end:.6f})'[v]",
        ["-map", "0:a?", "-c:a", "copy"],
    )


def _song_filters(width: int, height: int, fps: str, speech: float, total: float, media: Path):
    song = _probe(media)
    audio = next((stream for stream in song["streams"] if stream["codec_type"] == "audio"), None)
    if audio is None:
        return None
    duration = min(MAX_SONG_SECONDS, float(audio.get("duration") or _duration(song)))
    if duration < 0.5:
        return None
    fade = min(0.35, duration / 3)
    wave_height = (height // 4) * 2
    return (
        f"[0:v]setsar=1,split[before][after];"
        f"[before]trim=end={speech},setpts=PTS-STARTPTS[v0];"
        f"[after]trim=start={speech},setpts=PTS-STARTPTS[v2];"
        f"[0:a]apad=whole_dur={total},asplit[before_a][after_a];"
        f"[before_a]atrim=end={speech},asetpts=PTS-STARTPTS[a0];"
        f"[after_a]atrim=start={speech}:end={total},asetpts=PTS-STARTPTS[a2];"
        f"[1:a]atrim=duration={duration},asetpts=PTS-STARTPTS,"
        f"afade=d={fade},afade=t=out:st={duration - fade}:d={fade},asplit[wave][a1];"
        # Rebuild waveform timestamps before converting to the response frame rate.
        f"[wave]showwaves=s={width}x{wave_height}:mode=cline:colors=0x75DDD2:r=25,"
        f"setpts=N/(25*TB),fps={fps},tpad=stop_mode=clone:stop_duration={duration},"
        f"trim=duration={duration},pad={width}:{height}:0:(oh-ih)/2:black,setsar=1,format=yuv420p[v1];"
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
        try:
            if kind == "song":
                edit = _song_filters(width, height, video["avg_frame_rate"], speech, total, media)
            else:
                edit = _photo_filters(width, height, speech)
            if edit is None:
                continue
            filters, audio_options = edit
            credit = candidates[kind]
            comment = "\n".join(str(credit[key]) for key in ("title", "caption", "source") if credit.get(key))
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(final_video), "-protocol_whitelist", "file", "-i", str(media),
                 "-filter_complex_threads", "1", "-filter_complex", filters, "-map", "[v]", *audio_options,
                 "-metadata", f"comment={comment}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)],
                check=True, capture_output=True, timeout=120,
            )
            output.replace(final_video)
            return kind
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            print(f"[WARN] Couldn't add the {kind} cutaway: {type(exc).__name__}")
        finally:
            output.unlink(missing_ok=True)
    return None
