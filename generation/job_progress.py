"""How far along a generation job is, for the chat page's progress bar.

job.py records the stage it is in (and lip-sync's chunk count) in the job folder's
progress.json as one number from 0 to 1; the API's /job_status reads it back. Each
stage's share of the bar is roughly its share of the time on a 3080 (voice ~35 s,
lip-sync ~125 s, finishing ~20 s).
"""
import json
import os
import re
import subprocess
import sys

STAGE_SPANS = {
    "voice": (0.0, 0.2),
    "lipsync": (0.2, 0.9),
    "finishing": (0.9, 1.0),
}

# LatentSync's outer tqdm bar, one step per chunk of frames.
_LIPSYNC_CHUNKS = re.compile(r"^Doing inference\.\.\.:.*?\|\s*(\d+)/(\d+)\s")


def write_progress(job_folder, stage, done=0.0):
    """Record that the job is `done` (0-1) of the way through `stage`."""
    start, end = STAGE_SPANS[stage]
    fraction = start + (end - start) * min(max(done, 0.0), 1.0)
    path = os.path.join(job_folder, "progress.json")
    temp_path = path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump({"stage": stage, "fraction": round(fraction, 3)}, f)
    os.replace(temp_path, path)


def read_progress(job_folder):
    """The job's progress from 0 to 1, or None before any is recorded."""
    try:
        with open(os.path.join(job_folder, "progress.json"), encoding="utf-8") as f:
            return float(json.load(f)["fraction"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def lipsync_chunks(line):
    """(done, total) from a LatentSync chunk progress line, else None."""
    match = _LIPSYNC_CHUNKS.match(line)
    return (int(match.group(1)), int(match.group(2))) if match else None


def run_and_watch(command, cwd, env, on_line):
    """Run a command like subprocess.run(check=True), passing each output line to on_line.

    Output is still echoed to this process's stdout so job logs keep it. Lines are split
    on carriage returns too, since progress bars redraw with them.
    """
    process = subprocess.Popen(
        command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    pending = b""
    while True:
        chunk = process.stdout.read1(4096)
        if not chunk:
            break
        sys.stdout.buffer.write(chunk)
        sys.stdout.flush()
        pending += chunk
        *lines, pending = re.split(rb"[\r\n]", pending)
        for line in lines:
            if line:
                on_line(line.decode("utf-8", errors="replace"))
    if pending:
        on_line(pending.decode("utf-8", errors="replace"))
    returncode = process.wait()
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)
