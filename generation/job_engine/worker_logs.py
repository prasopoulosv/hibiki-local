"""Label worker output with the allocator's GPU ID, without managing jobs."""

import json
import sys
import threading

_WRITE_LOCK = threading.Lock()
PREFIX = "[HIBIKI_WORKER] "


def emit(gpu, job, text):
    record = PREFIX + json.dumps({"gpu": gpu, "job": job, "text": text}, ensure_ascii=True)
    with _WRITE_LOCK:
        sys.stdout.write(record + "\n")
        sys.stdout.flush()


def relay(process, gpu, job):
    """Drain merged stdout/stderr on a reader thread, including native subprocesses.

    Bounded reads split huge lines and carriage-return progress updates. The
    existing engine remains the only owner of process completion and GPU slots.
    """
    emit(gpu, job, "Worker started.")
    try:
        with process.stdout:
            while True:
                line = process.stdout.readline(8192)
                if not line:
                    break
                emit(gpu, job, line.rstrip("\r\n"))
        emit(gpu, job, f"Worker exited (code {process.wait()}).")
    except (OSError, ValueError) as error:
        emit(gpu, job, f"Worker log stream closed: {error}")


def watch(process, gpu, job):
    thread = threading.Thread(target=relay, args=(process, gpu, job),
                              daemon=True, name=f"gpu-log-{gpu}-{job}")
    thread.start()
