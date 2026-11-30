"""Log queue and GPU state changes without repeating each polling snapshot.

No database, GPU or scheduler imports: this observer only reads supplied state.
"""


class StatusLog:
    def __init__(self, emit):
        self.emit = emit
        self.previous_jobs = None
        self.previous_usage = None

    def jobs(self, jobs):
        current = {str(job.uuid): (str(getattr(job.status, "value", job.status)),
                                  bool(job.completed_flag), job.gpu_id) for job in jobs}
        previous = self.previous_jobs or {}
        for uuid, state in current.items():
            if previous.get(uuid) != state:
                status, completed, gpu = state
                details = "completed" if completed else status
                if gpu is not None:
                    details += f" on GPU {gpu}"
                self.emit(f"[JOB] {uuid}: {details}")
        for uuid in previous.keys() - current.keys():
            self.emit(f"[JOB] {uuid}: removed from queue")
        if not current and self.previous_jobs is None:
            self.emit("[STATUS] Waiting for generation jobs.")
        self.previous_jobs = current

    def usage(self, usage, capacity):
        state = (tuple(usage), capacity)
        if state != self.previous_usage:
            self.emit(f"[STATUS] GPU usage: {list(state[0])} | Load: {sum(state[0])}/{capacity}")
            self.previous_usage = state
