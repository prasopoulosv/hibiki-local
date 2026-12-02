import time, logging, sys, os
from job_queue.session import SessionLocal, init_db
from job_queue.models import Job, JobStatus
from job_engine.job_management import (
    get_jobs_top_down, 
    clean_up_completed_job, 
    clean_up_duplicate_job, 
    clean_up_failed_jobs,
    should_bypass_duplicate_check,
    duplicate_job_action,
    start_job
)
from logging.handlers import RotatingFileHandler
from job_engine.status_logs import StatusLog
import globals
# === Initialize Job Queue ===
init_db()

# === Rotating Logging ===
log_file = os.path.join("data", "logs", "job_monitor.log")
os.makedirs(os.path.dirname(log_file), exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        RotatingFileHandler(log_file, maxBytes=5 * 1024 * 1024, backupCount=5),
        logging.StreamHandler(sys.stdout)
    ]
)

# === Monitor Loop ===
def monitor_loop():
    status_log = StatusLog(logging.info)
    while True:
        with SessionLocal() as session:
            status_log.jobs(session.query(Job).all())
            completed_jobs = get_jobs_top_down(session, completed=True)
            # Clean up completed jobs
            for job in completed_jobs:  # iterate over a copy
                try:
                    clean_up_completed_job(session,job)
                except Exception:
                    import traceback

                    logging.error(
                        "Failed handling job %s\n%s",
                        job.uuid,
                        traceback.format_exc(),
                    )

            # A job that crashed would otherwise hold its GPU until a restart.
            try:
                clean_up_failed_jobs(session)
            except Exception as e:
                print(f"[ERROR] Failed to clean up failed jobs: {e}")
                logging.info(f"[ERROR] Failed to clean up failed jobs: {e}")

            # Start new jobs if under capacity
            waiting_jobs = get_jobs_top_down(session, status=JobStatus.waiting)
            for job in waiting_jobs:
                try:
                    duplicate = None if should_bypass_duplicate_check() else duplicate_job_action(session, job)
                    if duplicate == "drop":
                        clean_up_duplicate_job(session, job)
                    elif duplicate != "wait" and sum(globals.gpu_usage) < globals.MAX_CAPACITY:
                        start_job(session, job)
                except Exception as e:
                    print(f"[ERROR] Failed handling job {job.uuid}: {e}")
                    logging.info(f"[ERROR] Failed handling job {job.uuid}: {e}")

            usage_snapshot = list(globals.gpu_usage)
            status_log.usage(usage_snapshot, globals.MAX_CAPACITY)

        time.sleep(globals.WAITING_TIME)


# === Entry Point ===
if __name__ == "__main__":
    print(f"[DEBUG] Running job monitor: {os.path.abspath(__file__)}", flush=True)
    # Add test jobs to database
    with SessionLocal() as session:
        # Clear existing jobs
        session.query(Job).delete()
        session.commit()
    print("GPU-aware job monitor started. Press Ctrl+C to stop.")
    try:
        monitor_loop()
    except KeyboardInterrupt:
        print("Monitor stopped.")
