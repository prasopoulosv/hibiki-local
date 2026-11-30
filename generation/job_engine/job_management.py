import shutil, subprocess, sys, os, logging, json, time
from sqlalchemy.orm import Session
from typing import Optional, List
from utils.embedding_utils import calculate_similarity
from job_engine.gpu_management import allocate_gpu, free_gpu
from job_engine.worker_logs import emit, watch
from job_queue.models import Job, JobStatus
from job_queue.session import SessionLocal
from scipy.spatial.distance import cosine
import globals
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from pipeline.call_service_generation_api import check_similarity_api

# The job processes this engine started: uuid -> (process, when it started). A job's
# process marks it completed when it succeeds; one that ends without doing so failed.
_processes: dict = {}
# Far longer than any video takes; a job still going after this is stuck.
JOB_TIME_LIMIT_SECONDS = 30 * 60

def get_jobs_top_down(
        session: Session,
        status: Optional[JobStatus] = None,
        completed: Optional[bool] = None
) -> List[Job]:
    """
    Retrieve jobs from the database ordered FIFO-style (by created_at, then id),
    with optional filters for status and completed_flag.
    Examples:
        # Get all waiting jobs
        waiting_jobs = get_jobs_top_down(session, status=JobStatus.waiting)
        # Get all completed jobs (regardless of status)
        completed_jobs = get_jobs_top_down(session, completed=True)
        # Get jobs that are running and completed
        running_done = get_jobs_top_down(session, status=JobStatus.running, completed=True)
        # Get all jobs (no filters)
        all_jobs = get_jobs_top_down(session)
    Args:
        session (Session): SQLAlchemy DB session
        status (Optional[JobStatus]): Job status to filter by (e.g. waiting, running)
        completed (Optional[bool]): Whether to filter on completed_flag
    Returns:
        List[Job]: List of matching Job objects
    """

    query = session.query(Job).order_by(Job.created_at.asc(), Job.id.asc())

    if status is not None:
        query = query.filter(Job.status == status)
    if completed is not None:
        query = query.filter(Job.completed_flag == completed)

    return query.all()
        
def is_debug_job(job) -> bool:
    """
    Determine whether this specific job was submitted as a debug run.

    The marker is stored in job_data.json so the decision remains stable even
    if the global config changes after submission.
    """
    job_data_path = os.path.join(
        os.getcwd(),
        "data",
        "generation_db",
        job.uuid,
        "job_data.json",
    )

    try:
        with open(job_data_path, "r", encoding="utf-8") as file:
            job_data = json.load(file)
        return bool(job_data.get("debug_run", False))
    except FileNotFoundError:
        return False
    except (OSError, json.JSONDecodeError) as exc:
        logging.warning(
            "Could not determine debug status for job %s: %s",
            job.uuid,
            exc,
        )
        return False


def should_preserve_artifacts(job) -> bool:
    return (
        is_debug_job(job)
        and globals.DEBUG_PRESERVE_ARTIFACTS
    )
def delete_job(session, job):
    if job:
        session.delete(job)
        session.commit()
def should_bypass_duplicate_check() -> bool:
    return (
        globals.DEBUG_ENABLED
        and globals.DEBUG_BYPASS_DUPLICATE_CHECK
    )
# trying to load from json instead, because "answer_embeedings.npy" does not exists
def load_answer_embedding_from_json(uuid):
    path = os.path.join(os.getcwd(), "data", "generation_db", uuid, "job_data.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"job_data.json not found at {path}")
    
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    return data["response"]["answer_embedding"]

def calculate_similarity_vectors(embedding1, embedding2):
    """Calculate cosine similarity between two embedding vectors (lists)."""
    if embedding1 is None or embedding2 is None:
        return 0.0
    
    try:
        similarity = 1 - cosine(embedding1, embedding2)
        print(f"Similarity: {similarity:.4f}")
        return similarity >= globals.SERVICE_DB_SIMILARITY_THRESHOLD 
    except Exception as e:
        print(f"Error calculating similarity: {e}")
        return 0.0

def is_similar(jobA, jobB):
    emb1 = load_answer_embedding_from_json(jobA.uuid)
    emb2 = load_answer_embedding_from_json(jobB.uuid)
    if calculate_similarity_vectors(emb1, emb2):
        return True
    else:
        return False

def load_answer_from_json(uuid):
    path = os.path.join(os.getcwd(), "data", "generation_db", uuid, "job_data.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"job_data.json not found at {path}")
    
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["response"]["answer"]

def load_info_from_json(uuid):
    path = os.path.join(os.getcwd(), "data", "generation_db", uuid, "job_data.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"job_data.json not found at {path}")
    
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["persona"], data.get("service_collection", data["collection"])


def similar_job_exists(session, jobA):
    #Check with running jobs for duplilcates
    running_jobs = get_jobs_top_down(session, status=JobStatus.running)
    for jobB in running_jobs:
        if is_similar(jobA, jobB):
            return True

    # then we compare with Service DB for any jobs that may have been inserted while we checked running jobs
    try:
        #get answer to compare
        answer_text = load_answer_from_json(jobA.uuid)
        #if there is not a answer, something is very wrong, don't check (because there must be a bigger issue somehwere)
        if not answer_text:
            print(f"[WARN] No answer text found for {jobA.uuid}; skipping service DB check.")
            return False

        #get the info needed to call the service db api
        persona, collection = load_info_from_json(jobA.uuid)  
        job_data_path = os.path.join(
            os.getcwd(),
            "data",
            "generation_db",
            jobA.uuid,
            "job_data.json",
        )

        with open(job_data_path, "r", encoding="utf-8") as file:
            job_data = json.load(file)
    except Exception as e:
        print(f"[WARN] Could not load info for job {jobA.uuid}: {e}")
        return False

    # actually call api here
    print("Checking Similarity with Service DB via API...")
    is_similar_flag, api_payload = check_similarity_api(
        answer_text,
        persona,
        collection_service=collection if collection is not None else "1",
        vector_name="answer_embedding",
        job_data=job_data,
    )

    print("\nSimilarity Response:") 
    #"similar": True, or "similar": False,
    print(api_payload)

    if api_payload.get("status") == "error":
        # Safer behavior: do not silently permit the job when the check failed.
        print(
            f"[WARN] Similarity check failed for {jobA.uuid}; "
            "treating the job as not ready to proceed."
        )
        return True
    return is_similar_flag

def get_env_for_gpu(gpu_id):
    env = os.environ.copy()
    backend = globals.GPU_BACKEND
    env["HIBIKI_GPU_BACKEND"] = backend
    # The engine allocates indices from the devices it can already see. Keep
    # the caller's mask order when choosing one of those devices for the job.
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if backend == "rocm":
        visible = env.get("HIP_VISIBLE_DEVICES", visible)
        env.pop("CUDA_VISIBLE_DEVICES", None)
    device = visible.split(",")[gpu_id].strip() if visible is not None else str(gpu_id)
    variable = "HIP_VISIBLE_DEVICES" if backend == "rocm" else "CUDA_VISIBLE_DEVICES"
    env[variable] = device
    return env

def start_job(session, job):
    python_executable = sys.executable
    script = os.path.abspath("job.py")

    gpu_id = allocate_gpu()
    if gpu_id is None:
        print(f"[DEBUG] No available GPUs for job {job.uuid}. Delaying execution.")
        return False  # Indicate failure to start

    env = get_env_for_gpu(gpu_id)
    env["COQUI_TOS_AGREED"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    # The worker gets one visible device at index zero.
    process_gpu_id = 0

    try:
        print(f"[INFO] Launching job {job.uuid}")
        process = subprocess.Popen(
            [python_executable, script, job.uuid, str(process_gpu_id)], env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        _processes[job.uuid] = (process, time.monotonic())
        watch(process, gpu_id, job.uuid)
        logging.info(f"Launched job {job.uuid} on GPU {gpu_id}")
        print(f"[DEBUG] Launched job {job.uuid} on GPU {gpu_id}")
        job.status = JobStatus.running
        job.gpu_id = gpu_id
        session.commit()
        return True  # Indicate success
    except Exception as e:
        emit(gpu_id, job.uuid, f"Failed to start job: {e}")
        logging.info(f"[ERROR] Failed to start job {job.uuid}: {e}")
        print(f"[ERROR] Failed to start job {job.uuid}: {e}")
        free_gpu(gpu_id)
        session.rollback()
        return False

def clean_up_failed_jobs(session, now=None):
    """Drop jobs whose process ended without finishing (it crashed, or couldn't send
    the video back), and stop ones stuck past the time limit. Each frees its GPU, so
    the next video can start, and the chat page learns this video isn't coming."""
    now = time.monotonic() if now is None else now
    for uuid, (process, started) in list(_processes.items()):
        if process.poll() is None:
            if now - started < JOB_TIME_LIMIT_SECONDS:
                continue
            print(f"[ERROR] Job {uuid} ran over {JOB_TIME_LIMIT_SECONDS // 60} minutes; stopping it.")
            process.kill()
        del _processes[uuid]
        job = session.query(Job).filter(Job.uuid == uuid).first()
        if job is None or job.completed_flag:
            continue  # It finished: clean_up_completed_job takes it from here.
        message = (f"[ERROR] Job {uuid} stopped without finishing (exit code {process.poll()}). "
                   f"Dropping it so the next video can start; its files stay in data/generation_db/{uuid}.")
        print(message)
        logging.info(message)
        if job.gpu_id is not None:
            emit(job.gpu_id, uuid, message)
            free_gpu(job.gpu_id)
        delete_job(session, job)


def clean_up_completed_job(session, job):
    preserve_artifacts = should_preserve_artifacts(job)
    folder_path = os.path.join("data", "generation_db", job.uuid)

    if preserve_artifacts:
        logging.debug(
            f"[DEBUG] Preserving completed debug job artifacts: "
            f"{folder_path}"
        )

        if job.gpu_id is not None:
            free_gpu(job.gpu_id)

        # Keep the row so the job remains discoverable during postmortem review.
        return

    shutil.rmtree(folder_path, ignore_errors=True)

    if job.gpu_id is not None:
        free_gpu(job.gpu_id)

    delete_job(session, job)
    print(f"[DEBUG] Cleaned up job {job.uuid}")

def clean_up_duplicate_job(session, job):
    preserve_artifacts = should_preserve_artifacts(job)
    folder_path = os.path.join("data", "generation_db", job.uuid)

    if preserve_artifacts:
        logging.debug(
            f"[DEBUG] Preserving duplicate debug job artifacts: "
            f"{folder_path}"
        )

        if job.gpu_id is not None:
            free_gpu(job.gpu_id)

        # Keep the database row and folder for postmortem inspection.
        return

    shutil.rmtree(folder_path, ignore_errors=True)
    delete_job(session, job)
    print(f"[DEBUG] Cleaned up duplicate job {job.uuid}")

def print_all_jobs():
    """Print all jobs in the database"""
    with SessionLocal() as session:
        jobs = session.query(Job).all()
        if not jobs:
            print("\nNo jobs in the database.")
            return
            
        print("\nCurrent Jobs in Database:")
        print("-" * 80)
        print(f"{'UUID':<40} {'Status':<15} {'Completed':<10} {'Created At':<20}")
        print("-" * 80)
        for job in jobs:
            print(f"{job.uuid:<40} {job.status:<15} {str(job.completed_flag):<10} {str(job.created_at):<20}")
        print("-" * 80)

def mark_job_as_completed(session: Session, uuid: str) -> bool:
    """
    Mark a job as completed by setting its completed_flag to True.

    Args:
        session (Session): SQLAlchemy DB session
        uuid (str): UUID of the job to update

    Returns:
        bool: True if job was found and updated, False otherwise
    """
    job = session.query(Job).filter(Job.uuid == uuid).first()
    if job:
        job.completed_flag = True
        session.commit()
        return True
    else:
        print(f"[WARNING] Job with UUID {uuid} not found.")
        return False
