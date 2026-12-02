import json
import os
import sys
import time

from pipeline.text_to_audio import generate_audio
from pipeline.audio_to_video import generate_video
from pipeline.video_transition import generate_video_with_transition
from job_queue.session import SessionLocal
from job_engine.job_management import mark_job_as_completed
from pipeline.call_service_generation_api import package_and_send_job
from utils.debug_fallbacks import copy_fallback
from job_progress import write_progress
import globals

def _save_job_data(json_path, job_data):
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(job_data, f, indent=4, ensure_ascii=False)

def copy_debug_fallback(source_path, destination_path):
    return copy_fallback(source_path, destination_path)

def job(uuid, gpu_id):
    """
    Executes the full pipeline:
    1. Text-to-Audio Generation
    2. Audio-to-Video Synthesis
    3. Final Video Construction with Transition
    4. Store to DB3
    5. Set Queue Job Completed Flag to 1
    """
    # Run flags for debugging
    # Stage flags are only meaningful in debugging
    # When debug mode is disabled, downstream flags are ignored.
    run_text_to_audio = (
        not globals.DEBUG_ENABLED
        or globals.DEBUG_TEXT_TO_AUDIO
    )
    run_audio_to_video = (
        not globals.DEBUG_ENABLED
        or globals.DEBUG_AUDIO_TO_VIDEO
    )
    run_transition_and_finalize = (
        not globals.DEBUG_ENABLED
        or globals.DEBUG_TRANSITION_AND_FINALIZE
    )
    send_to_service_db = (
        not globals.DEBUG_ENABLED
        or globals.DEBUG_SEND_TO_SERVICE_DB
    )
    # Prepare absolute paths for input and reference folders
    job_folder = os.path.abspath(os.path.join("data", "generation_db", uuid))
    # Define the path to your JSON file
    json_path = os.path.abspath(os.path.join("data", "generation_db", uuid, "job_data.json"))
    # Load the JSON data
    with open(json_path, "r", encoding="utf-8") as f:
        job_data = json.load(f)
    # Get the "persona" field
    persona = job_data.get("persona")

    timings = job_data.setdefault("timings", {})
    generation_started = time.monotonic()

    def run_timed_stage(name, function, *args):
        started = time.monotonic()
        try:
            return function(*args)
        finally:
            timings[name] = round(time.monotonic() - started, 3)
            _save_job_data(json_path, job_data)
            print(f"[TIMING] {name}={timings[name]:.3f}s")

    reference_dir = os.environ.get("HIBIKI_REFERENCE_DIR") if persona == os.environ.get("HIBIKI_PERSONA") else None
    samples_folder = reference_dir or os.path.abspath(
        os.path.join("data", "generation_db", "driving_samples", persona)
    )
    required_samples = (
        "sample_audio.wav",
        "reference_talking_video.mp4",
        "listening_video.mp4",
    )
    missing_samples = [
        name
        for name in required_samples
        if not os.path.isfile(os.path.join(samples_folder, name))
    ]
    if missing_samples:
        raise FileNotFoundError(
            f"Missing driving samples for {persona}: {', '.join(missing_samples)}"
        )
    # Simulated output for debugging. Disabled invokation of a stage means no output. So these are your fallbacks. 
    # They should be supplied by you if you're not running that stage
    generated_audio_path = os.path.join(job_folder, "generated_audio.wav")
    generated_video_path = os.path.join(job_folder, "generated_video.mp4")
    final_video_path = os.path.join(job_folder, "final_video.mp4")

    
    # Step 1: Generate audio from text
    print("1 ATTEMPING TO GENERATE AUDIO")
    write_progress(job_folder, "voice")

    if run_text_to_audio:
        audio_path = run_timed_stage(
            "text_to_audio_seconds", 
            generate_audio, 
            job_folder, 
            samples_folder, 
            gpu_id
        )
        if not audio_path:
            raise RuntimeError("Text-to-audio generation failed")
    else:
        print("[DEBUG] Text-to-audio disabled; using fallback audio")
        copy_debug_fallback(
            globals.DEBUG_FALLBACK_AUDIO,
            generated_audio_path,
        )

    
    # Step 2: Generate video using audio and reference video
    print("2 ATTEMPING TO GENERATE VIDEO")
    write_progress(job_folder, "lipsync")
    if run_audio_to_video:
        run_timed_stage(
            "audio_to_video_seconds", 
            generate_video, 
            job_folder, 
            samples_folder, 
            gpu_id
        )
        if not os.path.isfile(generated_video_path):
            raise RuntimeError("Audio-to-video generation failed")
    else:
        print("[DEBUG] Audio-to-video disabled; using fallback video")
        copy_debug_fallback(
            globals.DEBUG_FALLBACK_VIDEO,
            generated_video_path,
        )

    
    # Step 3: Add a transition and finalize the video
    print("3 ATTEMPING TO GENERATE TRANSITION")
    write_progress(job_folder, "finishing")
    if run_transition_and_finalize:    
        cutaway = run_timed_stage(
            "transition_and_smmm_seconds",
            generate_video_with_transition,
            job_folder,
            samples_folder,
            gpu_id,
            job_data.get("cutaways"),
        )

        if not os.path.isfile(final_video_path):
            raise RuntimeError("Transition/finalization failed")
        if cutaway:
            job_data["cutaway"] = {"kind": cutaway, **job_data["cutaways"][cutaway]}
    else:
        print("[DEBUG] Transition/finalization disbaled; "
              "using fallback final video"
        )
        copy_debug_fallback(
            globals.DEBUG_FALLBACK_FINAL_VIDEO,
            final_video_path,
        )

    job_data.pop("cutaways", None)
    timings["generation_total_seconds"] = round(
        time.monotonic() - generation_started, 3
    )
    _save_job_data(json_path, job_data)
    print(f"[TIMING] generation_total_seconds={timings['generation_total_seconds']:.3f}s")

    # Step 4 Store to service db (db3) with lock

    # Assume failure. Prove otherwise
    service_pipeline_update = False
    if send_to_service_db:
        upload_started = time.monotonic()
        service_pipeline_update = package_and_send_job(uuid, persona)   # check if this is successful
        print(
            f"[TIMING] package_and_upload_seconds="
            f"{time.monotonic() - upload_started:.3f}s"
        )
    else:
        print(
            "[DEBUG] Skipping service DB update; "
            "debug.send_to_service_db is false"
        )
        service_pipeline_update = True

    if service_pipeline_update:
        # Step 5: SET QUEUE JOB COMPLETED FLAG TO 1 perhaps
        print(f"[INFO] Marking job {uuid} as completed")
        with SessionLocal() as session:
            success = mark_job_as_completed(session, uuid)
            if success:
                print(f"[INFO] Successfully marked job {uuid} as completed.")
            else:
                print(f"[WARN] Failed to mark job {uuid} — job not found.")

if __name__ == "__main__":
    # Ensure the script receives exactly one argument (the UUID)
    if len(sys.argv) != 3:
        print("Usage: python job.py <UUID> <GPU_ID>")
        sys.exit(1)

    # Extract the UUID from command-line arguments
    uuid = sys.argv[1]
    gpu_id = sys.argv[2]
    print(f"Job started with UUID: {uuid} and GPU_ID: {gpu_id}")  # Optional: For debugging
    job(uuid, gpu_id)

    print("Done with job.py")
