import os, subprocess, sys

from job_progress import lipsync_chunks, run_and_watch, write_progress

def generate_video(folder_uuid, folder_reference, gpu_id, filename_video="reference_talking_video.mp4"):
    print(f"[INFO] Loading VIDEO on GPU ID: {gpu_id}")
    # Absolute paths to required files
    reference_talking_video_path = os.path.abspath(os.path.join(folder_reference, filename_video))
    audio_path = os.path.abspath(os.path.join(folder_uuid, "generated_audio.wav"))
    generated_video_path = os.path.abspath(os.path.join(folder_uuid, "generated_video.mp4"))

    # Path to LatentSync project root
    latentsync_root = os.path.abspath(os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "LatentSync"))

    # Get Python interpreter (from current venv)
    python_executable = sys.executable

    # Construct the inference command
    command = [
        python_executable, "scripts/inference.py",
        "--unet_config_path", "configs/unet/stage2.yaml",
        "--inference_ckpt_path", "checkpoints/latentsync_unet.pt",
        # 10 rather than 20: about a minute faster per answer on a 3080, and the cartoon
        # filter that every answer goes through hides the small difference in the mouth.
        "--inference_steps", "10",
        "--guidance_scale", "1.5",
        "--video_path", reference_talking_video_path,
        "--audio_path", audio_path,
        "--video_out_path", generated_video_path
    ]
    print("Running LatentSync video generation...")
    print("Command:", " ".join(command))
    print("Working directory:", latentsync_root)

    env = os.environ.copy()
    env["PYTHONPATH"] = latentsync_root + os.pathsep + env.get("PYTHONPATH", "")
    if env.get("HIBIKI_GPU_BACKEND") != "rocm":
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    def report_chunks(line):
        chunks = lipsync_chunks(line)
        if chunks:
            done, total = chunks
            write_progress(folder_uuid, "lipsync", done / total)

    try:
        run_and_watch(command, cwd=latentsync_root, env=env, on_line=report_chunks)
        print("Video successfully generated:", generated_video_path)
    except subprocess.CalledProcessError as e:
        print("LatentSync subprocess failed:")
        print(e.output)
        raise
    except Exception as e:
        print("Error during video generation:", str(e))
        raise
