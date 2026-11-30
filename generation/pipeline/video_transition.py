from moviepy.editor import VideoFileClip, concatenate_videoclips
import cv2, os, sys
from moviepy.editor import VideoFileClip
import numpy as np
from PIL import Image
import subprocess
from pipeline.cartoonize import cartoonize_video

def reformat_video2_to_match_video1(
    video1_path, video2_path, gpu_id, output_path=None
):

    print(os.environ["CUDA_VISIBLE_DEVICES"])
    print(f"[INFO] REFORMAT VIDEO on GPU ID: {gpu_id}")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)  

    video1 = VideoFileClip(video1_path)
    target_width, target_height = video1.size
    target_fps = video1.fps

    # Create a temp output path
    temp_output = output_path or video2_path.replace(".mp4", "_formatted.mp4")

    cmd = [
        "ffmpeg",
        "-y",
        "-i", video2_path,
        "-vf", f"scale={target_width}:{target_height},fps={target_fps}",
        "-c:v", "libx264",
        "-preset", "slow",
        "-crf", "18",
        "-c:a", "aac",
        "-strict", "experimental",
        temp_output
    ]

    # Suppress ffmpeg output
    subprocess.run(
        cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )

    if output_path is None:
        os.replace(temp_output, video2_path)



def generate_first_and_last_frames(folder_uuid, video1_path, video2_path):
    frame1_path = os.path.join(folder_uuid, 'img1.png')
    frame2_path = os.path.join(folder_uuid, 'img2.png')

    # --- SAFELY Extract Last Frame of video1 ---
    cap = cv2.VideoCapture(video1_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video1_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Go backwards from the end until we get a frame
    for i in reversed(range(total_frames)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if ret and frame is not None:
            last_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            Image.fromarray(last_frame).save(frame1_path)
            print(f" Last frame saved from frame index {i}")
            break
    else:
        raise RuntimeError(" Could not retrieve a valid last frame.")

    cap.release()

    # --- Extract First Frame of video2 (still safe with moviepy) ---
    video2 = VideoFileClip(video2_path)
    first_frame = video2.get_frame(0)
    first_frame = first_frame.astype(np.uint8)
    Image.fromarray(first_frame).save(frame2_path)
    video2.close()
    print(f"First frame saved from video2.")


def generate_transition_frames(folder_uuid, gpu_id, exp=4):
    print(os.environ["CUDA_VISIBLE_DEVICES"])
    print(f"[INFO] GENERATE TRANSITION FRAMES on GPU ID: {gpu_id}")
     
    # Define input and output paths
    frame1_path = os.path.abspath(os.path.join(folder_uuid, 'img1.png'))
    frame2_path = os.path.abspath(os.path.join(folder_uuid, 'img2.png'))
    output_folder = os.path.abspath(os.path.join(folder_uuid, "frames"))

    # Path to RIFE script directory
    rife_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "ECCV2022_RIFE"))
    inference_script = os.path.join(rife_root, "inference_img_hibiki_subprocess.py") 

    # Get Python interpreter
    python_executable = sys.executable

    # Build the command
    command = [
        python_executable, inference_script,
        "--img", frame1_path, frame2_path,
        "--exp", str(exp),
        "--out", output_folder  # optional, depends if the script accepts it
    ]

    print("Running RIFE inference...")
    print("Command:", " ".join(command))
    print("Working directory:", rife_root)

    # Run the script with proper working dir and PYTHONPATH
    env = os.environ.copy()
    env["PYTHONPATH"] = rife_root + os.pathsep + env.get("PYTHONPATH", "")
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    try:
        subprocess.run(command, check=True, cwd=rife_root, env=env)
        print("RIFE frames generated at:", output_folder)
    except subprocess.CalledProcessError as e:
        print("RIFE subprocess failed:")
        print(e)

def video_from_frames(folder_uuid, listening_video_path, gpu_id, fps_fix=35):
    print(os.environ["CUDA_VISIBLE_DEVICES"])
    print(f"[INFO] GENERATE VIDEO FROM FRAMES on GPU ID: {gpu_id}")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    frames_folder = os.path.join(folder_uuid, "frames")
    video1 = VideoFileClip(listening_video_path)
    target_width, target_height = video1.size

    cmd = [
        "ffmpeg",
        "-r", str(int(fps_fix)),  # str(int(video1.fps))
        "-y",
        "-f", "image2",
        "-start_number", "0",
        "-i", os.path.join(frames_folder, "img%d.png"),
        "-s", f"{target_width}x{target_height}",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p", 
        "-q:v", "0",
        "-q:a", "0",
        os.path.join(folder_uuid, "transition_video.mp4")
    ]
    #doesn't properly terminate, throws error
    subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL, env=env)

def concatenate_videos(folder_uuid, generated_video_path, transition_video_path, listening_video_path):
    # Load the other videos
    video1 = VideoFileClip(generated_video_path)
    video2 = VideoFileClip(transition_video_path)
    video3 = VideoFileClip(listening_video_path)

    # Concatenate videos and save final video. Writing steps through the clip 1/fps at a
    # time, and rounding can land the last step exactly on the end (5.48 + 0.48 + 4.0 s
    # did), past the last clip, which crashes moviepy. Ending half a frame early can't.
    joined = concatenate_videoclips([video1, video2, video3])
    final_clip = joined.subclip(0, joined.duration - 0.5 / joined.fps)
    output_path = os.path.join(folder_uuid, "final_video.mp4")
    final_clip.write_videofile(
        output_path,
        verbose=False,
        logger=None,
        ffmpeg_params=["-movflags", "+faststart"],
    )
    final_clip.close()
    video1.close()
    video2.close()
    video3.close()


def fix_codec(folder_uuid, video_path, gpu_id):
    # Check existing codecs
    video_codec = get_video_codec(video_path, gpu_id)
    audio_codec = get_audio_codec(video_path, gpu_id)

    if video_codec != "h264" or audio_codec != "aac":
        clip = VideoFileClip(video_path)
        clip = clip.resize((1920, 1080)).set_fps(23.98)

        fixed_path = os.path.join(folder_uuid, "final_video_fixed.mp4")

        clip.write_videofile(
            fixed_path,
            codec="libx264",
            audio_codec="aac",
            audio_bitrate="386k",
            bitrate="23787k",
            fps=23.98,
            threads=4,
            verbose=False,
            logger=None,
            ffmpeg_params=["-movflags", "+faststart"],
        )
        clip.close()
        os.replace(fixed_path, video_path)


def get_video_codec(file_path, gpu_id):
    print(os.environ["CUDA_VISIBLE_DEVICES"])
    print(f"[INFO] GET VIDEO CODEC on GPU ID: {gpu_id}")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    """Get the video codec of a file using ffprobe."""
    command = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
               'stream=codec_name', '-of', 'default=noprint_wrappers=1:nokey=1', file_path]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
    return result.stdout.decode().strip()

def get_audio_codec(file_path, gpu_id):
    print(os.environ["CUDA_VISIBLE_DEVICES"])
    print(f"[INFO] GET AUDIO CODEC on GPU ID: {gpu_id}")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    """Get the audio codec of a file using ffprobe."""
    command = ['ffprobe', '-v', 'error', '-select_streams', 'a:0', '-show_entries',
               'stream=codec_name', '-of', 'default=noprint_wrappers=1:nokey=1', file_path]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
    return result.stdout.decode().strip()

def generate_video_with_transition(folder_uuid, folder_reference, gpu_id,):
    print(os.environ["CUDA_VISIBLE_DEVICES"])
    print(f"[INFO] Loading VIDEO TRANSITION on GPU ID: {gpu_id}")
    generated_video_path = os.path.join(folder_uuid, "generated_video.mp4")
    listening_video_path = os.path.join(folder_reference, "listening_video.mp4")
    formatted_listening_video_path = os.path.join(
        folder_uuid, "listening_video_formatted.mp4"
    )
    transition_video_path = os.path.join(folder_uuid, "transition_video.mp4")
    final_video_path = os.path.join(folder_uuid, "final_video.mp4")

    # Preserve the generated video's canvas and format a job-local listening copy.
    reformat_video2_to_match_video1(
        generated_video_path,
        listening_video_path,
        gpu_id,
        output_path=formatted_listening_video_path,
    )

    generate_first_and_last_frames(
        folder_uuid, generated_video_path, formatted_listening_video_path
    )
    generate_transition_frames(folder_uuid, gpu_id)
    video_from_frames(folder_uuid, formatted_listening_video_path, gpu_id)
    reformat_video2_to_match_video1(
        formatted_listening_video_path, transition_video_path, gpu_id
    )
    concatenate_videos(
        folder_uuid,
        generated_video_path,
        transition_video_path,
        formatted_listening_video_path,
    )
    cartoonize_video(folder_uuid, final_video_path, gpu_id)
    fix_codec(folder_uuid, final_video_path, gpu_id)
