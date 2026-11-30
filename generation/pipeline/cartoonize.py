import os
import subprocess

import cv2
import numpy as np

import globals

_LOGO_PATH = os.path.join(os.path.dirname(__file__), "assets", "hibiki_logo.png")
_watermark_cache = {}


def cartoonize_video(folder_uuid, video_path, gpu_id):
    """
    Synthetic Media Modulation Module (SMMM) step: applies a cartoonization
    filter to the final video so generated content is not mistaken for an
    authentic recording of the (often deceased) persona being represented.
    """
    if not globals.ENABLE_CARTOONIZATION and not globals.ENABLE_WATERMARK:
        print("[INFO] SMMM disabled (cartoonization and watermark both off) — skipping")
        return

    print(os.environ["CUDA_VISIBLE_DEVICES"])
    print(f"[INFO] CARTOONIZE VIDEO on GPU ID: {gpu_id}")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    output_path = video_path.replace(".mp4", "_cartoon_silent.mp4")
    muxed_path = video_path.replace(".mp4", "_cartoon.mp4")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        cap.release()
        raise IOError(f"Cannot create video: {output_path}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if globals.ENABLE_CARTOONIZATION:
            frame = _cartoonize_frame(frame)
        if globals.ENABLE_WATERMARK:
            frame = _apply_watermark(frame)
        writer.write(frame)

    cap.release()
    writer.release()

    # OpenCV does not preserve audio, so remux the source audio after filtering.
    # Encode H.264 here so fix_codec has nothing to convert (it would resize to 1920x1080),
    # and pad the audio with silence: the speech ends before the transition and listening
    # tail, and -shortest alone would cut the video off when the speech stops.
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            output_path,
            "-i",
            video_path,
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-af",
            "apad",
            "-c:a",
            "aac",
            "-shortest",
            "-movflags",
            "+faststart",
            muxed_path,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    os.replace(muxed_path, video_path)
    os.remove(output_path)
    print("Cartoonized video written to:", video_path)


def _cartoonize_frame(frame, levels=6):
    # One bilateral pass for edge-preserving smoothing.
    smooth = cv2.bilateralFilter(frame, d=7, sigmaColor=50, sigmaSpace=50)

    # Posterize: round each color channel down to a fixed number of levels.
    # Flattens color regions into the "cel-shaded" look without the cost of
    # per-frame k-means clustering — this runs on every frame, so it needs
    # to be fast.
    step = 255 // levels
    quantized = (smooth // step) * step

    # Light outlines: large blockSize / high C keeps edges thin and sparse
    # rather than a heavy black-outline comic look.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.medianBlur(gray, 5)
    edges = cv2.adaptiveThreshold(
        gray_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY,
        blockSize=11, C=8,
    )
    edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    cartoon = cv2.bitwise_and(quantized, edges_colored)

    # Mild saturation boost for a slightly more vivid palette.
    hsv = cv2.cvtColor(cartoon, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.15, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _get_watermark(frame_width):
    """Load, crop-to-content, and resize the logo once per output resolution."""
    if frame_width in _watermark_cache:
        return _watermark_cache[frame_width]

    logo = cv2.imread(_LOGO_PATH, cv2.IMREAD_UNCHANGED)  # BGRA
    if logo is None:
        raise IOError(f"Cannot load watermark: {_LOGO_PATH}")

    # Crop to the actual visible (non-transparent) content — the source file
    # has a lot of transparent padding that would otherwise push the mark
    # toward the frame edge or off it entirely.
    alpha = logo[:, :, 3]
    ys, xs = np.where(alpha > 0)
    logo = logo[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # Sized and positioned to match the reference crop tuned against a
    # 640px-wide frame (target ~90px wide, ~10px margin, ~6px plate padding).
    target_w = max(1, round(frame_width * (90 / 640)))
    scale = target_w / logo.shape[1]
    target_h = max(1, round(logo.shape[0] * scale))
    logo = cv2.resize(logo, (target_w, target_h), interpolation=cv2.INTER_AREA)

    _watermark_cache[frame_width] = logo
    return logo


def _apply_watermark(frame):
    """Composites the Hibiki-AI logo, bottom-right, on a translucent plate."""
    h, w = frame.shape[:2]
    logo = _get_watermark(w)
    lh, lw = logo.shape[:2]

    pad = max(1, round(w * (10 / 640)))
    plate_pad = max(1, round(w * (6 / 640)))

    x = w - lw - pad
    y = h - lh - pad
    px0, py0 = max(0, x - plate_pad), max(0, y - plate_pad)
    px1, py1 = min(w, x + lw + plate_pad), min(h, y + lh + plate_pad)

    # Translucent white backing plate so the logo reads on any background.
    plate_alpha = 130 / 255
    region = frame[py0:py1, px0:px1].astype(np.float32)
    frame[py0:py1, px0:px1] = (
        region * (1 - plate_alpha) + 255 * plate_alpha
    ).astype(np.uint8)

    # Alpha-composite the logo itself over the plated region.
    logo_bgr = logo[:, :, :3].astype(np.float32)
    logo_alpha = (logo[:, :, 3:4].astype(np.float32) / 255.0)
    roi = frame[y:y + lh, x:x + lw].astype(np.float32)
    frame[y:y + lh, x:x + lw] = (
        logo_bgr * logo_alpha + roi * (1 - logo_alpha)
    ).astype(np.uint8)

    return frame
