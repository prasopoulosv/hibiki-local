"""
Wrapper script for invoking the RIFE inference module programmatically.

This script monkeypatches `sys.argv` to simulate command-line arguments
and calls `inference_img.main()` as if the user had run the script directly
from the command line.

Typical use case: running RIFE interpolation from another Python script
without using subprocesses or os.system.
"""

import os
import sys
from models.ECCV2022_RIFE import inference_img_monkeypatched

def run_inference(img0_path, img1_path, out_path="output", exp=4, model_dir="train_log", ratio=0.0, rthreshold=0.02, rmaxcycles=8):
    """
    Run RIFE frame interpolation between two input images by monkeypatching sys.argv.

    Parameters:
        img0_path (str): Path to the first input image.
        img1_path (str): Path to the second input image.
        out_path (str): Directory to save the interpolated frames. Defaults to "output".
        exp (int): Number of interpolation expansion steps. exp=4 produces 2^exp - 1 frames. Default is 4.
        model_dir (str): Path to the trained RIFE model directory. Default is "train_log".
        ratio (float): Optional interpolation ratio between img0 and img1 (0.0 to 1.0). Default is 0.0 (not used).
        rthreshold (float): Bisection threshold for ratio-based interpolation. Default is 0.02.
        rmaxcycles (int): Maximum number of bisection refinement cycles. Default is 8.

    Returns:
        None
    """
    sys.argv = [
        "inference_img.py",  # Simulated script name
        "--out", out_path,
        "--img", img0_path, img1_path,
        "--exp", str(exp),
        "--ratio", str(ratio),
        "--rthreshold", str(rthreshold),
        "--rmaxcycles", str(rmaxcycles),
        "--model", model_dir
    ]
    inference_img_monkeypatched.main()

if __name__ == "__main__":
    run_inference(
        "img0.png",
        "img1.png",
        "../../generation_db/94ce69c1cc624943aeb8a763e4795988/output",
        exp=4
    )