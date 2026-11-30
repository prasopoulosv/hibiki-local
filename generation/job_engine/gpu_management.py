import os, sys
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)
import globals

def allocate_gpu():
    for i in range(globals.MAX_GPUS):
        if globals.gpu_usage[i] < globals.MAX_JOBS_PER_GPU:
            globals.gpu_usage[i] += 1
            return i
    return None

def free_gpu(gpu_id):
    if 0 <= gpu_id < globals.MAX_GPUS and globals.gpu_usage[gpu_id] > 0:
        globals.gpu_usage[gpu_id] -= 1
        print(f"[DEBUG] Freed GPU {gpu_id} (Now {globals.gpu_usage[gpu_id]}/{globals.MAX_JOBS_PER_GPU})")

