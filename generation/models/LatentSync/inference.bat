@echo off
setlocal ENABLEDELAYEDEXPANSION

rem Accept the variable generated_uuid as an argument
set "job_id=%1"

rem Check if the variable is empty
if "%job_id%"=="" (cd
    echo Error: Please provide the generated_uuid as an argument.
    exit /b 1
)

echo Running the inference script...

python -m scripts.inference ^
    --unet_config_path "configs/unet/stage2.yaml" ^
    --inference_ckpt_path "checkpoints/latentsync_unet.pt" ^
    --inference_steps 20 ^
    --guidance_scale 1.5 ^
    --video_path "..\..\generation_db\driving_samples\fred_hirasuna\reference_talking_video.mp4" ^
    --audio_path "..\..\generation_db\%job_id%\generated_audio.wav" ^
    --video_out_path "..\..\generation_db\%job_id%\generated_video.mp4"

if %ERRORLEVEL% neq 0 (
    echo Error: The inference script encountered a problem and did not run successfully.
    exit /b 1
) else (
    echo Inference completed successfully.
    exit /b 0
)

