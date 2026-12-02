from fastapi import FastAPI, File, HTTPException, UploadFile
from io import BytesIO
from pathlib import Path
import os
import json
import shutil
import uuid as uuid_lib
import zipfile
from job_queue.session import SessionLocal
from job_queue.models import Job, JobStatus
from job_engine.job_management import print_all_jobs
from job_progress import read_progress
import globals
from local_access import internal_only
from pipeline.cutaways import MAX_MEDIA_BYTES, MEDIA_FOLDER, MEDIA_MEMBERS
app = FastAPI()
# Only the Service sends anything here: no browser access, and it must know the secret.
internal_only(app)

@app.get("/")
def read_root():
    return {"hello": "world"}

@app.post("/submit_job")
async def submit_job(file: UploadFile = File(...)):
    folder_path = None
    try:
        with zipfile.ZipFile(BytesIO(await file.read())) as archive:
            try:
                job_data = json.loads(archive.read("job_data.json"))
            except KeyError as exc:
                raise HTTPException(
                    status_code=400, detail="Archive does not contain job_data.json"
                ) from exc

            cutaway_assets = {}
            cutaway_details = {}
            candidates = job_data.pop("cutaways", None)
            for kind, name in MEDIA_MEMBERS.items():
                if not isinstance(candidates, dict) or not isinstance(candidates.get(kind), dict):
                    continue
                try:
                    entry = archive.getinfo(name)
                    if 0 < entry.file_size <= MAX_MEDIA_BYTES:
                        cutaway_assets[name] = archive.read(entry)
                        cutaway_details[kind] = candidates[kind]
                except (KeyError, zipfile.BadZipFile, RuntimeError, NotImplementedError):
                    continue
            if cutaway_details:
                job_data["cutaways"] = cutaway_details

        uuid = job_data.get("uuid")
        if not uuid:
            raise HTTPException(status_code=400, detail="UUID not found in job data")
        try:
            uuid_lib.UUID(uuid)
        except (ValueError, TypeError, AttributeError) as exc:
            raise HTTPException(status_code=400, detail="Invalid job UUID") from exc

        # Create job folder
        target = os.path.join("data", "generation_db", uuid)
        try:
            os.makedirs(target)
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail=f"Job {uuid} already exists") from exc
        folder_path = target
        if cutaway_assets:
            media_folder = Path(folder_path) / MEDIA_FOLDER
            media_folder.mkdir()
            for name, contents in cutaway_assets.items():
                (media_folder / name).write_bytes(contents)
        
        # Save JSON data
        json_path = os.path.join(folder_path, "job_data.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(job_data, f, indent=4, ensure_ascii=False)
            
        # Add job to database
        with SessionLocal() as session:
            job = Job(
                uuid=uuid,
                status=JobStatus.waiting,
                completed_flag=False
            )
            session.add(job)
            session.commit()
            
        return {"message": f"Job {uuid} submitted successfully"}
    except HTTPException:
        raise
    except (zipfile.BadZipFile, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail="Invalid job archive") from exc
    except Exception as e:
        if folder_path and os.path.isdir(folder_path):
            shutil.rmtree(folder_path)
        raise HTTPException(status_code=500, detail=str(e))



@app.get("/queue_size")
def queue_size():
    """How many videos are waiting or being made: a hosted run stops adding more past a limit."""
    with SessionLocal() as session:
        return {"waiting": session.query(Job).filter(Job.completed_flag.is_(False)).count()}


@app.get("/job_status/{uuid}")
async def get_job_status(uuid: str):
    #Get the job status
    with SessionLocal() as session:
        job = session.query(Job).filter(Job.uuid == uuid).first()
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return {
            "status": job.status,
            "completed": job.completed_flag,
            # 0-1 once the job has started, for the chat page's progress bar.
            "progress": read_progress(os.path.join("data", "generation_db", uuid)),
        }



if __name__ == "__main__":
    import uvicorn
    print_all_jobs()
    print(f"\nAPI Server is running on {globals.API_HOST}:{globals.API_PORT}")
    print("Access the API documentation at: http://{globals.API_HOST}:{globals.API_PORT}/docs")
    print("Or test the endpoints directly:")
    print("  - Submit a job: POST http://{globals.API_HOST}:{globals.API_PORT}/submit_job")        
    print("  - Check status: GET http://{globals.API_HOST}:{globals.API_PORT}/job_status/{uuid}\n")
    uvicorn.run(app, host=globals.API_HOST, port=globals.API_PORT)
