from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from job_queue.models import Base
import os

# Ensure the data/job_queue_db directory exists
os.makedirs(os.path.join("data", "job_queue_db"), exist_ok=True)

DATABASE_URL = f"sqlite:///{os.path.join('data', 'job_queue_db', 'jobs.db')}"

engine = create_engine(DATABASE_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)

def init_db():
    Base.metadata.create_all(bind=engine)

if __name__ =="__main__":
    init_db()