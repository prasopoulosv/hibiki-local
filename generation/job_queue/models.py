from sqlalchemy import Column, Integer, String, Enum, Boolean, DateTime, func
from sqlalchemy.ext.declarative import declarative_base
import enum

Base = declarative_base()

class JobStatus(str, enum.Enum):
    waiting = "waiting"
    running = "running"

class Job(Base):
    __tablename__ = "jobs"

    id = Column(Integer, primary_key=True)
    uuid = Column(String, unique=True, nullable=False)
    status = Column(Enum(JobStatus), default=JobStatus.waiting)
    gpu_id = Column(Integer, nullable=True)
    completed_flag = Column(Boolean, default=False)
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, onupdate=func.now())