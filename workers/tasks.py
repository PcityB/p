
import os
from celery import Celery
from src.checkpoint_pipeline import PatternMiningPipeline

REDIS_URL = os.getenv('REDIS_URL', 'redis://localhost:6379/0')
DATABASE_URL = os.getenv('DATABASE_URL', 'sqlite:///./local.db')

celery_app = Celery('tasks', broker=REDIS_URL, backend=REDIS_URL)

@celery_app.task
def launch_run(run_id: int):
    p = PatternMiningPipeline(database_url=DATABASE_URL)
    p.run(run_id)

@celery_app.task
def resume_run(run_id: int):
    # For now identical to launch; checkpoints make it idempotent
    p = PatternMiningPipeline(database_url=DATABASE_URL)
    p.run(run_id)
