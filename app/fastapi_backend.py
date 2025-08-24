
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import os
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker, Session

from app.database_models import Base, Dataset, Instrument, Run, RunStatus, RunParameter, RunCheckpoint, RunLog, Artifact, Pattern, Prediction, Trade, Performance

DATABASE_URL = os.getenv('DATABASE_URL', 'sqlite:///./local.db')
engine = create_engine(DATABASE_URL, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

Base.metadata.create_all(bind=engine)

app = FastAPI(title='Intraday Pattern Miner API')

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

class CreateDataset(BaseModel):
    kaggle_ref: str
    title: str
    version: Optional[str] = None
    content_hash: str
    metadata_json: Dict[str, Any] = {}

class CreateRun(BaseModel):
    dataset_id: int
    instrument_symbol: str
    timeframe: str
    params_json: Dict[str, Any]

@app.get('/health')
def health():
    return {'status': 'ok'}

@app.post('/datasets')
def register_dataset(payload: CreateDataset, db: Session = Depends(get_db)):
    ds = Dataset(kaggle_ref=payload.kaggle_ref, title=payload.title, version=payload.version, content_hash=payload.content_hash, metadata_json=payload.metadata_json)
    db.add(ds)
    db.commit()
    db.refresh(ds)
    return {'id': ds.id}

@app.get('/datasets')
def list_datasets(db: Session = Depends(get_db)):
    rows = db.execute(select(Dataset)).scalars().all()
    return [
        {'id': r.id, 'kaggle_ref': r.kaggle_ref, 'title': r.title, 'version': r.version, 'content_hash': r.content_hash, 'created_at': r.created_at}
        for r in rows
    ]

@app.post('/runs')
def create_run(payload: CreateRun, db: Session = Depends(get_db)):
    # Ensure instrument exists
    inst = db.execute(select(Instrument).where(Instrument.symbol == payload.instrument_symbol)).scalar_one_or_none()
    if not inst:
        inst = Instrument(symbol=payload.instrument_symbol)
        db.add(inst)
        db.commit()
        db.refresh(inst)

    run = Run(dataset_id=payload.dataset_id, instrument_id=inst.id, timeframe=payload.timeframe, status=RunStatus.PENDING)
    db.add(run)
    db.commit()
    db.refresh(run)

    rp = RunParameter(run_id=run.id, params_json=payload.params_json)
    db.add(rp)
    db.commit()

    # Enqueue background job via Celery (if available)
    try:
        from workers.tasks import launch_run
        launch_run.delay(run.id)
    except Exception as e:
        # Fallback: ignore enqueue errors in dev
        pass

    return {'run_id': run.id}

@app.get('/runs')
def list_runs(instrument: Optional[str] = None, timeframe: Optional[str] = None, status: Optional[str] = None, db: Session = Depends(get_db)):
    q = select(Run)
    if status:
        q = q.where(Run.status == RunStatus(status))
    rows = db.execute(q).scalars().all()
    result = []
    for r in rows:
        inst = db.get(Instrument, r.instrument_id)
        ds = db.get(Dataset, r.dataset_id)
        if instrument and inst.symbol != instrument:
            continue
        if timeframe and r.timeframe != timeframe:
            continue
        result.append({
            'id': r.id, 'status': r.status.value, 'dataset': ds.kaggle_ref if ds else None, 'instrument': inst.symbol if inst else None,
            'timeframe': r.timeframe, 'created_at': r.created_at
        })
    return result

@app.get('/runs/{run_id}')
def get_run(run_id: int, db: Session = Depends(get_db)):
    r = db.get(Run, run_id)
    if not r:
        raise HTTPException(404, 'Run not found')
    rp = db.execute(select(RunParameter).where(RunParameter.run_id == run_id)).scalar_one_or_none()
    cps = db.execute(select(RunCheckpoint).where(RunCheckpoint.run_id == run_id)).scalars().all()
    arts = db.execute(select(Artifact).where(Artifact.run_id == run_id)).scalars().all()
    perf = db.execute(select(Performance).where(Performance.run_id == run_id)).scalar_one_or_none()
    return {
        'id': r.id,
        'status': r.status.value,
        'parameters': rp.params_json if rp else {},
        'checkpoints': [
            {'stage': c.stage, 'status': c.status.value, 'started_at': c.started_at, 'finished_at': c.finished_at, 'metrics': c.metrics_json}
            for c in cps
        ],
        'artifacts': [
            {'id': a.id, 'type': a.artifact_type, 'uri': a.uri, 'size_bytes': a.size_bytes}
            for a in arts
        ],
        'performance': {
            'sharpe': perf.sharpe, 'sortino': perf.sortino, 't_stat': perf.t_stat, 'win_rate': perf.win_rate, 'net_profit': perf.net_profit
        } if perf else None
    }

@app.post('/runs/{run_id}/resume')
def resume_run(run_id: int):
    try:
        from workers.tasks import resume_run
        resume_run.delay(run_id)
    except Exception:
        pass
    return {'status': 'enqueued'}

@app.get('/logs/{run_id}')
def get_logs(run_id: int, db: Session = Depends(get_db)):
    rows = db.execute(select(RunLog).where(RunLog.run_id == run_id).order_by(RunLog.ts.asc())).scalars().all()
    return [
        {'ts': r.ts, 'level': r.level, 'message': r.message}
        for r in rows
    ]

@app.get('/artifacts/{artifact_id}')
def get_artifact(artifact_id: int, db: Session = Depends(get_db)):
    a = db.get(Artifact, artifact_id)
    if not a:
        raise HTTPException(404, 'Artifact not found')
    return {'uri': a.uri, 'type': a.artifact_type, 'meta': a.meta_json}
