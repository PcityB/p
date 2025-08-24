
from datetime import datetime
from enum import Enum
from typing import Any, Dict

from sqlalchemy import (
    Column, Integer, String, DateTime, JSON, ForeignKey, Boolean, Float, Enum as SAEnum, Text, Index
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()

class RunStatus(str, Enum):
    PENDING = 'pending'
    RUNNING = 'running'
    INTERRUPTED = 'interrupted'
    FAILED = 'failed'
    COMPLETED = 'completed'

class CheckpointStatus(str, Enum):
    STARTED = 'started'
    COMPLETED = 'completed'
    FAILED = 'failed'

class Dataset(Base):
    __tablename__ = 'datasets'
    id = Column(Integer, primary_key=True)
    kaggle_ref = Column(String, nullable=False)
    title = Column(String, nullable=False)
    version = Column(String, nullable=True)
    content_hash = Column(String, nullable=False)
    metadata_json = Column(JSON, default=dict)
    created_at = Column(DateTime, default=datetime.utcnow)
    __table_args__ = (Index('ix_datasets_kref', 'kaggle_ref', unique=True),)

class Instrument(Base):
    __tablename__ = 'instruments'
    id = Column(Integer, primary_key=True)
    symbol = Column(String, unique=True, nullable=False)
    description = Column(String, nullable=True)

class Run(Base):
    __tablename__ = 'runs'
    id = Column(Integer, primary_key=True)
    user_id = Column(String, default='default_user')
    dataset_id = Column(Integer, ForeignKey('datasets.id'), nullable=False)
    instrument_id = Column(Integer, ForeignKey('instruments.id'), nullable=False)
    timeframe = Column(String, nullable=False)
    status = Column(SAEnum(RunStatus), default=RunStatus.PENDING)
    resume_allowed = Column(Boolean, default=True)
    run_hash = Column(String, index=True)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow)

    dataset = relationship('Dataset')
    instrument = relationship('Instrument')
    parameters = relationship('RunParameter', back_populates='run', uselist=False)

class RunParameter(Base):
    __tablename__ = 'run_parameters'
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey('runs.id'))
    params_json = Column(JSON, default=dict)
    created_at = Column(DateTime, default=datetime.utcnow)
    run = relationship('Run', back_populates='parameters')

class RunCheckpoint(Base):
    __tablename__ = 'run_checkpoints'
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey('runs.id'))
    stage = Column(String, nullable=False)
    status = Column(SAEnum(CheckpointStatus), default=CheckpointStatus.STARTED)
    started_at = Column(DateTime, nullable=True)
    finished_at = Column(DateTime, nullable=True)
    metrics_json = Column(JSON, default=dict)
    artifact_index_json = Column(JSON, default=dict)

class RunLog(Base):
    __tablename__ = 'run_logs'
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey('runs.id'))
    ts = Column(DateTime, default=datetime.utcnow)
    level = Column(String, default='INFO')
    message = Column(Text)
    context_json = Column(JSON, default=dict)

class Artifact(Base):
    __tablename__ = 'artifacts'
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey('runs.id'))
    artifact_type = Column(String)
    uri = Column(String)
    size_bytes = Column(Integer, nullable=True)
    content_hash = Column(String, nullable=True)
    meta_json = Column(JSON, default=dict)
    created_at = Column(DateTime, default=datetime.utcnow)

class Pattern(Base):
    __tablename__ = 'patterns'
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey('runs.id'))
    grid_dim = Column(String)
    pic_code = Column(String)
    similarity_threshold = Column(Float)
    pips_range = Column(Float)
    occurrences = Column(Integer)
    stats_json = Column(JSON, default=dict)

class Prediction(Base):
    __tablename__ = 'predictions'
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey('runs.id'))
    pattern_id = Column(Integer, ForeignKey('patterns.id'))
    predicate_key = Column(String)
    pa_value = Column(Float)
    support = Column(Float)
    direction = Column(String)
    horizon = Column(Integer)
    metrics_json = Column(JSON, default=dict)

class Trade(Base):
    __tablename__ = 'trades'
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey('runs.id'))
    instrument_id = Column(Integer, ForeignKey('instruments.id'))
    side = Column(String)
    entry_ts = Column(DateTime)
    exit_ts = Column(DateTime)
    entry_price = Column(Float)
    exit_price = Column(Float)
    pnl = Column(Float)
    stop_type = Column(String)
    meta_json = Column(JSON, default=dict)

class Performance(Base):
    __tablename__ = 'performance'
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey('runs.id'))
    sharpe = Column(Float)
    sortino = Column(Float)
    t_stat = Column(Float)
    win_rate = Column(Float)
    exposure = Column(Float)
    net_profit = Column(Float)
    by_timeframe_json = Column(JSON, default=dict)
