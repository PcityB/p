
from fastapi import FastAPI
from sqlalchemy import create_engine
from app.database_models import Base
from app.fastapi_backend import app as api_app

# Ensure tables exist (especially for SQLite dev)
engine = create_engine('sqlite:///./local.db')
Base.metadata.create_all(bind=engine)

app: FastAPI = api_app
