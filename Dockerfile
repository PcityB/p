
FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml .
RUN pip install --no-cache-dir poetry==1.8.2  && poetry config virtualenvs.create false  && poetry install --no-interaction --no-ansi
COPY . .
EXPOSE 8000 8501 5555
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
