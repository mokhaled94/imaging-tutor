FROM python:3.13-slim

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[ui]"
COPY ui.py ./
RUN useradd --create-home app && mkdir -p /app/data && chown app /app/data
USER app
EXPOSE 8000
CMD ["uvicorn", "imaging_tutor.api:app", "--host", "0.0.0.0", "--port", "8000"]
