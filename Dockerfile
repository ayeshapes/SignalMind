FROM python:3.11-slim

WORKDIR /srv

# LightGBM needs the OpenMP runtime, which the slim image lacks.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY pyproject.toml .
COPY src src
RUN pip install --no-cache-dir --no-deps .

COPY app app
COPY models models
COPY data/processed data/processed
COPY results/part2_horizons.csv results/part2_horizons.csv

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
