# One process, one restart policy, no host configuration.
#
# `restart: unless-stopped` (compose) or `--restart=always` (docker run) is the
# ONLY thing above main.py - there is no cron entry, no scheduled task, nothing
# registered with the operating system. Everything below is code, so this image
# behaves identically on a laptop, a VM and a managed host.

FROM python:3.12-slim

# curl for HEALTHCHECK; tzdata because fixture times are compared against local
# dates and a container defaulting to UTC would shift "today" for anyone east or
# west of it.
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl tzdata \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Requirements first so a code change does not reinstall scikit-learn.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# football.db, the football-data.co.uk cache and the model artifacts all live
# here. Mount a volume on it or a redeploy starts from an empty database and
# re-downloads 200MB of season files.
VOLUME ["/app/data"]

ENV PYTHONUNBUFFERED=1 \
    WEB_HOST=0.0.0.0 \
    WEB_PORT=8000

EXPOSE 8000

# Hits the endpoint that runs a real query, so "healthy" means the database is
# reachable too - not merely that something answered the port.
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/v1/health || exit 1

CMD ["python", "main.py"]
