# Dockerfile  --  the application image (LangGraph supervisor + all agents + kernel).
# The databases are SEPARATE services in docker-compose.yml; this image is ONLY the
# Python app. It talks to Postgres/Mongo over the compose network by service name.

FROM python:3.12-slim

# System deps:
#   build-essential + libpq-dev  -> safety net for psycopg2 (harmless if you use psycopg2-binary)
#   (matplotlib runs headless via the Agg backend below — no extra X libs needed)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libpq-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# matplotlib must NOT try to open a display inside a container.
ENV MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1

# Install Python deps FIRST (cached layer — only re-runs when requirements.txt changes).
# NOTE: this uses YOUR existing requirements.txt. See the chat for the dependency
# checklist to make sure it includes ipykernel/jupyter_client/nbformat/ddgs etc.,
# which the kernel and tools need but a host-only run may have had globally.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the source. For local dev the compose file ALSO bind-mounts the project over
# this, so your live edits show up without rebuilding. For real deployment you'd drop
# the bind mount and rely on this COPY instead.
COPY . .

# The app is a CLI tool, not a server (yet) — keep the container alive so you can
# `docker compose exec app python test_supervisor.py "..."` against it.
CMD ["sleep", "infinity"]
