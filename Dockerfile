FROM python:3.14-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends openssh-client \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml uv.lock ./
COPY src/ ./src/
COPY --chmod=755 etc/entrypoint.sh /entrypoint.sh

RUN useradd --create-home --uid 1000 sparkwatch
ENV HOME=/home/sparkwatch

# Starts as root only to match the uid of the mounted ~/.ssh, then drops to that user.
ENTRYPOINT ["/entrypoint.sh"]

EXPOSE 5555

CMD ["python3", "src/server.py"]
