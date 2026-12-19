FROM lmsysorg/sglang:latest
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      liburing-dev python3-dev python3.12-dev git pkg-config \
    && rm -rf /var/lib/apt/lists/*
