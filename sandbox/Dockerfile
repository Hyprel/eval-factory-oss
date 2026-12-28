# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
# The metric-code sandbox image: the stdlib, the sandbox server and the metric runner. No app code, no dependencies,
# no pip. See sandbox/server.py.
# Build context: the repo root:
#   git archive HEAD sandbox backend/app/eval/sandbox_runner.py | docker buildx build -f sandbox/Dockerfile -
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14

# No package tools; bytecode compiled once here, because the root filesystem is read-only at run time (the official
# image ships without .pyc files).
RUN rm -rf /usr/local/lib/python3.12/site-packages/* /usr/local/bin/pip* /usr/local/lib/python3.12/ensurepip \
           /usr/local/lib/python3.12/idlelib /usr/local/lib/python3.12/tkinter /usr/local/lib/python3.12/turtledemo \
 && python -m compileall -q -j 0 /usr/local/lib/python3.12 >/dev/null || true

COPY sandbox/server.py sandbox/zygote.py sandbox/jail.py /sandbox/
COPY backend/app/eval/sandbox_runner.py /sandbox/runner.py
RUN python -m compileall -q /sandbox && chmod -R a+rX,go-w /sandbox

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    SANDBOX_PORT=8780

# Never root and no capability: the server refuses to start with either (sandbox/server.py).
USER 10002:10002
EXPOSE 8780
HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
  CMD ["python", "-I", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8780/healthz', timeout=2).status == 200 else 1)"]
ENTRYPOINT ["python", "-I", "-B", "/sandbox/server.py"]
