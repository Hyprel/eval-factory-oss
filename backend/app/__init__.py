# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The app package. huggingface_hub (fastembed's model downloads) sends no telemetry. Langfuse gets the platform's own
traces only when both LANGFUSE keys are set (telemetry.py)."""
import os

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
# The voice websocket connects where it was told and follows no redirect: one attempt (websockets reads this on import).
os.environ.setdefault("WEBSOCKETS_MAX_REDIRECTS", "1")
