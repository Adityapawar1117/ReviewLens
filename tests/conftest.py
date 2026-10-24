"""Pytest configuration and environment setup for test execution."""
from __future__ import annotations

import os

# Prevent Hugging Face Transformers from spawning background safetensors
# auto-conversion threads during pytest test runs.
os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"

