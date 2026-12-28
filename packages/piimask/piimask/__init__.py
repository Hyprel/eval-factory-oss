"""piimask: a local, config-driven PII masking engine for insurance transcripts."""
__version__ = "0.4.0"

from .config import Config  # noqa: E402,F401
from .engine import Masker  # noqa: E402,F401
from .policy import FieldPolicy, QuarantineError  # noqa: E402,F401
