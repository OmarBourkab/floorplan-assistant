"""Generative AI for architectural design assistance (AIN 4312)."""
import os

# transformers >= 5 loads optional "hub kernels" (Liger, which needs Triton)
# by default when it loads any model; Triton does not exist for Windows, so
# loading the text encoder or the parser model would fail. Every script
# imports this package before transformers, so they are switched off here.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
