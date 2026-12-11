# Convenience wrapper for Linux/macOS. On Windows use `python tasks.py <task>` directly.
PY ?= python
TASKS = data test serve eval smoke-gpu train-lora train-controlnet eval-diffusion
.PHONY: $(TASKS)
$(TASKS):
	$(PY) tasks.py $@
