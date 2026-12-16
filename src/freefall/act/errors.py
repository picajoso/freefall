"""Errors the input backends raise that the executor turns into command
failures (the brain feeds them back to the model) instead of letting them
end the run.

They live here, not in act/linux.py, because the executor is imported on
every platform and act/linux.py needs fcntl: the exception has to be
importable where it is caught."""
from __future__ import annotations


class CursorLandingError(Exception):
    """The pointer did not reach the point a press asked for.

    The backend moved the cursor (hyprctl said "ok") but the real position
    still misses the target, so pressing now would act on whatever is under
    the cursor instead of where the model aimed. The executor reports it as
    the command's error; the model sees it as feedback and re-observes
    before retrying."""
