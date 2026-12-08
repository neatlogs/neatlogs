"""Log exporter and processor shutdown across OpenTelemetry releases."""

from __future__ import annotations

import inspect
from typing import Any

DEFAULT_SHUTDOWN_TIMEOUT_MILLIS = 30_000


def shutdown_with_timeout(component: Any, timeout_millis: float) -> None:
    """Shut down a wrapped log exporter or processor.

    OpenTelemetry 1.46 passes ``timeout_millis`` to log exporter and processor shutdown;
    earlier releases call ``shutdown()`` with no arguments.
    """
    try:
        accepts_timeout = "timeout_millis" in inspect.signature(component.shutdown).parameters
    except (TypeError, ValueError):
        accepts_timeout = False
    if accepts_timeout:
        component.shutdown(timeout_millis=timeout_millis)
    else:
        component.shutdown()
