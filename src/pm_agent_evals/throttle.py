"""Per-request throttling and retry for LLM provider clients (used by scripts/run_real_eval.py)."""

import re
import time
from typing import Any, Callable


class RequestThrottle:
    """Space API requests at least 60/requests_per_min seconds apart and retry 429/503 errors."""

    def __init__(
        self,
        requests_per_min: float,
        max_retries: int = 6,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        if requests_per_min <= 0:
            raise ValueError("requests_per_min must be positive")
        self.min_interval = 60.0 / requests_per_min
        self.max_retries = max_retries
        self._sleep = sleep
        self._clock = clock
        self._last = None
        self.request_count = 0
        self.retry_count = 0

    def _wait_turn(self):
        if self._last is not None:
            wait = self.min_interval - (self._clock() - self._last)
            if wait > 0:
                self._sleep(wait)
        self._last = self._clock()

    def wrap(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(*args, **kwargs):
            for attempt in range(self.max_retries + 1):
                self._wait_turn()
                self.request_count += 1
                try:
                    return fn(*args, **kwargs)
                except Exception as exc:  # noqa: BLE001 - provider SDKs raise many types
                    msg = str(exc)
                    transient = any(code in msg for code in ("429", "503", "overloaded"))
                    daily_quota = "per day" in msg.lower() or "perday" in msg.lower()
                    if not transient or daily_quota or attempt == self.max_retries:
                        raise
                    self.retry_count += 1
                    match = re.search(r"retry in ([0-9.]+)s", msg)
                    self._sleep(float(match.group(1)) + 1 if match else min(60, 10 * (attempt + 1)))
        return wrapped


def install_throttle(agent, requests_per_min: float, **kwargs) -> RequestThrottle:
    """Wrap the provider client's request method so EVERY API request is throttled."""
    throttle = RequestThrottle(requests_per_min, **kwargs)
    if agent.provider == "gemini":
        agent.client.models.generate_content = throttle.wrap(agent.client.models.generate_content)
    elif agent.provider == "openai":
        agent.client.chat.completions.create = throttle.wrap(agent.client.chat.completions.create)
    elif agent.provider == "anthropic":
        agent.client.messages.create = throttle.wrap(agent.client.messages.create)
    return throttle
