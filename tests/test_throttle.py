"""Tests for per-request throttling."""

from types import SimpleNamespace as NS

import pytest

from pm_agent_evals.agent import ProcessMiningAgent
from pm_agent_evals.throttle import RequestThrottle, install_throttle


class FakeTime:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def clock(self):
        return self.now

    def sleep(self, s):
        self.sleeps.append(s)
        self.now += s


def test_requests_are_spaced():
    t = FakeTime()
    throttle = RequestThrottle(requests_per_min=6, sleep=t.sleep, clock=t.clock)  # 10 s apart
    fn = throttle.wrap(lambda: "ok")
    for _ in range(3):
        assert fn() == "ok"
    assert throttle.request_count == 3
    assert t.sleeps == [10.0, 10.0]


def test_retries_transient_then_succeeds():
    t = FakeTime()
    throttle = RequestThrottle(requests_per_min=60, sleep=t.sleep, clock=t.clock)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("503 UNAVAILABLE high demand")
        return "ok"

    assert throttle.wrap(flaky)() == "ok"
    assert throttle.retry_count == 2


def test_daily_quota_and_other_errors_are_not_retried():
    t = FakeTime()
    throttle = RequestThrottle(requests_per_min=60, sleep=t.sleep, clock=t.clock)

    def daily():
        raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded per day")

    with pytest.raises(RuntimeError):
        throttle.wrap(daily)()
    assert throttle.retry_count == 0

    def boom():
        raise ValueError("bad request")

    with pytest.raises(ValueError):
        throttle.wrap(boom)()


def test_install_throttle_wraps_every_gemini_request():
    t = FakeTime()
    calls = []
    client = NS(models=NS(generate_content=lambda **kw: calls.append(kw) or "resp"))
    agent = ProcessMiningAgent(provider="mock")
    agent.provider, agent.client = "gemini", client
    throttle = install_throttle(agent, 12, sleep=t.sleep, clock=t.clock)  # 5 s apart
    agent.client.models.generate_content(model="m")
    agent.client.models.generate_content(model="m")
    assert len(calls) == 2 and throttle.request_count == 2 and t.sleeps == [5.0]
