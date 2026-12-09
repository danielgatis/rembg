import importlib
import threading
from unittest import mock

s_command = importlib.import_module("rembg.commands.s_command")

TIMEOUT = 10


class FakeSession:
    def __init__(self, model_name, **kwargs):
        self.model_name = model_name
        self.kwargs = kwargs


class SlowBuilder:
    """A new_session stand-in that blocks until released, recording concurrency."""

    def __init__(self, fail=False):
        self.release = threading.Event()
        self.fail = fail
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def __call__(self, model_name, **kwargs):
        with self._lock:
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            assert self.release.wait(TIMEOUT)
            if self.fail:
                raise RuntimeError("build failed")
            return FakeSession(model_name, **kwargs)
        finally:
            with self._lock:
                self.active -= 1


def _run(cache, requests):
    results = [None] * len(requests)
    errors = [None] * len(requests)

    def worker(i, model, kwargs):
        try:
            results[i] = cache.get(model, kwargs)
        except BaseException as e:
            errors[i] = e

    threads = [
        threading.Thread(target=worker, args=(i, model, kwargs))
        for i, (model, kwargs) in enumerate(requests)
    ]
    for t in threads:
        t.start()
    return threads, results, errors


def _wait_until(predicate):
    done = threading.Event()
    for _ in range(TIMEOUT * 100):
        if predicate():
            return
        done.wait(0.01)
    raise AssertionError("condition not reached")


def test_concurrent_misses_for_one_key_share_a_single_build():
    builder = SlowBuilder()
    cache = s_command._SessionCache(8)

    with mock.patch.object(s_command, "new_session", builder):
        threads, results, errors = _run(cache, [("u2net", {})] * 6)
        _wait_until(lambda: builder.calls == 1 and len(cache._pending) == 1)
        builder.release.set()
        for t in threads:
            t.join(TIMEOUT)

    assert errors == [None] * 6
    assert builder.calls == 1
    assert all(r is results[0] for r in results)


def test_concurrent_builds_are_capped_at_max_sessions():
    builder = SlowBuilder()
    cache = s_command._SessionCache(2)
    requests = [("u2net", {"model_path": f"/m/{i}"}) for i in range(6)]

    with mock.patch.object(s_command, "new_session", builder):
        threads, results, errors = _run(cache, requests)
        _wait_until(lambda: builder.active == 2 and len(cache._pending) == 6)
        assert builder.max_active == 2
        builder.release.set()
        for t in threads:
            t.join(TIMEOUT)

    assert errors == [None] * 6
    assert builder.calls == 6
    assert builder.max_active == 2
    assert len(cache._sessions) == 2


def test_failed_build_reaches_every_waiter_and_is_retried():
    builder = SlowBuilder(fail=True)
    cache = s_command._SessionCache(8)

    with mock.patch.object(s_command, "new_session", builder):
        threads, results, errors = _run(cache, [("u2net", {})] * 3)
        _wait_until(lambda: builder.calls == 1 and len(cache._pending) == 1)
        builder.release.set()
        for t in threads:
            t.join(TIMEOUT)

        assert all(isinstance(e, RuntimeError) for e in errors)
        assert builder.calls == 1
        assert not cache._pending
        assert not cache._sessions

        builder.fail = False
        session = cache.get("u2net", {})

    assert isinstance(session, FakeSession)
    assert builder.calls == 2


def test_cached_session_is_reused_without_building():
    built = []

    def fake_new_session(model_name, **kwargs):
        session = FakeSession(model_name, **kwargs)
        built.append(session)
        return session

    cache = s_command._SessionCache(8)
    with mock.patch.object(s_command, "new_session", fake_new_session):
        first = cache.get("u2net", {})
        second = cache.get("u2net", {})

    assert first is second
    assert len(built) == 1
