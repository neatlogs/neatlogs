from neatlogs.core.otel_shutdown import shutdown_with_timeout


class _CurrentComponent:
    def __init__(self):
        self.calls = []

    def shutdown(self, timeout_millis: float = 30_000, **_kwargs):
        self.calls.append(timeout_millis)


class _LegacyComponent:
    def __init__(self):
        self.calls = 0

    def shutdown(self):
        self.calls += 1


def test_forwards_the_timeout_to_a_component_that_accepts_it():
    component = _CurrentComponent()
    shutdown_with_timeout(component, 1_500)
    assert component.calls == [1_500]


def test_calls_a_legacy_component_without_arguments():
    component = _LegacyComponent()
    shutdown_with_timeout(component, 1_500)
    assert component.calls == 1
