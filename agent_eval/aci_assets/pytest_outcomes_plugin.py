"""Pytest plugin that dumps per-nodeid outcomes to a JSON file."""
import json
import os


def pytest_runtest_logreport(report):
    path = os.environ.get("PYTEST_OUTCOMES_JSON")
    if not path:
        return
    data = getattr(pytest_runtest_logreport, "_data", None)
    if data is None:
        data = {}
        pytest_runtest_logreport._data = data
    if report.when == "setup" and report.outcome in ("failed", "skipped"):
        data[report.nodeid] = report.outcome
    elif report.when == "call":
        data[report.nodeid] = report.outcome


def pytest_sessionfinish(session, exitstatus):
    path = os.environ.get("PYTEST_OUTCOMES_JSON")
    if path:
        data = getattr(pytest_runtest_logreport, "_data", {})
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
