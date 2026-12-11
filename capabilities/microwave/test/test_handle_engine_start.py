"""The handle model's start: a robot with no engine gets one built and the model switched to it, a robot with one
builds nothing, and a build that fails leaves the weights on torch with no engine behind. Ultralytics and TensorRT
are stand-ins: no GPU here."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

spec = importlib.util.spec_from_file_location(
    "handle_model_start_under_test", Path(__file__).parents[1] / "microwave" / "handle_model.py"
)
handle_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(handle_model)


@pytest.fixture
def stack(monkeypatch, tmp_path):
    """Stand-in tensorrt and ultralytics, weights on disk, an empty engine directory, the warm-up a bare load."""
    state = SimpleNamespace(export_fails=False, engine_runs=True, published_at_first_run=None)

    def yolo(path, task=None):
        model = Mock(path=path, task=task)

        def export(**kwargs):
            if state.export_fails:
                raise RuntimeError("no room on the disk")
            exported = Path(path).with_suffix(".engine")
            exported.write_bytes(b"engine")
            return str(exported)

        model.export.side_effect = export
        if Path(path).suffix == ".engine":

            def predict(*args, **kwargs):
                if state.published_at_first_run is None:
                    state.published_at_first_run = handle_model.engine_path(state.engines, state.weights).is_file()
                if not state.engine_runs:
                    raise RuntimeError("built for another GPU")
                return [Mock(masks=None)]

            model.predict.side_effect = predict
        return model

    ultralytics = SimpleNamespace(__version__="8.4.174", YOLO=Mock(side_effect=yolo))
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(__version__="10.3.0"))
    monkeypatch.setitem(sys.modules, "ultralytics", ultralytics)
    state.weights = tmp_path / "handle.pt"
    state.weights.write_bytes(b"weights")
    state.engines = tmp_path / "engines"
    monkeypatch.setattr(handle_model, "_MODELS", {})
    monkeypatch.setattr(handle_model, "WEIGHTS_PATH", str(state.weights))
    monkeypatch.setattr(handle_model, "ENGINE_AT", str(state.engines))
    monkeypatch.setattr(handle_model, "warm", lambda log=print: handle_model.load(log))
    state.yolo = ultralytics.YOLO
    return state


def test_no_engine_yet_is_built_and_the_model_switched_to_it(stack):
    log = Mock()
    handle_model.start(log)
    engine = handle_model.engine_path(stack.engines, stack.weights)
    assert engine.is_file() and "switched to" in log.call_args.args[0]
    assert list(handle_model._MODELS) == [engine]  # the weights on torch are let go
    assert handle_model.load(Mock()).path == str(engine)
    built = stack.yolo.call_count
    handle_model.start(Mock())  # the next start: the engine is there, nothing is built
    assert stack.yolo.call_count == built


def test_a_failed_build_leaves_the_weights_on_torch(stack):
    stack.export_fails = True
    log = Mock()
    handle_model.start(log)
    assert "staying on torch" in log.call_args.args[0]
    assert handle_model.load(Mock()).path == str(stack.weights)
    assert not list(stack.engines.glob("*.engine"))


def test_no_engine_directory_or_no_tensorrt_builds_nothing(stack, monkeypatch):
    monkeypatch.setattr(handle_model, "ENGINE_AT", "")
    handle_model.start(Mock())
    monkeypatch.setattr(handle_model, "ENGINE_AT", str(stack.engines))
    monkeypatch.setitem(sys.modules, "tensorrt", None)  # importing it raises ImportError
    handle_model.start(Mock())
    assert not stack.engines.exists() and list(handle_model._MODELS) == [stack.weights]


def test_the_engine_runs_once_before_it_is_published(stack):
    handle_model.start(Mock())
    assert stack.published_at_first_run is False  # a look meanwhile finds the weights, never an untried engine


def test_an_engine_that_builds_but_does_not_run_is_never_published(stack):
    stack.engine_runs = False
    log = Mock()
    handle_model.start(log)
    assert "staying on torch" in log.call_args.args[0]
    assert stack.published_at_first_run is False and not list(stack.engines.glob("*.engine"))
    assert handle_model.load(Mock()).path == str(stack.weights)
