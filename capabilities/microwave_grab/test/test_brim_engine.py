"""The brim detector's TensorRT engine: its file name follows the weights and the versions, the loader takes the
engine when it is there and the weights when it is not, and a build leaves only the finished engine. Ultralytics
and TensorRT are stand-ins: no GPU here."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

spec = importlib.util.spec_from_file_location(
    "brim_engine", Path(__file__).parents[1] / "microwave_grab" / "brim_engine.py"
)
brim_engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(brim_engine)


@pytest.fixture
def stack(monkeypatch, tmp_path):
    """Stand-in tensorrt and ultralytics, weights on disk, an empty engine directory."""

    def yolo(path, task=None):
        model = Mock(path=path, task=task)

        def export(**kwargs):
            exported = Path(path).with_suffix(".engine")
            exported.write_bytes(b"engine")
            model.exported_with = kwargs
            return str(exported)

        model.export.side_effect = export
        return model

    ultralytics = SimpleNamespace(__version__="8.4.174", YOLO=Mock(side_effect=yolo))
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(__version__="10.3.0"))
    monkeypatch.setitem(sys.modules, "ultralytics", ultralytics)
    monkeypatch.setattr(brim_engine, "_MODELS", {})
    weights = tmp_path / "brim.pt"
    weights.write_bytes(b"weights v2")
    return SimpleNamespace(weights=weights, engines=tmp_path / "engines", yolo=ultralytics.YOLO)


def test_engine_name_follows_the_weights_and_the_tensorrt_version(stack, monkeypatch):
    first = brim_engine.engine_path(stack.engines, stack.weights)
    assert first == brim_engine.engine_path(stack.engines, stack.weights)
    assert first.parent == stack.engines and first.name.startswith("brim-gpu-640-fp16-")
    stack.weights.write_bytes(b"weights v3")
    retrained = brim_engine.engine_path(stack.engines, stack.weights)
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(__version__="10.7.0"))
    assert len({first, retrained, brim_engine.engine_path(stack.engines, stack.weights)}) == 3


def test_build_leaves_only_the_engine_the_loader_then_takes(stack):
    log = Mock()
    built = brim_engine.build(stack.weights, stack.engines, log)
    assert built == brim_engine.engine_path(stack.engines, stack.weights)
    assert [p.name for p in stack.engines.iterdir()] == [built.name]  # the scratch directory is gone
    assert stack.yolo.return_value is not None and stack.weights.read_bytes() == b"weights v2"
    model = brim_engine.load(stack.weights, stack.engines, log)
    assert (model.path, model.task) == (str(built), "segment")
    assert brim_engine.load(stack.weights, stack.engines, log) is model  # kept: one load for the node's life
    brim_engine.forget(built)
    assert brim_engine.load(stack.weights, stack.engines, log) is not model  # forgotten: loaded again


def test_without_an_engine_the_weights_run_on_torch_and_the_log_says_so(stack):
    log = Mock()
    model = brim_engine.load(stack.weights, stack.engines, log)
    assert model.path == str(stack.weights)
    assert "no engine" in log.call_args.args[0]
    stack.weights.write_bytes(b"weights v3")  # retrained weights never load the old engine
    brim_engine.build(Path(str(stack.weights)), stack.engines, Mock())
    stack.weights.write_bytes(b"weights v4")
    assert brim_engine.load(stack.weights, stack.engines, Mock()).path == str(stack.weights)


def test_no_tensorrt_or_no_engine_directory_means_torch(stack, monkeypatch):
    assert brim_engine.load(stack.weights, "", Mock(side_effect=AssertionError)).path == str(stack.weights)
    monkeypatch.setitem(sys.modules, "tensorrt", None)  # importing it raises ImportError
    monkeypatch.setattr(brim_engine, "_MODELS", {})
    log = Mock()
    assert brim_engine.load(stack.weights, stack.engines, log).path == str(stack.weights)
    assert "no TensorRT" in log.call_args.args[0]
