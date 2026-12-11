"""The lid net's TensorRT engine: named as grab_container names the same weights' engine, loaded when it is there,
the weights on torch (and the engine to build handed back) when it is not, torch again when the engine does not
load, and a build that switches the served model. Ultralytics and TensorRT are stand-ins: no GPU here."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

CAPABILITIES = Path(__file__).parents[2]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


lid_net = module("lid_net_engine_under_test", CAPABILITIES / "box_opening/box_opening/perception/lid_net.py")


@pytest.fixture
def stack(monkeypatch, tmp_path):
    """Stand-in tensorrt and ultralytics, weights on disk, an empty engine directory. `broken`: files that do not
    predict."""
    broken = set()

    def yolo(path, task=None):
        model = Mock(path=path, task=task)

        def export(**kwargs):
            exported = Path(path).with_suffix(".engine")
            exported.write_bytes(b"engine")
            return str(exported)

        model.export.side_effect = export
        if Path(path).suffix in broken:
            model.predict.side_effect = RuntimeError("built for another GPU")
        return model

    ultralytics = SimpleNamespace(__version__="8.4.174", YOLO=Mock(side_effect=yolo))
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(__version__="10.3.0"))
    monkeypatch.setitem(sys.modules, "ultralytics", ultralytics)
    weights = tmp_path / "brim.pt"
    weights.write_bytes(b"weights v2")
    return SimpleNamespace(weights=weights, engines=tmp_path / "engines", broken=broken)


def test_the_engine_is_named_as_grab_container_names_the_same_weights_engine(stack):
    theirs = module("grab_container_brim_engine", CAPABILITIES / "grab_container/grab_container/brim_engine.py")
    assert lid_net.engine_path(stack.engines, stack.weights) == theirs.engine_path(stack.engines, stack.weights)


def test_no_engine_yet_serves_the_weights_and_the_build_switches_to_the_engine(stack):
    model, to_build = lid_net._load(stack.weights, stack.engines, Mock())
    assert model.path == str(stack.weights) and to_build == lid_net.engine_path(stack.engines, stack.weights)
    net, log = {"model": model}, Mock()
    lid_net._switch_to_engine(net, stack.weights, stack.engines, log)
    assert (net["model"].path, net["model"].task) == (str(to_build), "segment")
    assert [p.name for p in stack.engines.iterdir()] == [to_build.name]  # the scratch directory is gone
    again, to_build = lid_net._load(stack.weights, stack.engines, Mock())
    assert again.path == net["model"].path and to_build is None


def test_a_failed_build_keeps_the_weights_serving(stack):
    model, _ = lid_net._load(stack.weights, stack.engines, Mock())
    stack.broken.add(".engine")
    net, log = {"model": model}, Mock()
    lid_net._switch_to_engine(net, stack.weights, stack.engines, log)
    assert net["model"] is model and "staying on torch" in log.call_args.args[0]
    assert not list(stack.engines.glob("*.engine"))  # not loaded again at the next start: rebuilt


def test_an_engine_that_does_not_load_or_no_tensorrt_or_no_directory_means_torch(stack, monkeypatch):
    lid_net.build_engine(stack.weights, stack.engines, Mock())
    stack.broken.add(".engine")
    log = Mock()
    model, to_build = lid_net._load(stack.weights, stack.engines, log)
    assert model.path == str(stack.weights) and to_build is None and "did not load" in log.call_args.args[0]
    assert lid_net._load(stack.weights, "", Mock(side_effect=AssertionError))[0].path == str(stack.weights)
    monkeypatch.setitem(sys.modules, "tensorrt", None)  # importing it raises ImportError
    model, to_build = lid_net._load(stack.weights, stack.engines, log)
    assert model.path == str(stack.weights) and to_build is None and "no TensorRT" in log.call_args.args[0]
