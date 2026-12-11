"""The ring detector's TensorRT engine: its file name follows the weights and the versions (and is the name
microwave_grab gives the same weights' engine), the loader takes the engine when it is there and the weights when
it is not, and a build leaves only the finished engine. Ultralytics and TensorRT are stand-ins: no GPU here."""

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


brim_engine = module("grab_container_brim_engine", CAPABILITIES / "grab_container/grab_container/brim_engine.py")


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


def test_engine_name_follows_the_weights_and_the_tensorrt_version(stack, monkeypatch):
    first = brim_engine.engine_path(stack.engines, stack.weights)
    assert first == brim_engine.engine_path(stack.engines, stack.weights)
    assert first.parent == stack.engines and first.name.startswith("brim-gpu-640-fp16-")
    stack.weights.write_bytes(b"weights v3")
    retrained = brim_engine.engine_path(stack.engines, stack.weights)
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(__version__="10.7.0"))
    assert len({first, retrained, brim_engine.engine_path(stack.engines, stack.weights)}) == 3


def test_the_engine_is_named_as_microwave_grab_names_the_same_weights_engine(stack):
    theirs = module("microwave_grab_brim_engine", CAPABILITIES / "microwave_grab/microwave_grab/brim_engine.py")
    ours = brim_engine.engine_path(stack.engines, stack.weights)
    assert ours == theirs.engine_path(stack.engines, stack.weights)


def test_build_leaves_only_the_engine_the_loader_then_takes(stack):
    assert brim_engine.missing(stack.weights, stack.engines) == brim_engine.engine_path(stack.engines, stack.weights)
    built = brim_engine.build(stack.weights, stack.engines, Mock())
    assert [p.name for p in stack.engines.iterdir()] == [built.name]  # the scratch directory is gone
    assert stack.weights.read_bytes() == b"weights v2"
    assert brim_engine.missing(stack.weights, stack.engines) is None
    model = brim_engine.load(stack.weights, stack.engines, Mock())
    assert (model.path, model.task) == (str(built), "segment")


def test_without_an_engine_the_weights_run_on_torch_and_the_log_says_so(stack):
    log = Mock()
    assert brim_engine.load(stack.weights, stack.engines, log).path == str(stack.weights)
    assert any("no engine" in call.args[0] for call in log.call_args_list)
    brim_engine.build(stack.weights, stack.engines, Mock())
    stack.weights.write_bytes(b"weights v4")  # retrained weights never load the old engine
    assert brim_engine.load(stack.weights, stack.engines, Mock()).path == str(stack.weights)


def test_no_tensorrt_or_no_engine_directory_means_torch_and_nothing_to_build(stack, monkeypatch):
    assert brim_engine.load(stack.weights, "", Mock()).path == str(stack.weights)
    assert brim_engine.missing(stack.weights, "") is None
    monkeypatch.setitem(sys.modules, "tensorrt", None)  # importing it raises ImportError
    log = Mock()
    assert brim_engine.load(stack.weights, stack.engines, log).path == str(stack.weights)
    assert any("no TensorRT" in call.args[0] for call in log.call_args_list)
    assert brim_engine.missing(stack.weights, stack.engines) is None


def test_an_engine_that_builds_but_does_not_load_is_removed_and_the_weights_keep_running(stack):
    from grab_container.node import Capability

    stack.broken.add(".engine")
    log = Mock()
    node = SimpleNamespace(
        cfg={"model_path": str(stack.weights), "model_engine_dir": str(stack.engines)},
        model="the weights on torch",
        get_logger=lambda: SimpleNamespace(info=log),
    )
    node._warmed = lambda model: Capability._warmed(node, model)
    Capability._build_engine(node)
    assert node.model == "the weights on torch" and "staying on torch" in log.call_args.args[0]
    assert not list(stack.engines.glob("*.engine"))  # not loaded again at the next start: rebuilt
