"""Canonical surface bindings come only from the merged YAML layer (managed overlay included).

The legacy gateway.json is never a source, in either spelling, in strict or fallback mode; a YAML
layer the loader cannot process leaves no bindings rather than falling back to gateway.json's.
"""

import json

import pytest

from gateway import config_loader
from gateway.config import load_gateway_config

_BINDING = {
    "session_key": "agent:main:telegram:dm:user", "session_id": "synthetic-session",
    "telegram": {"chat_id": "chat", "chat_type": "dm", "user_id": "user", "thread_id": None},
    "buzz": {"author_ids": ["author"], "channel_ids": ["channel"]},
}


def _yaml_block(name: str, nested: bool = False) -> str:
    """``canonical_surface_bindings`` as YAML (JSON is valid YAML), top-level or under ``gateway:``."""
    body = json.dumps({"canonical_surface_bindings": {name: _BINDING}})
    return json.dumps({"gateway": json.loads(body)}) if nested else body


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _legacy(home, *, nested: bool = False) -> None:
    doc = {"canonical_surface_bindings": {"from-json": _BINDING}}
    (home / "gateway.json").write_text(json.dumps({"gateway": doc} if nested else doc), encoding="utf-8")


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_yaml_layer_supplies_the_bindings(home, strict, nested):
    (home / "config.yaml").write_text(_yaml_block("from-yaml", nested=nested), encoding="utf-8")
    _legacy(home)
    assert set(load_gateway_config(strict=strict).canonical_surface_bindings) == {"from-yaml"}


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("with_yaml", [False, True])
def test_gateway_json_never_supplies_bindings(home, strict, nested, with_yaml):
    if with_yaml:
        (home / "config.yaml").write_text("model: {default: test}\n", encoding="utf-8")
    _legacy(home, nested=nested)
    assert load_gateway_config(strict=strict).canonical_surface_bindings == {}


@pytest.mark.parametrize("strict", [False, True])
def test_managed_overlay_bindings_are_part_of_the_yaml_layer(home, monkeypatch, strict):
    from hermes_cli import managed_scope

    managed = {"canonical_surface_bindings": {"managed": _BINDING}}
    monkeypatch.setattr(managed_scope, "load_managed_config", lambda **_kw: json.loads(json.dumps(managed)))
    _legacy(home)
    assert set(load_gateway_config(strict=strict).canonical_surface_bindings) == {"managed"}


def test_unparseable_yaml_leaves_no_bindings(home):
    (home / "config.yaml").write_text("canonical_surface_bindings: [\n", encoding="utf-8")
    _legacy(home)
    assert load_gateway_config().canonical_surface_bindings == {}
    with pytest.raises(Exception):
        load_gateway_config(strict=True)


def test_a_merge_failing_after_the_bindings_were_read_leaves_none(home, monkeypatch):
    (home / "config.yaml").write_text(_yaml_block("from-yaml"), encoding="utf-8")
    _legacy(home)

    def broken(*_args, **_kwargs):
        raise ValueError("malformed platform block")

    monkeypatch.setattr(config_loader, "bridge_core_env_settings", broken)
    assert load_gateway_config().canonical_surface_bindings == {}
    with pytest.raises(ValueError):
        load_gateway_config(strict=True)
