"""Model download verification."""

import gzip
import hashlib

import pytest

from custom_components.local_voice.const import ModelFile
from custom_components.local_voice.models import ModelError, _unpack, model_ready


def _model(payload: bytes, gz: bytes) -> ModelFile:
    return ModelFile("m.bin", hashlib.sha256(gz).hexdigest(), hashlib.sha256(payload).hexdigest())


def test_unpack_verifies_and_installs(tmp_path):
    payload = b"model" * 1000
    gz = gzip.compress(payload)
    (tmp_path / "m.gz").write_bytes(gz)
    model = _model(payload, gz)
    assert not model_ready(tmp_path, model)
    _unpack(tmp_path / "m.gz", model, tmp_path / "m.bin")
    assert (tmp_path / "m.bin").read_bytes() == payload
    assert model_ready(tmp_path, model)


def test_unpack_rejects_wrong_download(tmp_path):
    gz = gzip.compress(b"evil")
    (tmp_path / "m.gz").write_bytes(gz)
    model = _model(b"good", gzip.compress(b"good"))
    with pytest.raises(ModelError):
        _unpack(tmp_path / "m.gz", model, tmp_path / "m.bin")
    assert not (tmp_path / "m.bin").exists()


def test_unpack_rejects_wrong_content(tmp_path):
    gz = gzip.compress(b"other")
    (tmp_path / "m.gz").write_bytes(gz)
    model = ModelFile("m.bin", hashlib.sha256(gz).hexdigest(), hashlib.sha256(b"good").hexdigest())
    with pytest.raises(ModelError):
        _unpack(tmp_path / "m.gz", model, tmp_path / "m.bin")
    assert not (tmp_path / "m.bin").exists() and not (tmp_path / "m.bin.part").exists()


def test_damaged_model_is_not_ready(tmp_path):
    payload = b"model"
    (tmp_path / "m.bin").write_bytes(b"modeX")
    assert not model_ready(tmp_path, _model(payload, b""))
