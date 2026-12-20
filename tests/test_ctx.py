import json
import unittest
from unittest import mock

from agenticbench.ctx import ctx_limit


class _FakeResponse:
    """Resposta HTTP falsa: suporta `with` e json.load(r) via read()."""

    def __init__(self, payload):
        self._data = json.dumps(payload).encode()

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fake_urlopen(payload):
    def _urlopen(req, timeout=None):
        return _FakeResponse(payload)
    return _urlopen


class TestCtxLimit(unittest.TestCase):
    def test_select_by_model_id(self):
        # endpoint com duas entries: a do model deve vencer, não a primeira
        payload = {"data": [
            {"id": "outro-modelo", "max_model_len": 8192},
            {"id": "qwen4-35b-a3b", "max_model_len": 262144},
        ]}
        with mock.patch("urllib.request.urlopen", _fake_urlopen(payload)):
            self.assertEqual(ctx_limit("http://h:5000/v1", "qwen4-35b-a3b"), 262144)

    def test_select_by_model_id_n_ctx_key(self):
        payload = {"data": [
            {"id": "a", "n_ctx": 4096},
            {"id": "b", "n_ctx": 32768},
        ]}
        with mock.patch("urllib.request.urlopen", _fake_urlopen(payload)):
            self.assertEqual(ctx_limit("http://h:5000/v1", "b"), 32768)

    def test_fallback_first_entry_when_no_match(self):
        # model informado mas sem entry com esse id => primeira entry (comportamento antigo)
        payload = {"data": [
            {"id": "outro-modelo", "max_model_len": 8192},
            {"id": "terceiro", "max_model_len": 16384},
        ]}
        with mock.patch("urllib.request.urlopen", _fake_urlopen(payload)):
            self.assertEqual(ctx_limit("http://h:5000/v1", "nao-existe"), 8192)

    def test_fallback_first_entry_without_model(self):
        payload = {"data": [{"id": "unico", "max_model_len": 131072}]}
        with mock.patch("urllib.request.urlopen", _fake_urlopen(payload)):
            self.assertEqual(ctx_limit("http://h:5000/v1"), 131072)

    def test_metadata_n_ctx(self):
        payload = {"data": [{"id": "x", "metadata": {"n_ctx": 65536}}]}
        with mock.patch("urllib.request.urlopen", _fake_urlopen(payload)):
            self.assertEqual(ctx_limit("http://h:5000/v1", "x"), 65536)

    def test_missing_limit_raises(self):
        payload = {"data": [{"id": "x", "description": "sem campo de contexto"}]}
        with mock.patch("urllib.request.urlopen", _fake_urlopen(payload)):
            with self.assertRaises(SystemExit):
                ctx_limit("http://h:5000/v1", "x")

    def test_empty_data_raises(self):
        with mock.patch("urllib.request.urlopen", _fake_urlopen({"data": []})):
            with self.assertRaises(SystemExit):
                ctx_limit("http://h:5000/v1")


if __name__ == "__main__":
    unittest.main()