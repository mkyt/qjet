"""server.api_key (QJET_API_KEY): every request but /health and the built-in pages' HTML sends the key; no engine needed."""

import http.client
import pathlib
import sys
import threading
import types
from email.message import Message

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import server  # noqa: E402


def headers(**h):
    m = Message()
    for k, v in h.items():
        m[k.replace("_", "-")] = v
    return m


def test_key_of():
    assert server.key_of(headers(Authorization="Bearer abc ")) == "abc"
    assert server.key_of(headers(Authorization="bearer abc")) == "abc"
    assert server.key_of(headers(x_api_key="xyz")) == "xyz"
    assert server.key_of(headers(Cookie="a=1; qjet_key=k%2B1; b=2")) == "k+1"
    assert server.key_of(headers(Authorization="Basic abc")) is None
    assert server.key_of(headers()) is None


def test_key_allowed(monkeypatch):
    monkeypatch.setattr(server, "API_KEY", None)
    assert server.key_allowed(headers(), "/v1/models")
    monkeypatch.setattr(server, "API_KEY", "secret")
    assert not server.key_allowed(headers(), "/v1/models")
    assert not server.key_allowed(headers(x_api_key="wrong"), "/v1/messages")
    assert server.key_allowed(headers(x_api_key="secret"), "/v1/messages")
    assert server.key_allowed(headers(Authorization="Bearer secret"), "/admin/engine")
    assert server.key_allowed(headers(Cookie="qjet_key=secret"), "/ui/stream")
    for path in ("/health", "/ui", "/chat"):
        assert server.key_allowed(headers(), path)
    for path in ("/metrics", "/ui/state", "/ui/stream", "/admin/config", "/version", "/"):
        assert not server.key_allowed(headers(), path)


@pytest.fixture
def running(monkeypatch):
    monkeypatch.setattr(server, "API_KEY", "secret")
    engine = types.SimpleNamespace(on_demand="ok", refused=None)
    monkeypatch.setattr(server.Handler, "srv", types.SimpleNamespace(engine=engine, resolved=None, switches=lambda: False, max_tokens=4096, abilities={}, enter=lambda _model: None,
                                                                         gate=server.switching.Gate(), model_cards=list, setting=lambda *_: None), raising=False)
    srv = server.HTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()


def call(port, method, path, body=None, **h):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, body=body, headers={k.replace("_", "-"): v for k, v in h.items()})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def test_http(running):
    import json
    assert call(running, "GET", "/health")[0] == 200
    assert call(running, "GET", "/v1/models")[0] == 401
    assert call(running, "GET", "/v1/models", Authorization="Bearer secret")[0] == 200
    assert call(running, "GET", "/v1/models", Cookie="qjet_key=secret")[0] == 200
    # each API answers in its own error format
    code, data = call(running, "POST", "/v1/messages", body=b"{}", Content_Type="application/json")
    assert code == 401 and json.loads(data)["error"]["type"] == "authentication_error" and json.loads(data)["type"] == "error"
    code, data = call(running, "POST", "/v1/chat/completions", body=b"{}", x_api_key="wrong")
    assert code == 401 and json.loads(data)["error"]["code"] == 401
    # (with the key, a POST goes on to the usual checks: an unknown route)
    assert call(running, "POST", "/v1/nothing", body=b"{}", x_api_key="secret")[0] == 404


def test_pages_ask_for_the_key():
    ui = pathlib.Path(server.__file__).with_name("ui")
    for page in ("index.html", "chat.html"):
        text = (ui / page).read_text(encoding="utf-8")
        assert "qjet_key=" in text and "SameSite=Strict" in text and "[#&]key=" in text, page
