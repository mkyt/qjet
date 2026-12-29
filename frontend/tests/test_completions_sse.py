"""Streaming /v1/completions handles mid-stream ApiError as an SSE error event rather than raw HTTP headers."""

import http.client
import json
import pathlib
import sys
import threading
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import server  # noqa: E402


def test_completions_stream_api_error_stays_valid_sse(monkeypatch):
    monkeypatch.setattr(server, "API_KEY", None)

    class FailingGen:
        def __init__(self, *_, **__):
            self.rid = "req-1234"
            self.finish = None
            self.usage = {}
            self.timing_fields = {}

        def __iter__(self):
            yield "hello"
            raise server.ApiError(503, "engine restarting", kind="server_error")

    monkeypatch.setattr(server, "Generation", FailingGen)
    srv_obj = types.SimpleNamespace(
        engine=types.SimpleNamespace(on_demand="ok", refused=None), resolved=None, switches=lambda: False,
        local=threading.local(),
        enter=lambda _model: None,
        gate=server.switching.Gate(),
        model_gen=0,
        max_tokens=4096,
        vocab=100,
        defaults=dict(server.DEFAULTS),
        tok=None,
        model="test-model",
        model_id="test-model",
        encode=lambda s: [1, 2, 3],
        limit=lambda n: 4096 - n,
        constrain=lambda *_, **__: None,
    )
    monkeypatch.setattr(server.Handler, "srv", srv_obj, raising=False)
    httpd = server.HTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
        body = json.dumps({"model": "test-model", "prompt": "hi", "stream": True}).encode()
        conn.request("POST", "/v1/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        conn.close()
    finally:
        httpd.shutdown()

    assert resp.status == 200
    assert "text/event-stream" in resp.getheader("Content-Type", "")
    assert "HTTP/1.1" not in raw
    lines = [ln for ln in raw.splitlines() if ln.startswith("data: ")]
    assert len(lines) == 3
    first = json.loads(lines[0][6:])
    err = json.loads(lines[1][6:])
    assert first["choices"][0]["text"] == "hello"
    assert err["error"]["code"] == 503 and err["error"]["message"] == "engine restarting"
    assert lines[2] == "data: [DONE]"
