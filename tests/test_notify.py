"""Message rendering limits, mention safety, backends and the HTTP retry loop."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from gpu_dibs.jobs import JobStatus
from gpu_dibs.notify import (
    DISCORD_LIMIT,
    Alert,
    DeliveryError,
    DiscordWebhook,
    Dispatcher,
    Ntfy,
    SlackWebhook,
    escape_md,
    fit_code_block,
    format_duration,
    job_alert,
    post_json,
    render_discord,
)

WEBHOOK = "https://discord.com/api/webhooks/1/abc"


def crashed(**kw) -> JobStatus:
    base = dict(
        name="bert_base", user="alice", state="crashed", gpu=1, pid=1, created_at=0.0,
        started_at=100.0, ended_at=3700.0, exit_code=137,
    )
    base.update(kw)
    return JobStatus(**base)


def test_crash_alert_fits_discord_limit_and_keeps_last_lines():
    tail = [f"line {i} " + "x" * 120 for i in range(200)]
    alert = job_alert(crashed(), server="host", now=3700.0, mention=42, tail=tail)
    text = render_discord(alert)
    assert len(text) <= DISCORD_LIMIT
    assert text.startswith("<@42> ❌ **Job bert\\_base crashed (exit code 137)**")
    assert "line 199" in text and "line 0 " not in text
    assert text.count("```") == 2


def test_code_block_cannot_be_closed_early():
    block = fit_code_block(["evil ``` @everyone"], 200)
    assert block.count("```") == 2


def test_escape_md():
    assert escape_md("my_job*1") == "my\\_job\\*1"


def test_finished_alert_text():
    st = crashed(state="finished", exit_code=0)
    alert = job_alert(st, server="host", now=3700.0, gpu_label="GPU 1 (A10)")
    assert alert.kind == "job_finished"
    assert "ran 1h 0m on GPU 1 (A10)" in alert.body[0]


def test_format_duration():
    assert format_duration(45) == "45s"
    assert format_duration(8100) == "2h 15m"
    assert format_duration(90000) == "1d 1h"
    assert format_duration(None) == "?"


def test_discord_webhook_only_allows_its_own_mention():
    hook = DiscordWebhook(WEBHOOK, {"job_crashed"})
    payload = hook.payload(Alert("job_crashed", "x", mention_user_id=42))
    assert payload["allowed_mentions"] == {"parse": [], "users": ["42"]}
    with pytest.raises(ValueError):
        DiscordWebhook("https://evil.example.com/hook", {"job_crashed"})


def test_slack_and_ntfy_payloads():
    alert = Alert("job_crashed", "Job a<b> crashed", ("exit 1",), code="Traceback\nError", mention_user_id=42, at=0)
    slack = SlackWebhook("https://hooks.slack.com/services/X", {"job_crashed"}).payload(alert)
    assert "&lt;b&gt;" in slack["text"] and "<@42>" not in slack["text"]
    ntfy = Ntfy("https://ntfy.sh", "topic123", {"job_crashed"}).payload(alert)
    assert ntfy["topic"] == "topic123" and ntfy["priority"] == 4 and "Error" in ntfy["message"]


class Recorder:
    name = "rec"

    def __init__(self, events, fail=False):
        self.events = frozenset(events)
        self.sent = []
        self.fail = fail

    def send(self, alert):
        if self.fail:
            raise DeliveryError("down")
        self.sent.append(alert.kind)


def test_dispatcher_filters_and_survives_failures():
    good, bad = Recorder({"gpu_free"}), Recorder({"gpu_free", "job_crashed"}, fail=True)
    d = Dispatcher([good, bad])
    assert d.send(Alert("gpu_free", "x")) == 1
    assert d.send(Alert("job_crashed", "x")) == 0
    assert good.sent == ["gpu_free"]
    assert not d.wants("gpu_busy")


class _Handler(BaseHTTPRequestHandler):
    calls: list[dict] = []
    responses: list[tuple[int, bytes]] = []

    def do_POST(self):  # noqa: N802
        body = self.rfile.read(int(self.headers["Content-Length"]))
        _Handler.calls.append(json.loads(body))
        code, payload = _Handler.responses.pop(0)
        self.send_response(code)
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    _Handler.calls, _Handler.responses = [], []
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_port}/"
    httpd.shutdown()


def test_post_json_retries_after_rate_limit(server):
    _Handler.responses = [(429, b'{"retry_after": 0.05}'), (204, b"")]
    post_json(server, {"content": "hi"})
    assert len(_Handler.calls) == 2


def test_post_json_gives_up_on_client_error(server):
    _Handler.responses = [(400, b"bad request")]
    with pytest.raises(DeliveryError):
        post_json(server, {"content": "hi"})
    assert len(_Handler.calls) == 1
