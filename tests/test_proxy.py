import json
import logging
from io import BytesIO

import pytest

from ollama_tokeniser.proxy import (
    MAX_LOG_MESSAGE_CHARS,
    ProxyConfig,
    ProxyHandler,
    TokenizingProxy,
    bound_log_text,
    filter_tag_payload,
    host_header_is_loopback,
    origin_header_is_loopback,
    route_is_allowed,
    sanitise_log_text,
    sanitise_response_header,
    whitelisted_route_path,
)


def test_proxy_config_loads_model_mapping(tmp_path):
    path = tmp_path / "tokenizers.json"
    path.write_text(
        json.dumps({"model_tokenizers": {"model:tag": "org/tokenizer"}, "context_size": 8192})
    )

    config = ProxyConfig.from_file(path)

    assert config.model_tokenizers == {"model:tag": "org/tokenizer"}
    assert config.context_size == 8192
    assert config.local_files_only is True


def test_proxy_config_loads_builtin_catalogue(tmp_path):
    path = tmp_path / "tokenizers.json"
    path.write_text(json.dumps({"catalogue": "builtin"}))

    config = ProxyConfig.from_file(path)

    assert config.model_tokenizers["qwen2.5-coder"] == "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    assert "llava" in config.unsupported_models


def test_proxy_config_requires_mapping(tmp_path):
    path = tmp_path / "tokenizers.json"
    path.write_text('{"model_tokenizers": {}}')

    with pytest.raises(ValueError, match="enable a catalogue"):
        ProxyConfig.from_file(path)


def test_tag_filter_hides_models_without_tokenizer_mapping():
    body = json.dumps({"models": [{"name": "safe:latest"}, {"name": "unmapped:latest"}]}).encode()

    filtered = json.loads(filter_tag_payload(body, {"safe:latest": "org/safe"}))

    assert filtered == {"models": [{"name": "safe:latest"}]}


def test_tag_filter_accepts_catalogue_family_for_any_tag():
    body = json.dumps({"models": [{"name": "qwen2.5-coder:32b"}]}).encode()

    filtered = json.loads(filter_tag_payload(body, {"qwen2.5-coder": "org/tokenizer"}))

    assert filtered == {"models": [{"name": "qwen2.5-coder:32b"}]}


@pytest.mark.parametrize(
    ("method", "path"),
    [("DELETE", "/api/delete"), ("POST", "/api/pull"), ("POST", "/api/push")],
)
def test_mutating_ollama_routes_are_blocked(method, path):
    assert route_is_allowed(method, path) is False


def test_required_vscode_routes_are_allowed():
    assert route_is_allowed("GET", "/api/tags") is True
    assert route_is_allowed("POST", "/api/show") is True
    assert route_is_allowed("POST", "/api/chat") is True


def test_whitelisted_route_path_strips_query():
    assert whitelisted_route_path("POST", "/api/chat?stream=true") == "/api/chat"


def test_whitelisted_route_path_rejects_unknown_route():
    with pytest.raises(ValueError, match="not allowed"):
        whitelisted_route_path("POST", "/api/pull")


def test_sanitise_log_text_escapes_newlines():
    assert sanitise_log_text("line1\r\nline2\nline3") == "line1\\r\\nline2\\nline3"


def test_sanitise_log_text_escapes_c0_and_c1_controls():
    assert sanitise_log_text("before\x1b[2J\x7f\x85after") == "before\\x1b[2J\\x7f\\x85after"


def test_bound_log_text_truncates_to_fixed_maximum():
    bound = bound_log_text("a" * (MAX_LOG_MESSAGE_CHARS + 500))

    assert len(bound) == MAX_LOG_MESSAGE_CHARS
    assert bound.endswith(" chars]")


@pytest.mark.parametrize("length", [2049, 2127, 2140, 3027, 10000])
def test_bound_log_text_handles_truncation_count_digit_boundaries(length):
    bound = bound_log_text("a" * length)

    assert len(bound) == MAX_LOG_MESSAGE_CHARS
    prefix, suffix = bound.split("...[truncated ")
    assert suffix == f"{length - len(prefix)} chars]"


@pytest.mark.parametrize("limit", [0, 1, 10, 20])
def test_bound_log_text_respects_limits_shorter_than_suffix(limit):
    assert len(bound_log_text("a" * 100, limit)) <= limit


def test_bound_log_text_rejects_negative_limit():
    with pytest.raises(ValueError, match="cannot be negative"):
        bound_log_text("message", -1)


def test_tokenizer_loading_log_sanitises_model_on_cache_miss(monkeypatch, caplog):
    model = "qwen2.5-coder:latest\nFORGED LOG ENTRY"
    tokenizer_name = "org/tokenizer\nFORGED TOKENIZER ENTRY"
    config = ProxyConfig(model_tokenizers={"qwen2.5-coder": tokenizer_name})
    monkeypatch.setattr("ollama_tokeniser.proxy.load_tokenizer", lambda *args, **kwargs: object())
    server = TokenizingProxy(("127.0.0.1", 0), "http://127.0.0.1:11434", config)

    try:
        with caplog.at_level(logging.INFO, logger="ollama-tokeniser-proxy"):
            server.tokenizer_for(model)
    finally:
        server.server_close()

    assert "org/tokenizer\\nFORGED TOKENIZER ENTRY" in caplog.text
    assert "qwen2.5-coder:latest\\nFORGED LOG ENTRY" in caplog.text
    assert "\nFORGED LOG ENTRY" not in caplog.text
    assert "\nFORGED TOKENIZER ENTRY" not in caplog.text


def test_sanitise_response_header_drops_invalid_name():
    assert sanitise_response_header("X-Test\r\nInjected", "value") is None


def test_sanitise_response_header_removes_newlines_from_value():
    assert sanitise_response_header("X-Test", "ok\r\nInjected: bad") == (
        "X-Test",
        "okInjected: bad",
    )


def test_proxy_config_rejects_invalid_budget():
    with pytest.raises(ValueError, match="token reserves"):
        ProxyConfig(
            model_tokenizers={"model": "tokenizer"},
            context_size=100,
            reserve_tokens=100,
        )


@pytest.mark.parametrize(
    ("value", "allowed"),
    [
        ("localhost:11435", True),
        ("127.0.0.1:11435", True),
        ("[::1]:11435", True),
        ("example.com:11435", False),
    ],
)
def test_host_header_must_target_loopback(value, allowed):
    assert host_header_is_loopback(value) is allowed


@pytest.mark.parametrize(
    ("value", "allowed"),
    [
        ("http://localhost:11435", True),
        ("https://127.0.0.1:11435", True),
        ("https://example.com", False),
        ("null", False),
    ],
)
def test_origin_header_must_target_loopback(value, allowed):
    assert origin_header_is_loopback(value) is allowed


def test_read_body_rejects_negative_content_length():
    handler = ProxyHandler.__new__(ProxyHandler)
    handler.headers = {"Content-Length": "-1"}
    handler.rfile = BytesIO(b"ignored")

    with pytest.raises(ValueError, match="cannot be negative"):
        handler._read_body()


def test_log_request_strips_query_string(caplog):
    handler = ProxyHandler.__new__(ProxyHandler)
    handler.client_address = ("127.0.0.1", 11435)
    handler.command = "GET"
    handler.request_version = "HTTP/1.1"
    handler.path = "/api/tags?keep=this-out-of-logs"

    with caplog.at_level(logging.INFO, logger="ollama-tokeniser-proxy"):
        handler.log_request(200, 123)

    assert "GET /api/tags HTTP/1.1" in caplog.text
    assert "keep=this-out-of-logs" not in caplog.text
