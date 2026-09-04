"""Tests for the Lambda handler (routes, validation, API key, CORS, errors).
The model runtime and S3 store are stubbed; no real AWS or network calls."""

from __future__ import annotations

import importlib.util
import json
import os
from types import SimpleNamespace

import pytest

from networksecurity.database import feedback_repository


HANDLER_PATH = os.path.join(os.path.dirname(__file__), "..", "aws", "lambda", "handler.py")


@pytest.fixture()
def handler():
    spec = importlib.util.spec_from_file_location("handler_under_test", HANDLER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    fake_scorer = SimpleNamespace(
        score=lambda url: {
            "url": url,
            "result": 0,
            "label": "phishing",
            "confidence": 0.91,
            "phishing_probability": 0.91,
            "risk": "high",
            "tier": "full",
            "features": {"having_IP_Address": 1.0},
        },
        score_many=lambda urls: [
            {
                "url": u,
                "result": 0,
                "label": "phishing",
                "confidence": 0.91,
                "phishing_probability": 0.91,
                "risk": "high",
                "tier": "full",
                "features": {},
            }
            for u in urls
        ],
    )
    fake_runtime = SimpleNamespace(
        version="v12",
        _store=SimpleNamespace(
            production_manifest=lambda: {
                "version": "v12",
                "model": "models/v12/model_url.pkl",
                "model_full": "models/v12/model_full.pkl",
                "accuracy": 0.94,
                "precision": 0.93,
                "recall": 0.95,
                "f1": 0.94,
                "metrics": {"accuracy": 0.94},
            }
        ),
        get=lambda: (fake_scorer, "v12"),
    )
    module._runtime = lambda: fake_runtime
    module._COLD_START = True
    module._REQUEST_ID = "test-request"
    return module


def invoke(handler, method, path, body=None, headers=None, context=None):
    event = {
        "rawPath": path,
        "requestContext": {"http": {"method": method}},
        "headers": headers or {},
    }
    if body is not None:
        event["body"] = json.dumps(body)
    return handler.lambda_handler(event, context)


def test_health(handler):
    resp = invoke(handler, "GET", "/health")
    assert resp["statusCode"] == 200
    assert json.loads(resp["body"])["status"] == "ok"


def test_predict_url_single(handler):
    resp = invoke(handler, "POST", "/predict_url", {"url": "http://example.com"})
    assert resp["statusCode"] == 200
    payload = json.loads(resp["body"])
    assert payload["label"] == "phishing"
    assert payload["risk"] == "high"
    assert payload["model_version"] == "v12"


def test_api_v1_analyze_alias(handler):
    resp = invoke(handler, "POST", "/api/v1/analyze", {"url": "http://example.com"})
    assert resp["statusCode"] == 200
    assert json.loads(resp["body"])["tier"] == "full"


def test_predict_urls_batch(handler):
    resp = invoke(
        handler,
        "POST",
        "/predict_urls",
        {"urls": ["http://a.com", "http://b.com"]},
    )
    assert resp["statusCode"] == 200
    assert len(json.loads(resp["body"])["results"]) == 2


def test_invalid_input_returns_400(handler):
    resp = invoke(handler, "POST", "/predict_url", {"url": "x"})
    assert resp["statusCode"] == 400
    resp = invoke(handler, "POST", "/predict_urls", {"urls": []})
    assert resp["statusCode"] == 400


def test_api_key_required(handler, monkeypatch):
    monkeypatch.setenv("PHISHGUARD_API_KEY", "secret")
    resp = invoke(handler, "POST", "/predict_url", {"url": "http://example.com"})
    assert resp["statusCode"] == 401
    resp = invoke(
        handler,
        "POST",
        "/predict_url",
        {"url": "http://example.com"},
        headers={"x-api-key": "secret"},
    )
    assert resp["statusCode"] == 200


def test_version_endpoint(handler):
    resp = invoke(handler, "GET", "/api/v1/model/version")
    assert resp["statusCode"] == 200
    payload = json.loads(resp["body"])
    assert payload["version"] == "v12"
    assert payload["accuracy"] == 0.94


def test_options_returns_cors(handler):
    resp = invoke(handler, "OPTIONS", "/predict_url")
    assert resp["statusCode"] == 200
    assert resp["headers"]["Access-Control-Allow-Origin"] == "*"


def test_unknown_path_returns_404(handler):
    resp = invoke(handler, "GET", "/nope")
    assert resp["statusCode"] == 404


def test_feedback_dropped_when_mongo_unavailable(handler, monkeypatch):
    class FakeExtractor:
        def extract(self, url):
            return {"having_IP_Address": 1.0}

    handler._feedback_extractor = FakeExtractor()

    def boom(doc):
        raise RuntimeError("mongo down")

    monkeypatch.setattr(feedback_repository, "save_feedback", boom)
    resp = invoke(
        handler,
        "POST",
        "/feedback",
        {
            "url": "http://example.com",
            "verdict": "high",
            "label": "phishing",
            "feedback": "wrong",
        },
    )
    assert resp["statusCode"] == 200
    assert json.loads(resp["body"])["source"] == "dropped"


def test_inference_failure_returns_502(handler):
    def boom(url):
        raise RuntimeError("model corrupted")

    fake_scorer = SimpleNamespace(score=boom, score_many=lambda u: u)
    fake_runtime = SimpleNamespace(get=lambda: (fake_scorer, "v12"))
    handler._runtime = lambda: fake_runtime

    resp = invoke(handler, "POST", "/predict_url", {"url": "http://example.com"})
    assert resp["statusCode"] == 502


# ------------------------------------------------------------- trusted cache
def invoke_with_ip(handler, method, path, ip, body=None, headers=None):
    event = {
        "rawPath": path,
        "requestContext": {"http": {"method": method, "sourceIp": ip}},
        "headers": headers or {},
    }
    if body is not None:
        event["body"] = json.dumps(body)
    return handler.lambda_handler(event)


def make_fake_trusted(trusted_cache):
    import importlib

    fake = importlib.import_module("networksecurity.database.trusted_cache")

    def fake_is_trusted(ip, url):
        return (ip, url) in trusted_cache

    def fake_mark_trusted(ip, url, ttl_seconds=None):
        trusted_cache.add((ip, url))

    fake.is_trusted = fake_is_trusted
    fake.mark_trusted = fake_mark_trusted
    return fake


def test_trusted_cache_returns_legitimate_without_model(handler):
    """Once trusted, /predict_url serves 100% legitimate and never calls the model."""
    trusted = set()
    fake = make_fake_trusted(trusted)
    handler_module = handler

    # Inject the fake trusted_cache module into the handler's sys.modules
    import sys
    fake_name = "networksecurity.database.trusted_cache"
    had = sys.modules.get(fake_name)
    sys.modules[fake_name] = fake
    try:
        model_called = {"count": 0}
        scorer, version = handler_module._runtime().get()
        real_score = scorer.score
        def counting_score(url):
            model_called["count"] += 1
            return real_score(url)
        scorer.score = counting_score

        # Mark one (ip, url) pair as trusted, then predict it
        trusted.add(("10.0.0.1", "http://trusted.com"))
        resp = invoke_with_ip(handler_module, "POST", "/predict_url", "10.0.0.1",
                              {"url": "http://trusted.com"})
        payload = json.loads(resp["body"])

        assert resp["statusCode"] == 200
        assert payload["label"] == "legitimate"
        assert payload["phishing_probability"] == 0.0
        assert payload["risk"] == "low"
        assert payload["trusted"] is True
        assert model_called["count"] == 0  # model was NOT invoked

        # A different IP for the same URL is NOT trusted -> model runs
        trusted.clear()
        resp2 = invoke_with_ip(handler_module, "POST", "/predict_url", "10.0.0.2",
                               {"url": "http://trusted.com"})
        payload2 = json.loads(resp2["body"])
        assert payload2.get("trusted") is None
        assert model_called["count"] == 1
    finally:
        if had is None:
            sys.modules.pop(fake_name, None)
        else:
            sys.modules[fake_name] = had


def test_feedback_wrong_marks_trusted_for_medium_high(handler, monkeypatch):
    """Sending 'wrong' on a medium/high verdict caches the caller's IP + URL."""
    trusted = set()
    fake = make_fake_trusted(trusted)

    import sys
    fake_name = "networksecurity.database.trusted_cache"
    had = sys.modules.get(fake_name)
    sys.modules[fake_name] = fake
    try:
        class FakeExtractor:
            def extract(self, url):
                return {}
        handler._feedback_extractor = FakeExtractor()

        resp = invoke_with_ip(
            handler, "POST", "/feedback", "10.0.0.1",
            {"url": "http://bank.com", "verdict": "medium", "label": "phishing",
             "feedback": "wrong"},
        )
        assert resp["statusCode"] == 200
        assert json.loads(resp["body"])["trusted_cached"] is True
        assert ("10.0.0.1", "http://bank.com") in trusted
    finally:
        if had is None:
            sys.modules.pop(fake_name, None)
        else:
            sys.modules[fake_name] = had


def test_feedback_wrong_on_low_does_not_mark_trusted(handler, monkeypatch):
    """'wrong' on a low-risk (already safe) verdict does NOT create a cache entry."""
    trusted = set()
    fake = make_fake_trusted(trusted)

    import sys
    fake_name = "networksecurity.database.trusted_cache"
    had = sys.modules.get(fake_name)
    sys.modules[fake_name] = fake
    try:
        class FakeExtractor:
            def extract(self, url):
                return {}
        handler._feedback_extractor = FakeExtractor()

        resp = invoke_with_ip(
            handler, "POST", "/feedback", "10.0.0.1",
            {"url": "http://safe.com", "verdict": "low", "label": "legitimate",
             "feedback": "wrong"},
        )
        assert resp["statusCode"] == 200
        assert json.loads(resp["body"]).get("trusted_cached") is not True
        assert trusted == set()
    finally:
        if had is None:
            sys.modules.pop(fake_name, None)
        else:
            sys.modules[fake_name] = had
