"""Tests for the Z.ai (GLM) premium cloud backend and premium-tier routing.

Covers the GLM-5.2 integration: the `zai`/`glm` backend factory and the
RoutingConfig.premium_backend override that lets the premium tier run on a
cloud model while cheap/medium stay local.
"""

import pytest

from llm_backend import ZAI_DEFAULT_URL, ZaiBackend, get_backend
from pipeline.config import Config, RoutingConfig


@pytest.fixture
def zai_key(monkeypatch):
    """Provide a dummy Z.ai key and clear any conflicting OpenAI key."""
    monkeypatch.setenv("ZAI_API_KEY", "sk-zai-test")
    monkeypatch.delenv("GLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def test_zai_backend_requires_key(monkeypatch):
    monkeypatch.delenv("ZAI_API_KEY", raising=False)
    monkeypatch.delenv("GLM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="Z.ai API key not found"):
        ZaiBackend()


def test_zai_backend_defaults_to_glm_and_zai_endpoint(zai_key):
    backend = ZaiBackend()
    assert backend.model == "glm-5.2"
    # OpenAI client should be pointed at the Z.ai endpoint, not OpenAI's.
    assert "z.ai" in str(backend._client.base_url)


def test_zai_backend_reads_glm_api_key_fallback(monkeypatch):
    monkeypatch.delenv("ZAI_API_KEY", raising=False)
    monkeypatch.setenv("GLM_API_KEY", "sk-glm-test")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    backend = ZaiBackend(model="glm-5.2")
    assert backend.model == "glm-5.2"


def test_get_backend_zai_and_glm_aliases(zai_key):
    for kind in ("zai", "glm"):
        backend = get_backend(kind, model="glm-5.2")
        assert "z.ai" in str(backend._client.base_url)


def test_zai_backend_base_url_override(zai_key):
    backend = ZaiBackend(base_url="https://api.z.ai/api/openai/v1")
    assert "openai/v1" in str(backend._client.base_url)
    # Sanity: the default constant is the paas endpoint.
    assert ZAI_DEFAULT_URL == "https://api.z.ai/api/paas/v4/"


def test_routing_config_premium_override_defaults_empty():
    cfg = RoutingConfig()
    assert cfg.premium_backend == ""
    assert cfg.premium_base_url == ""


def test_config_parses_premium_backend_override():
    config = Config.from_dict(
        {
            "routing": {
                "enabled": True,
                "premium_backend": "zai",
                "model_premium": "glm-5.2",
            }
        }
    )
    assert config.routing.premium_backend == "zai"
    assert config.routing.model_premium == "glm-5.2"
