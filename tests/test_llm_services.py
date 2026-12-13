import json
from io import BytesIO

import pytest

from backend.brain import planning
from backend.brain.llm_services import service_options
from backend.brain.primitive_planning import (
    OpenRouterVisualProvider,
    primitive_provider,
)


def test_service_availability_reports_only_public_configuration(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-secret")
    monkeypatch.delenv("DeepseekApikey", raising=False)
    monkeypatch.setenv("ESAR_OPENROUTER_MODEL", "vendor/vision")
    options = {s["id"]: s for s in service_options()}
    assert options["openrouter"]["available"]
    assert not options["deepseek"]["available"]
    assert options["openrouter"]["default_model"] == "vendor/vision"
    assert options["openrouter"]["key_env"] == "OPENROUTER_API_KEY"
    assert "router-test-secret" not in json.dumps(options)


def test_openrouter_wire_request_keeps_images_history_and_its_own_credentials(
    monkeypatch,
):
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-secret")
    monkeypatch.setenv("ESAR_OPENROUTER_MODEL", "vendor/vision")
    monkeypatch.setenv("DeepseekApikey", "different-deepseek-key")
    monkeypatch.setenv("ESAR_LLM_BASE_URL", "https://unrelated.invalid")
    monkeypatch.setenv("ESAR_LLM_API_KEY", "different-generic-key")
    captured = []
    command = dict(
        schema_version=2,
        command_id="test",
        vehicle_id="Drone0",
        candidate_id="candidate",
        based_on_observation="a" * 32,
        action="AIM_AND_CAPTURE",
        args=dict(yaw_deg=0, pitch_deg=-60),
    )

    def respond(request, **kwargs):
        captured.append(request)
        return BytesIO(
            json.dumps(
                dict(choices=[dict(message=dict(content=json.dumps(command)))])
            ).encode()
        )

    monkeypatch.setattr(planning, "urlopen", respond)
    provider = primitive_provider("openrouter", deepseek=True)
    assert isinstance(provider, OpenRouterVisualProvider)
    image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+j2ioAAAAASUVORK5CYII="
    context = dict(
        capabilities=dict(protocol_version=2),
        review_history=[
            dict(action="MOVE_TO_VIEWPOINT", result="previous observation")
        ],
    )
    result = provider.decide(context, [dict(image_url=image)])
    assert result.action == "AIM_AND_CAPTURE"
    request = captured[0]
    assert request.full_url == "https://openrouter.ai/api/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer router-test-secret"
    body = json.loads(request.data)
    assert body["model"] == "vendor/vision"
    assert "thinking" not in body
    assert body["response_format"] == dict(type="json_object")
    user = body["messages"][1]["content"]
    assert json.loads(user[0]["text"])["review_history"] == context["review_history"]
    assert user[1]["image_url"]["url"] == image
    assert "router-test-secret" not in request.data.decode()


def test_openrouter_does_not_fall_back_to_other_services_keys(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("OpenRouterKey", "obsolete-key")
    monkeypatch.setenv("DeepseekApikey", "different-key")
    monkeypatch.setenv("ESAR_LLM_API_KEY", "generic-key")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        primitive_provider("openrouter")


def test_openrouter_requires_its_own_model_setting(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-secret")
    monkeypatch.delenv("ESAR_OPENROUTER_MODEL", raising=False)
    monkeypatch.setenv("ESAR_LLM_MODEL", "unrelated-model")
    with pytest.raises(ValueError, match="模型 ID"):
        primitive_provider("openrouter")
