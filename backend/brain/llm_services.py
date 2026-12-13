"""Named API services. Public settings never include credential values."""

import os
import re

API_SERVICES = {
    "deepseek": dict(
        name="DeepSeek 官网",
        base_url="https://api.deepseek.com",
        key_env="DeepseekApikey",
        model_env="ESAR_DEEPSEEK_MODEL",
        default_model="deepseek-flash",
    ),
    "openrouter": dict(
        name="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        key_env="OPENROUTER_API_KEY",
        model_env="ESAR_OPENROUTER_MODEL",
        default_model="",
    ),
}


def service_options():
    return [
        dict(
            id=service,
            name=config["name"],
            key_env=config["key_env"],
            available=bool(os.getenv(config["key_env"], "").strip()),
            default_model=os.getenv(config["model_env"], "").strip()
            or config["default_model"],
        )
        for service, config in API_SERVICES.items()
    ]


def validate_model_id(value):
    value = value.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}", value):
        raise ValueError("请填写有效的模型 ID。")
    return value


def service_model(service, model=None):
    config = API_SERVICES[service]
    value = (
        model if model is not None else os.getenv(config["model_env"], "").strip()
    ) or config["default_model"]
    if not value:
        raise ValueError(f"请为 {config['name']} 填写有效的模型 ID。")
    return validate_model_id(value)


def service_credentials(service):
    config = API_SERVICES[service]
    key = os.getenv(config["key_env"], "").strip()
    if not key:
        raise ValueError(f"{config['key_env']} is missing from the current environment")
    return dict(base_url=config["base_url"], model=service_model(service), api_key=key)
