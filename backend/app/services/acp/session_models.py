from __future__ import annotations

from typing import Any


def extract_session_models(
    raw_models: dict[str, Any], config_options: list[dict[str, Any]],
) -> dict[str, Any]:
    """Normalize ACP model config options, falling back to the legacy models extension."""
    config_current: str | None = None
    config_models: dict[str, dict[str, str]] = {}
    for option in config_options:
        if not isinstance(option, dict) or option.get("id") != "model":
            continue
        raw_cur = option.get("currentValue", option.get("current_value"))
        if isinstance(raw_cur, str) and raw_cur.strip():
            config_current = raw_cur.strip()
        choices = list(option["options"]) if isinstance(option.get("options"), list) else []
        while choices:
            choice = choices.pop(0)
            if not isinstance(choice, dict):
                continue
            if isinstance(choice.get("options"), list):
                choices[0:0] = choice["options"]
                continue
            model_id = choice.get("value")
            if isinstance(model_id, str) and model_id.strip():
                model_id = model_id.strip()
                config_models[model_id] = {"id": model_id, "name": str(choice.get("name") or model_id)}

    if config_models:
        return {
            "current_model": config_current,
            "models": list(config_models.values()),
        }

    current = config_current or raw_models.get("currentModelId") or raw_models.get("current_model_id")
    models: dict[str, dict[str, str]] = {}
    available = raw_models.get("availableModels", raw_models.get("available_models", []))
    for item in available if isinstance(available, list) else []:
        if not isinstance(item, dict):
            continue
        model_id = item.get("modelId") or item.get("model_id") or item.get("id")
        if isinstance(model_id, str) and model_id.strip():
            model_id = model_id.strip()
            models[model_id] = {"id": model_id, "name": str(item.get("name") or model_id)}
    return {
        "current_model": current.strip() if isinstance(current, str) and current.strip() else None,
        "models": list(models.values()),
    }
