"""
Трейсы: для каждого запуска сохраняем в traces/ JSON-файл со всеми шагами агента.
"""

import json
from uuid import uuid4
from datetime import datetime
from pathlib import Path

from pydantic_ai.messages import ModelResponse, ThinkingPart

TRACES_DIR = Path(__file__).resolve().parent.parent / "traces"


def messages_to_steps(messages):
    """Превращаем историю сообщений Pydantic AI в простой список шагов."""
    steps = []
    for msg in messages:
        for part in msg.parts:
            kind = part.part_kind  # тип шага: user-prompt, tool-call, tool-return, text ...
            step = {"kind": kind, "time": str(getattr(part, "timestamp", "") or "")}
            if kind in ("tool-call", "tool-return", "retry-prompt"):
                step["tool_call_id"] = getattr(part, "tool_call_id", None)
            if kind == "tool-call":
                step["tool"] = part.tool_name
                try:
                    step["args"] = part.args_as_dict()
                except (ValueError, TypeError):
                    step["args"] = {"invalid_args": True}
            elif kind in ("tool-return", "retry-prompt"):
                step["tool"] = getattr(part, "tool_name", None)
                step["content"] = str(part.content)[:3000]
                if kind == "tool-return" and getattr(part, "retry", False):
                    step["retry"] = True  # замечание модели (ошибка аргументов или проверки ответа)
                if kind == "tool-return" and isinstance(part.content, dict):
                    step["tool_blocked"] = bool(part.content.get("repeated_call") or part.content.get("recovery_mode"))
                    step["tool_success"] = (not step["tool_blocked"] and not getattr(part, "retry", False)
                                            and "error" not in part.content and not part.content.get("errors")
                                            and part.content.get("status") not in ("rejected", "not_found"))
                    if isinstance(part.content.get("gmap_id"), str):
                        step["gmap_id"] = part.content["gmap_id"]
            elif kind in ("user-prompt", "text"):
                step["content"] = str(part.content)[:3000]
            elif kind == "thinking":
                step["content"] = str(part.content)[:2000]
                step["chars"] = len(part.content or "")
            else:
                continue
            steps.append(step)
        if isinstance(msg, ModelResponse):
            # finish_reason "length" означает обрыв генерации на max_tokens.
            steps.append({"kind": "llm-usage", "input_tokens": msg.usage.input_tokens,
                          "output_tokens": msg.usage.output_tokens, "finish_reason": msg.finish_reason,
                          "tool_calls_in_response": sum(p.part_kind == "tool-call" for p in msg.parts),
                          "thinking_chars": sum(len(p.content or "") for p in msg.parts
                                                if isinstance(p, ThinkingPart))})
    return steps


def save_trace(record: dict) -> Path:
    """Сохранить трейс одного запуска. Возвращает путь к файлу."""
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = TRACES_DIR / f"trace_{stamp}_{uuid4().hex[:8]}.json"
    temp = path.with_suffix(".tmp")
    try:
        temp.write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path

