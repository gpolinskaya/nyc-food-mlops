"""
Проверка связи с сервером LLM из .env и список доступных моделей.

Запуск:
    python scripts/check_llm.py
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
client = OpenAI(base_url=os.getenv("LLM_BASE_URL"), api_key=os.getenv("LLM_API_KEY"))

print("Модели на сервере:")
for m in client.models.list().data:
    print("   ", m.id)

model = os.getenv("LLM_MODEL", "qwen3.6-27b")
if not model or model.startswith("впишите"):
    print("\nВпишите одно из названий выше в LLM_MODEL в файле .env и запустите скрипт еще раз.")
    raise SystemExit

# Агенту нужен вызов инструментов (tool calling). Проверяем, умеет ли модель это.
tool = {"type": "function", "function": {
    "name": "search_venues", "description": "Найти заведения в районе",
    "parameters": {"type": "object", "properties": {"borough": {"type": "string"}}, "required": ["borough"]}}}
reply = client.chat.completions.create(
    model=model, tools=[tool],
    messages=[{"role": "user", "content": "Найди кафе в Бруклине. Используй инструмент."}])
msg = reply.choices[0].message
if msg.tool_calls:
    call = msg.tool_calls[0].function
    print(f"\nВызов инструментов работает: {call.name}({call.arguments})")
else:
    print("\nМодель ответила текстом, без вызова инструмента:", (msg.content or "")[:300])
    print("Для агента нужна модель с поддержкой tool calling.")
print("Токенов:", reply.usage)
