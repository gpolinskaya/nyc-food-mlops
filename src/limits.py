"""Лимиты агента. Значения из плана; бюджет токенов уточним после базового Eval."""
# UsageLimits - встроенный класс Pydantic AI, предназначенный для ограничения использования ресурсов в рамках выполнения агента
from pydantic_ai.usage import UsageLimits

MAX_LLM_REQUESTS = 10      # не более 10 обращений к LLM
MAX_TOOL_CALLS = 20        # не более 20 вызовов инструментов
MAX_TOOL_RETRIES = 2       # не более двух повторов ошибочного вызова инструмента
MAX_OUTPUT_RETRIES = 3     # не более трех исправлений итогового ответа после проверки
MAX_TOTAL_TOKENS = 200000  # суммарный бюджет запроса, не размер контекста
# 95% успешных запусков V2.3 укладываются в 37 тыс. входных токенов; лимит оставлен как защита.
# Готовый итоговый ответ при превышении не теряется (см. salvage_final в agent.py).
MAX_OUTPUT_TOKENS = 4096  # максимум генерации за один ответ модели
MAX_APPROVAL_ROUNDS = 5
MAX_APPROVAL_CALLS = 10

USAGE_LIMITS = UsageLimits(request_limit=MAX_LLM_REQUESTS,
                           tool_calls_limit=MAX_TOOL_CALLS,
                           total_tokens_limit=MAX_TOTAL_TOKENS)
