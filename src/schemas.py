"""
Схема итогового ответа агента.

Модель обязана вернуть ответ именно в такой структуре. Pydantic проверяет типы,
поэтому ответ можно автоматически проверять в Eval.
"""

from typing import Literal
from pydantic import BaseModel, Field, ConfigDict, field_validator # библиотека Python для определения структуры данных, проверки типов, валидации и сериализации
# BaseModel - базовый класс Pydantic, от которого наследуются пользовательские модели данных
# Класс Venue определяет структуру информации об одном заведении, которое агент рекомендует пользователю
class Venue(BaseModel):
    # вводим ограничения: extra="forbid" - запрещает поля, не предусмотренные схемой
    # str_strip_whitespace=True - удаляет пробелы в начале и конце строк
    # allow_inf_nan=False -	запрещает бесконечные и неопределенные числовые значения
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    gmap_id: str = Field(min_length=1, description="Идентификатор заведения из базы") # Идентификатор заведения
    name: str = Field(min_length=1,  description="Название заведения из базы данных")
    score: float | None = Field(default=None, ge=0.0, le=1.0, description=("Персонализированная оценка M3, полученная "
            "из rank_venues или rank_candidates. None, если ранжирование не выполнялось."))
    ranking_method: Literal["B1", "B2", "M3"] | None = Field(None, description="Метод ранжирования, иначе None")
    rating_adjusted: float | None = Field(None, ge=1, le=5, description="Сглаженный рейтинг B2, не оценка M3")
    num_of_reviews: int | None = Field(None, ge=0, description="Историческое количество отзывов")
    coverage: float | None = Field(None, ge=0, le=1, description="Покрытие предпочтений M3")
    reason: str = Field(min_length=1, description="Коротко: почему заведение подходит, на каких данных основано") # Обоснование рекомендации

class VenueExport(BaseModel):
    """Параметры заведения для сохранения рекомендаций."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    gmap_id: str = Field(min_length=1, max_length=200, description="Идентификатор заведения из базы данных")
    reason: str = Field(min_length=1, max_length=2000, description="Обоснование рекомендации")

# class AgentAnswer: Текст ответа пользователю
class AgentAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    answer: str = Field(min_length=1, description="Ответ пользователю на русском языке")
    venues: list[Venue] = Field(default_factory=list, description="Рекомендованные заведения по порядку") # list[Venue] - вложенная модель Pydantic
    ranking_id: str | None = Field(None, description="Идентификатор результата ранжирования из инструмента, если использован")
    data_limitations: list[str] = Field(default_factory=list, description="Чего не хватает в данных или что нельзя утверждать")
    needs_clarification: bool = Field(False, description="True, если нужно уточнить запрос у пользователя")
    saved_file: str | None = Field(None, min_length=1,
    description="Имя файла, успешно сохраненного инструментом save_recommendations, иначе None")
    booking_ids: list[str] = Field(default_factory=list,
    description="Идентификаторы демонстрационных бронирований, успешно созданных или отмененных инструментами в рамках текущего запроса")
    @field_validator("ranking_id", "saved_file", mode="before")
    @classmethod
    def normalize_optional_identifiers(cls, value):
        # Некоторые LLM передают JSON null как строку.
        if isinstance(value, str) and value.strip().lower() in {"none", "null"}:
            return None
        return value
