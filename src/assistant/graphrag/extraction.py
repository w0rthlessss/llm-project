"""Извлечение сущностей и связей из чанка. Требование FR-1."""

from pydantic import BaseModel, ValidationError
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Chunk, ExtractionResult, EXTRACTION_SCHEMA, ENTITY_TYPES, RELATION_SIGNATURES, Entity, Relation
from assistant.infra.config import vocabulary
from assistant.infra.grounding import canonical_name, find_codes, find_names

DIRECTIONS = "\n".join(
    f"{subject} -{relation}-> {obj}"
    for relation, (subject, obj) in RELATION_SIGNATURES.items()
)

EXAMPLE = """
Текст: Деталь P-1042 заменена на P-1042B.
Ответ:
{
  "entities": [
    {"type": "Part", "name": "P-1042"},
    {"type": "Part", "name": "P-1042B"}
  ],
  "relations": [
    {
      "subject_type": "Part", "subject": "P-1042",
      "type": "REPLACED_BY",
      "object_type": "Part", "object": "P-1042B"
    }
  ]
}

Текст:
В BZ-110 установлены следующие узлы.
- контроллер – деталь P-2022, поставщик «АвтоматикаСевер»
Ответ:
{
  "entities": [
    {"type": "Model", "name": "BZ-110"},
    {"type": "Part", "name": "P-2022"},
    {"type": "Component", "name": "контроллер"},
    {"type": "Supplier", "name": "АвтоматикаСевер"}
  ],
  "relations": [
    {
      "subject_type": "Model", "subject": "BZ-110", "type": "HAS_PART",
      "object_type": "Part", "object": "P-2022"
    },
    {
      "subject_type": "Part", "subject": "P-2022", "type": "IS_A",
      "object_type": "Component", "object": "контроллер"
    },
    {
      "subject_type": "Part", "subject": "P-2022", "type": "SUPPLIED_BY",
      "object_type": "Supplier", "object": "АвтоматикаСевер"
    }
  ]
}
""".strip()

class RawEntity(BaseModel):
    type: str
    name: str


class RawRelation(BaseModel):
    subject_type: str
    subject: str
    type: str
    object_type: str
    object: str


class RawExtraction(BaseModel):
    entities: list[RawEntity]
    relations: list[RawRelation]

def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """
    # TODO: запрос к модели, разбор JSON, проверки по тексту чанка и словарю
    
    result = ExtractionResult(chunk_id=chunk.chunk_id, doc_id = chunk.doc_id)
    
    messages = [
        {
            "role": "system",
            "content": (
                "Извлекай только сущности и связи, явно указанные в тексте. "
                "Добавь оба конца каждой связи в список сущностей.\n"
                "Обработай каждую строку состава оборудования. Модель возьми из заголовка или вводной строки. "
                "Для каждой строки свяжи модель с указанной деталью через HAS_PART, деталь с узлом через IS_A "
                "и деталь с поставщиком через SUPPLIED_BY, если он указан.\n"
                f"Типы сущностей: {', '.join(ENTITY_TYPES)}.\n"
                f"Допустимые направления связей:\n{DIRECTIONS}\n\n{EXAMPLE}"
            ),
        },
        {"role": "user", "content": chunk.text},
    ]
    
    for attempt in range(2):
        response = llm.chat(messages=messages, json_schema=EXTRACTION_SCHEMA, max_tokens=4096)

        try:
            raw = RawExtraction.model_validate_json(response.content, strict=True)
            valid_types = all(item.type in ENTITY_TYPES for item in raw.entities) and all(
                item.type in RELATION_SIGNATURES
                and item.subject_type in ENTITY_TYPES
                and item.object_type in ENTITY_TYPES
                for item in raw.relations
            )
            if(valid_types):
                break
        except ValidationError:
            pass

        if attempt == 0:        
            messages.append({"role": "user", "content": "Повтори извлечение и верни JSON строго по схеме."})
    else:
        return result
    
    names = vocabulary()
    chunk_codes = set(find_codes(chunk.text))
    chunk_names = set(find_names(chunk.text, names))

    def checked_entity(kind: str, text: str) -> Entity | None:
        name = canonical_name(kind, text, names)
        if(name is None):
            return None
        if(kind not in names and name not in chunk_codes):
            return None
        return Entity(kind, name)

    entities: dict[str, Entity] = {}
    for item in raw.entities:
        entity = checked_entity(item.type, item.name)
        if(entity is None):
            result.dropped += 1
        else:
            entities[entity.node_id] = entity

    for item in raw.relations:
        subject = checked_entity(item.subject_type, item.subject)
        obj = checked_entity(item.object_type, item.object)
        if(subject is None or obj is None):
            result.dropped += 1
            continue

        missing_endpoint = any(
            entity.node_id not in entities
            and entity.name not in chunk_codes
            and (entity.type, entity.name) not in chunk_names
            for entity in (subject, obj)
        )
        if(missing_endpoint):
            result.dropped += 1
            continue

        entities[subject.node_id] = subject
        entities[obj.node_id] = obj
        result.relations.append(Relation(subject, item.type, obj))

    result.entities = list(entities.values())
    return result
    
    raise NotImplementedError("Реализуйте extract_chunk")
