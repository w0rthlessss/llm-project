"""Инструменты агента. Требование FR-6."""

import re
from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ("Москва", "Санкт-Петербург", "Казань", "Новосибирск")
PART_ID_PATTERN = r"^P-[0-9]{4}[A-Z]?$"
PART_ID_ERROR = "Укажите номер детали в формате P-1042 или P-1042B."
WAREHOUSE_ERROR = f"Укажите склад из списка: {', '.join(WAREHOUSES)}."


def _tool_schema(name: str, description: str, **properties: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


QUESTION = {"type": "string", "description": "Вопрос на русском языке", "minLength": 1}
PART_ID = {"type": "string", "description": "Номер детали, например P-1042B", "pattern": PART_ID_PATTERN}
WAREHOUSE = {"type": "string", "enum": list(WAREHOUSES)}

# Описания пяти инструментов в формате function calling:
# search_knowledge, summarize_topic, check_stock, get_price, create_service_order.
# TODO: заполните список. У параметра warehouse четыре склада задаются перечислением.

TOOL_SCHEMAS: list[dict] = [
    _tool_schema(
        "search_knowledge",
        "Найди факты о конкретной модели, ошибке, детали или её замене в базе знаний.",
        question=QUESTION,
    ),
    _tool_schema("summarize_topic", "Ответь на обзорный вопрос по сводкам сообществ.", question=QUESTION),
    _tool_schema("check_stock", "Узнай остаток детали на указанном складе.", part_id=PART_ID, warehouse=WAREHOUSE),
    _tool_schema("get_price", "Узнай цену детали в рублях.", part_id=PART_ID),
    _tool_schema(
        "create_service_order",
        "Создай сервисный заказ детали в указанном количестве для модели оборудования.",
        part_id=PART_ID,
        warehouse=WAREHOUSE,
        qty={"type": "integer", "minimum": 1, "description": "Количество деталей"},
        model={"type": "string", "minLength": 1, "description": "Модель оборудования, например AR-210"},
    ),
]


def _valid_part_id(part_id: str) -> bool:
    if not isinstance(part_id, str):
        return False

    match = re.fullmatch(PART_ID_PATTERN, part_id)
    return match is not None


def _erp_call(method: Callable[..., dict], *args) -> dict:
    try:
        return method(*args)
    
    except ErpNotFound as exc:
        return {"error": f"Данные в ERP не найдены: {exc}"}
    
    except ErpRejected as exc:
        return {"error": f"ERP отклонила запрос: {exc}"}


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь.

    Функция проверяет свои аргументы до обращения к ERP: склад из списка, номер детали вида P-1042
    или P-1042B, количество больше нуля. При ошибке возвращает {"error": "..."} и ничего не выполняет.
    `ErpNotFound` и `ErpRejected` превращаются в {"error": "..."} с разным текстом, чтобы исходы
    оставались различимыми. `ErpUnavailable` передаётся дальше: повторы делает агент (FR-8).
    """
    # TODO: пять функций поверх local_search, global_search и клиента ERP
    
    def search_knowledge(question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "Укажите вопрос для поиска по базе знаний."}
        
        result = local_search(question, kb, llm)
        return {"answer": result.text, "facts": result.facts, "sources": result.sources, "refused": result.refused}

    def summarize_topic(question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "Укажите обзорный вопрос по базе знаний."}
        
        result = global_search(question, kb, llm)
        return {"answer": result.text, "sources": result.sources, "refused": result.refused}

    def check_stock(part_id: str, warehouse: str) -> dict:
        if not _valid_part_id(part_id):
            return {"error": PART_ID_ERROR}
        
        if warehouse not in WAREHOUSES:
            return {"error": WAREHOUSE_ERROR}
        
        return _erp_call(erp.get_stock, part_id, warehouse)

    def get_price(part_id: str) -> dict:
        if not _valid_part_id(part_id):
            return {"error": PART_ID_ERROR}
        
        return _erp_call(erp.get_price, part_id)

    def create_service_order(part_id: str, warehouse: str, qty: int, model: str) -> dict:
        if not _valid_part_id(part_id):
            return {"error": PART_ID_ERROR}
        
        if warehouse not in WAREHOUSES:
            return {"error": WAREHOUSE_ERROR}
        
        if type(qty) is not int or qty <= 0:
            return {"error": "Количество деталей должно быть целым числом больше нуля."}
        
        if not isinstance(model, str) or not model.strip():
            return {"error": "Укажите модель оборудования для заказа."}
        
        return _erp_call(erp.create_order, part_id, warehouse, qty, model)

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }

    # raise NotImplementedError("Реализуйте build_tools")

