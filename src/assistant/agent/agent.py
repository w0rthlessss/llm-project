"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import json
import re
from collections.abc import Callable
from decimal import Decimal

from assistant.agent.tools import TOOL_SCHEMAS, WAREHOUSES
from assistant.graphrag.search import NOT_FOUND
from assistant.infra.erp_client import ErpNotFound, ErpRejected, ErpUnavailable
from assistant.infra.grounding import code_type, find_codes, normalize_code
from assistant.infra.llm import LLMClient, LLMError, LLMResponse, ToolCall, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

ORDER_TOOL = "create_service_order"
ERP_UNAVAILABLE = "Данные ERP получить не удалось."
ERP_NOT_FOUND = "Данные в ERP не найдены:"
PARAMETERS = {}
for schema in TOOL_SCHEMAS:
    function = schema["function"]
    name = function["name"]
    PARAMETERS[name] = function["parameters"]

SYSTEM = (
    "Ты ассистент сервисной службы «ПолярТех». Отвечай по-русски по сведениям из вопроса и результатов "
    "инструментов. Если нужно определить деталь по модели и ошибке, вызови search_knowledge. "
    "Для обзорных вопросов используй summarize_topic. Цены и остатки узнавай в ERP. "
    "Различай нулевой остаток, отсутствие данных и недоступность ERP. "
    "Создание заказа предлагай только по просьбе пользователя и с названным им количеством. "
    "Пиши цены в рублях, остатки в штуках. Если данных нет, ответь: «В базе знаний не найдено»."
)

#шаблоны
_NUMBER = r"[-−]?[0-9]+(?:[ \u00a0\u202f][0-9]{3})*(?:[.,][0-9]+)?"
_MARKUP = str.maketrans("", "", "*`_")
_RUBLES = r"₽|руб(?:лей|ля|ль)?\.?"
_PIECES = r"шт\.?|штук(?:а|и|у)?|единиц(?:а|ы|у)?|детал(?:ь|и|ей)"
_PRICE_LABELS = r"цен[ауеы]|стоимость|стоит|по\s+цене"
_STOCK_LABELS = r"остаток|в\s+наличии|доступно|осталось|на\s+складе"
_STOCK_AT = rf"(?:{_STOCK_LABELS})(?:\s+в\s+[а-яё-]+)?"
_ORDER_ID = re.compile(r"(?<![\w-])SO-[0-9]+(?![\w-])", re.IGNORECASE)
_ORDER_CREATED = re.compile(r"\bзаказ\s+(?:SO-[0-9]+\s+)?(?:успешно\s+)?(?:создан|оформлен)\b", re.IGNORECASE)


def _amounts(text: str, units: str, labels: str) -> set[Decimal]:
    suffix = rf"(?<![\w.,−-])({_NUMBER})\s*(?:{units})(?![а-яё])"
    part = r"(?:\s+P-[0-9]{4}[A-Z]?)?"
    prefix = rf"\b(?:{labels}){part}\s*[:–—]?\s*({_NUMBER})(?!\w|[.,][0-9]|-[0-9])"

    suffix_amounts = re.findall(suffix, text, re.IGNORECASE)
    prefix_amounts = re.findall(prefix, text, re.IGNORECASE)

    raw_amounts = suffix_amounts + prefix_amounts
    amounts = set()

    for amount in raw_amounts:
        amount = re.sub(r"\s", "", amount)
        amount = amount.replace(",", ".")
        amount = amount.replace("−", "-")

        amounts.add(Decimal(amount))

    return amounts


def _order_quantities(question: str) -> set[Decimal]:
    # Число после «на складе» описывает остаток, а не заказ.
    question = re.sub(rf"\b{_STOCK_AT}\s*[:–—]?\s*{_NUMBER}", "", question, flags=re.IGNORECASE)
    return _amounts(question, _PIECES + r"|P-[0-9]{4}[A-Z]?\b", r"количество|в\s+количестве")


def _argument_error(call: ToolCall, tools: dict[str, Callable[..., dict]]) -> str | None:
    if call.name not in PARAMETERS or call.name not in tools:
        return "Неизвестный инструмент."

    args = call.arguments
    properties = PARAMETERS[call.name]["properties"]

    if not isinstance(args, dict) or args.keys() != properties.keys():
        return f"Передайте аргументы: {', '.join(properties)}."

    for name, rule in properties.items():
        value = args[name]

        if rule["type"] == "integer":
            if type(value) is not int or value < rule["minimum"]:
                return f"Аргумент {name} должен быть целым числом больше нуля."

        else:
            error = (
                f"Некорректный аргумент {name}. "
                "Используйте формат из описания инструмента."
            )

            if not isinstance(value, str):
                return error

            if not value.strip():
                return error

            if "enum" in rule and value not in rule["enum"]:
                return error

            if "pattern" in rule:
                if not re.fullmatch(rule["pattern"], value):
                    return error

    return None


def _call_tool(tool: Callable[..., dict], args: dict) -> dict:
    for _ in range(3):
        try:
            result = tool(**args)

            if not isinstance(result, dict):
                return {"error": "Инструмент вернул результат в неверном формате."}
            
            return result
        
        except ErpUnavailable:
            continue

        except ErpNotFound as exc:
            return {"error": f"{ERP_NOT_FOUND} {exc}"}
        
        except ErpRejected as exc:
            return {"error": f"ERP отклонила запрос: {exc}"}
        
        except LLMError:
            return {"error": "Сервис модели для поиска недоступен."}
        
        except (AttributeError, KeyError, TypeError, ValueError):
            return {"error": "Инструмент не смог обработать аргументы или результат."}
        
    return {"error": ERP_UNAVAILABLE}


def _model_reply(llm: LLMClient, messages: list[dict], *, use_tools: bool = True) -> LLMResponse | None:
    tools = None

    if use_tools:
        tools = TOOL_SCHEMAS

    try:
        reply = llm.chat(messages, tools=tools)

    except (LLMError, AttributeError, KeyError, TypeError, ValueError):
        return None

    if not isinstance(reply, LLMResponse):
        return None

    if not isinstance(reply.content, str):
        return None

    if not isinstance(reply.tool_calls, list):
        return None

    for call in reply.tool_calls:
        if not isinstance(call, ToolCall):
            return None

        if not isinstance(call.name, str):
            return None

        if not isinstance(call.id, str):
            return None

    return reply


def _answer_supported(text: str, question: str, known_codes: set[str], results: list[dict]) -> bool:
    if not text.strip() or not set(find_codes(text)).issubset(known_codes):
        return False
    
    created_orders = set()
    for result in results:
        order_id = result.get("order_id")
        if isinstance(order_id, str):
            created_orders.add(order_id.upper())

    order_ids = created_orders | {value.upper() for value in _ORDER_ID.findall(question)}
    if (not created_orders and _ORDER_CREATED.search(text)) or not set(_ORDER_ID.findall(text.upper())) <= order_ids:
        return False

    question = question.translate(_MARKUP)
    text = text.translate(_MARKUP)
    prices = _amounts(question, _RUBLES, _PRICE_LABELS)
    quantities = _amounts(question, _PIECES, _STOCK_LABELS + r"|количество|в\s+количестве")
    stock_units = rf"(?:{_PIECES})\s+(?:{_STOCK_LABELS})"
    stock = _amounts(question, stock_units, _STOCK_AT)
    for result in results:
        price = result.get("price_rub")
        qty = result.get("qty")

        if type(price) is int:
            prices.add(price)

        if type(qty) is int:
            quantities.add(qty)
            if "warehouse" in result and "order_id" not in result:
                stock.add(qty)

    stated_prices = _amounts(text, _RUBLES, _PRICE_LABELS)
    stated_quantities = _amounts(text, _PIECES, _STOCK_LABELS)
    stated_stock = _amounts(text, stock_units, _STOCK_AT)
    
    if re.fullmatch(rf"{_NUMBER}[.!]?", text.strip()):
        bare_amount = _amounts(f"значение {text.strip()}", "₽", "значение")
        price_question = re.search(rf"\b(?:{_PRICE_LABELS})\b", question, re.IGNORECASE)
        return bare_amount.issubset(prices if price_question else quantities)
    
    return stated_prices.issubset(prices) and stated_quantities.issubset(quantities) and stated_stock.issubset(stock)


def _known_details(results: list[dict]) -> list[str]:
    details = []
    for result in results:
        if result.get("answer"):
            details.append(result["answer"])
        part = result.get("part_id")

        if isinstance(part, str):
            if type(result.get("price_rub")) is int:
                details.append(f"Цена детали {part} — {result['price_rub']} руб.")

            if type(result.get("qty")) is int and "warehouse" in result and "order_id" not in result:
                details.append(f"Остаток детали {part} на складе {result['warehouse']} — {result['qty']} шт.")

    return list(dict.fromkeys(details))


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение».

    Модель получает `TOOL_SCHEMAS` через `llm.chat(..., tools=...)`. Каждый вызов записывается
    в `steps` как `ToolStep`. Агент сам проверяет номер детали в аргументах (он должен встречаться
    в вопросе или в результатах прошлых инструментов), количество в заказе (должно быть названо
    пользователем) и повторные вызовы. При `ErpUnavailable` вызов повторяется до двух раз.
    Заказ создаётся только при `confirm=True`, иначе агент возвращает `needs_confirmation=True`
    и `pending_action`. Перед выдачей ответа коды, цены и остатки сверяются с вопросом
    и результатами инструментов.
    """
    # TODO: цикл, проверки аргументов, повторы, подтверждение, проверка итогового ответа

    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    outcome = AgentResult(answer="")
    known_codes = set(find_codes(question))
    sources: set[str] = set()
    cache: dict[tuple[str, str], dict] = {}
    results: list[dict] = []
    knowledge_refused = False

    def finish(text: str, *, refused: bool = False, interrupted: bool = False) -> AgentResult:
        erp_errors = []

        for step in outcome.steps:
            error = step.error

            if not error:
                continue

            rejected = interrupted and error.startswith("ERP отклонила запрос:")
            if error == ERP_UNAVAILABLE or error.startswith(ERP_NOT_FOUND) or rejected:
                if error not in erp_errors:
                    erp_errors.append(error)

        if interrupted and not results:
            if knowledge_refused or any(error.startswith(ERP_NOT_FOUND) for error in erp_errors):
                refused = True
                text = f"{NOT_FOUND}\n{text}"

        for error in erp_errors:
            if error.lower() not in text.lower():
                text = f"{text}\n{error}"
                
        for result in results:
            order_id = result.get("order_id")
            
            if isinstance(order_id, str) and order_id.upper() not in _ORDER_ID.findall(text.upper()):
                text = f"{text}\nЗаказ {order_id} создан."

        outcome.answer = text.strip()
        outcome.sources = sorted(sources)
        outcome.refused = refused
        return outcome

    while len(outcome.steps) < max_steps:
        reply = _model_reply(llm, messages)
        
        if reply is None:
            text = "\n".join(["Модель не смогла подготовить ответ.", *_known_details(results)])
            return finish(text, interrupted=True)
        
        if not reply.tool_calls:
            missing = None

            for step in outcome.steps:
                if step.error and step.error.startswith(ERP_NOT_FOUND):
                    missing = step.error
                    break

            if not results and (knowledge_refused or missing):
                return finish(f"{NOT_FOUND} {missing}" if missing else NOT_FOUND, refused=True)
            
            text = reply.content.strip()
            if not _answer_supported(text, question, known_codes, results):
                correction = {
                    "role": "user",
                    "content": "Исправь ответ. Используй только подтверждённые коды, цены и остатки. Ответь текстом.",
                }
                fixed = _model_reply(llm, [*messages, reply.as_message(), correction], use_tools=False)
                
                if (
                    fixed is None
                    or fixed.tool_calls
                    or not _answer_supported(fixed.content, question, known_codes, results)
                ):
                    return finish(NOT_FOUND, refused=True)
                
                text = fixed.content.strip()

            if text.lower().strip(' .!?«»"') == NOT_FOUND.lower().rstrip("."):
                return finish(NOT_FOUND, refused=True)
            
            return finish(text)

        messages.append(reply.as_message())
        for call in reply.tool_calls:
            if len(outcome.steps) >= max_steps:
                break
            
            args = call.arguments
            step = ToolStep(call.name, args if isinstance(args, dict) else {"_raw": args})
            outcome.steps.append(step)
            error = _argument_error(call, tools)
            
            if error is None and "part_id" in args and args["part_id"] not in known_codes:
                error = "Номер детали не подтверждён. Сначала вызовите search_knowledge."
            
            if error:
                step.error = error
                messages.append(tool_message(call, {"error": error}))
                continue

            if call.name == ORDER_TOOL:
                if _order_quantities(question) != {args["qty"]}:
                    step.error = "Количество заказа не подтверждено."
                    return finish("Уточните, сколько штук нужно заказать.")

                models = [code for code in find_codes(question) if code_type(code) == "Model"]
                if len(models) == 1 and normalize_code(args["model"]) != models[0]:
                    step.error = "Модель заказа не подтверждена."
                    return finish("Уточните модель оборудования для заказа.")

                words = re.findall(r"[\w-]+", question.lower())
                warehouses = [name for name in WAREHOUSES if name.lower() in words]
                if len(warehouses) == 1 and args["warehouse"] != warehouses[0]:
                    step.error = "Склад заказа не подтверждён."
                    return finish("Уточните склад для заказа.")
                
                if confirm is not True:
                    step.error = "Требуется подтверждение заказа."
                    outcome.needs_confirmation = True
                    outcome.pending_action = {"tool": call.name, "args": args}
                    return finish(
                        f"Подтвердите заказ детали {args['part_id']} для {args['model']}, "
                        f"{args['qty']} шт., склад {args['warehouse']}."
                    )

            serialized_args = json.dumps(args, sort_keys=True, ensure_ascii=False)
            key = (call.name, serialized_args)

            if key not in cache:
                result = _call_tool(tools[call.name], args)
                cache[key] = result
                if "error" not in result:
                    knowledge_refused |= bool(result.get("refused"))
                    sources.update(result.get("sources", []))
                    if not result.get("refused"):
                        results.append(result)
                        evidence = {name: value for name, value in result.items() if name != "sources"}
                        known_codes.update(find_codes(json.dumps(evidence, ensure_ascii=False)))

            result = cache[key]

            if "error" in result:
                step.error = str(result["error"])
            else:
                step.result = result
            messages.append(tool_message(call, result))

    text = "\n".join(["Работа прервана: достигнут лимит вызовов инструментов.", *_known_details(results)])
    return finish(text, interrupted=True)

    # raise NotImplementedError("Реализуйте run_agent")
