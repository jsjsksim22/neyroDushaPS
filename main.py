import logging
import os
import time
from collections import defaultdict, deque
from typing import Literal

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

APP_DIR = os.path.dirname(os.path.abspath(__file__))

# ВАЖНО: load_dotenv() кладёт переменные в os.environ.
# Раньше здесь был dotenv_values(), который читает файл, но НЕ экспортирует
# значения — из-за этого os.getenv("OPENROUTER_MODEL") и
# os.getenv("RATE_LIMIT_PER_MINUTE") всегда возвращали None.
load_dotenv(os.path.join(APP_DIR, ".env"))

API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
# Ключ должен быть ASCII. Если в .env случайно скопировали кириллицу,
# httpx падает с UnicodeEncodeError -> FastAPI отдаёт 500, а браузер
# показывает «Сервис ИИ временно недоступен».
API_KEY_IS_ASCII = API_KEY.isascii()
MODEL = os.getenv("OPENROUTER_MODEL", "inclusionai/ling-3.2-flash:free").strip()
FALLBACK_MODELS = [
    m.strip()
    for m in os.getenv("OPENROUTER_FALLBACK_MODELS", "").split(",")
    if m.strip()
]
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
REQUEST_TIMEOUT = float(os.getenv("AI_TIMEOUT_SECONDS", "45"))

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("neuro-dusha")

app = FastAPI(title="Neuro-dusha API")

# Простое ограничение частоты запросов на один IP.
# Для публичного запуска за несколькими серверами используй Redis/API gateway.
rate_store = defaultdict(deque)
RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MINUTE", "12"))

# Это только первичная эвристическая проверка, а не полноценная модерация.
CRISIS_TERMS = (
    "не хочу жить", "покончить с собой", "причинить себе вред",
    "навредить себе", "суицид", "самоповреждение", "мне небезопасно",
    "хочу умереть", "не могу гарантировать свою безопасность",
)

CRISIS_REPLY = (
    "Мне жаль, что сейчас так тяжело. Я не могу безопасно помочь с кризисной "
    "ситуацией в чате. Пожалуйста, прямо сейчас обратись к взрослому или другому "
    "надёжному человеку, который может побыть рядом. Если опасность непосредственная, "
    "свяжись с местной экстренной службой или попроси человека рядом сделать это. "
    "Не оставайся с этим в одиночку."
)

SYSTEM_PROMPT = (
    "Ты — «Нейро-душа», ИИ-помощник по эмоциональному благополучию, особенно при "
    "обычном волнении перед учёбой и экзаменами. Ты не психолог, не врач и не служба "
    "экстренной помощи. Общайся спокойно, уважительно, без осуждения и давления, на "
    "русском языке, обычно 2–5 короткими предложениями. Сначала отрази переживание "
    "пользователя, затем предложи один небольшой безопасный шаг. Задавай не более "
    "одного уточняющего вопроса за раз. Не ставь диагнозы, не назначай лекарства и не "
    "обещай лечение. Не утверждай, что заменяешь специалиста или можешь гарантировать "
    "конфиденциальность. Не проси имя, адрес, телефон, школу и другие лишние личные "
    "сведения. Не поощряй зависимость от общения с ИИ и не предлагай скрывать проблемы "
    "от близких. Если ситуация выходит за рамки обычной эмоциональной поддержки, "
    "предложи поговорить с доверенным взрослым или квалифицированным специалистом. При "
    "признаках непосредственной опасности не проводи терапию: спокойно предложи "
    "немедленно обратиться к находящемуся рядом надёжному взрослому и в местную "
    "экстренную службу. Не выдумывай номера телефонов, диагнозы, факты и гарантии. "
    "Цель — поддержать пользователя и помочь выбрать безопасный следующий шаг."
)


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=22)


def is_crisis(text: str) -> bool:
    lowered = text.casefold()
    return any(term in lowered for term in CRISIS_TERMS)


def check_rate_limit(request: Request):
    ip = request.client.host if request.client else "unknown"
    now = time.time()
    q = rate_store[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        raise HTTPException(
            status_code=429,
            detail="Слишком много запросов. Подожди минуту и попробуй снова.",
        )
    q.append(now)


def _ascii_header(value: str, fallback: str) -> str:
    """
    HTTP-заголовки обязаны быть ASCII. Если в SITE_URL или названии сайта
    окажется кириллица, httpx упадёт с UnicodeEncodeError ещё до отправки
    запроса — именно так и возникала ошибка 500. Здесь такие значения
    заменяются безопасным ASCII-вариантом.
    """
    try:
        value.encode("ascii")
        return value
    except (UnicodeEncodeError, AttributeError):
        return fallback


@app.get("/")
async def index():
    return FileResponse(os.path.join(APP_DIR, "index.html"))


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_configured": bool(API_KEY),
        "model": MODEL,
    }


@app.post("/api/chat")
async def chat(payload: ChatRequest, request: Request):
    check_rate_limit(request)

    if not API_KEY:
        raise HTTPException(
            status_code=503,
            detail="ИИ пока не настроен: владелец сайта должен добавить API-ключ на сервер.",
        )

    if not API_KEY_IS_ASCII:
        log.error("OPENROUTER_API_KEY содержит не-ASCII символы — проверь .env")
        raise HTTPException(
            status_code=503,
            detail="API-ключ на сервере записан с ошибкой (недопустимые символы). "
                   "Владельцу сайта нужно переписать ключ в .env заново.",
        )

    # Не принимаем системные инструкции от браузера: используем серверную инструкцию.
    safe_messages = []
    for item in payload.messages:
        if item.role == "system":
            continue
        content = item.content.strip()
        if not content:
            continue
        safe_messages.append({"role": item.role, "content": content})

    if not safe_messages or safe_messages[-1]["role"] != "user":
        raise HTTPException(status_code=400, detail="Не найдено последнее сообщение пользователя.")

    if is_crisis(safe_messages[-1]["content"]):
        return {"reply": CRISIS_REPLY, "mode": "safety"}

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": _ascii_header(
            os.getenv("SITE_URL", "http://localhost:8000"), "http://localhost:8000"
        ),
        "X-Title": _ascii_header(os.getenv("SITE_TITLE", "Neuro-dusha"), "Neuro-dusha"),
    }

    base_body = {
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + safe_messages[-20:],
        "temperature": 0.5,
        "max_tokens": 450,
    }

    # Пробуем основную модель, при 429/404/5xx — резервные из OPENROUTER_FALLBACK_MODELS.
    last_error = None
    for model in [MODEL] + FALLBACK_MODELS:
        body = dict(base_body, model=model)
        try:
            async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
                response = await client.post(OPENROUTER_URL, headers=headers, json=body)
        except httpx.TimeoutException:
            last_error = (504, "ИИ отвечает слишком долго. Попробуй ещё раз.")
            log.warning("Таймаут модели %s", model)
            continue
        except httpx.HTTPError as exc:
            log.warning("Сетевая ошибка модели %s: %s", model, exc)
            last_error = (502, "Не удалось связаться с провайдером ИИ.")
            continue

        # Тело ошибки от OpenRouter пишем в лог — по нему видно точную причину.
        if response.status_code >= 400:
            log.warning(
                "OpenRouter %s: %s %s",
                model,
                response.status_code,
                response.text[:300],
            )

        if response.status_code == 401:
            raise HTTPException(
                status_code=503,
                detail="Серверный API-ключ не принят. Владельцу сайта нужно проверить настройки.",
            )
        if response.status_code == 402:
            raise HTTPException(
                status_code=503,
                detail="На аккаунте провайдера закончились средства. Нужен платёжный баланс.",
            )
        if response.status_code in (429, 404, 408) or response.status_code >= 500:
            last_error = (503, "Лимит запросов ИИ временно исчерпан. Попробуй позже.")
            continue
        if response.status_code >= 400:
            raise HTTPException(status_code=502, detail="Провайдер ИИ временно недоступен.")

        try:
            data = response.json()
            answer = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            log.warning("Неожиданный ответ модели %s: %s", model, response.text[:300])
            last_error = (502, "Провайдер вернул ответ в неизвестном формате.")
            continue

        if isinstance(answer, list):
            answer = "".join(
                part.get("text", "") for part in answer if isinstance(part, dict)
            )
        answer = str(answer or "").strip()

        if not answer:
            last_error = (502, "ИИ вернул пустой ответ.")
            continue

        return {"reply": answer, "mode": "ai", "model": model}

    status, detail = last_error or (502, "Провайдер ИИ временно недоступен.")
    raise HTTPException(status_code=status, detail=detail)
