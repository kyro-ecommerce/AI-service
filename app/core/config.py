import os
from pathlib import Path
from dotenv import load_dotenv
from app.core.internal_credentials import resolve_internal_token

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://postgres:postgres@localhost:5432/ai_service",
)

RABBITMQ_URL = os.getenv(
    "RABBITMQ_URL",
    "amqp://guest:guest@localhost:5672/",
)

RABBITMQ_EXCHANGE = os.getenv(
    "RABBITMQ_EXCHANGE",
    "product.events",
)

# Run the consumer inside the API process only for single-process local dev.
# With N uvicorn workers this would start N consumers; deploy it separately.
RUN_EVENT_CONSUMER_IN_API = os.getenv("RUN_EVENT_CONSUMER_IN_API", "false").lower() in {
    "1",
    "true",
    "yes",
}

# order-service publishes OrderCreatedEvent here (backend RabbitMQConfig).
ORDER_EXCHANGE = os.getenv("ORDER_EXCHANGE", "order-exchange")

RABBITMQ_QUEUE = os.getenv(
    "RABBITMQ_QUEUE",
    "ai.integration.events.v2",
)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip().rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b").strip()
OLLAMA_GEMINI_FALLBACK = os.getenv("OLLAMA_GEMINI_FALLBACK", "false").strip().lower() == "true"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-chat")

LLM_REQUEST_TIMEOUT_SECONDS = float(os.getenv("LLM_REQUEST_TIMEOUT_SECONDS", "8"))
LLM_TOTAL_BUDGET_SECONDS = float(os.getenv("LLM_TOTAL_BUDGET_SECONDS", "12"))
# Load the query encoder in the background at startup (first search stays fast).
EMBEDDING_WARMUP = os.getenv("EMBEDDING_WARMUP", "true").lower() == "true"
LLM_MAX_OUTPUT_TOKENS = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "768"))

# Serving rankers ignore simulator rows unless explicitly enabled (demo only).
SERVING_INCLUDE_SYNTHETIC = os.getenv("SERVING_INCLUDE_SYNTHETIC", "false").lower() in {
    "1",
    "true",
    "yes",
}

# Internal/test accounts excluded from shared signals (trending, co-purchase),
# e.g. "8,16". Their own personalised history still works.
EXCLUDED_USER_IDS = tuple(
    int(item) for item in os.getenv("AI_EXCLUDED_USER_IDS", "").replace(" ", "").split(",")
    if item.isdigit()
)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

# A real, independently verified HF commit is required before embedding use.
# Empty revision intentionally disables encoding; never fall back to main/latest.
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME", "intfloat/multilingual-e5-small"
)
EMBEDDING_MODEL_REVISION = os.getenv("EMBEDDING_MODEL_REVISION", "")

CHAT_RATE_LIMIT_REQUESTS = int(os.getenv("CHAT_RATE_LIMIT_REQUESTS", "20"))
CHAT_RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("CHAT_RATE_LIMIT_WINDOW_SECONDS", "60"))
RATE_LIMIT_TRUST_PROXY_HEADERS = os.getenv(
    "RATE_LIMIT_TRUST_PROXY_HEADERS", "false"
).lower() in {"1", "true", "yes"}

CATALOG_SERVICE_URL = os.getenv("CATALOG_SERVICE_URL", "http://localhost:8080")
AUTO_BOOTSTRAP_CATALOG = os.getenv("AUTO_BOOTSTRAP_CATALOG", "false").lower() in {
    "1",
    "true",
    "yes",
}

# Shared only between trusted backend services. User-facing clients must never
# receive this value.
INTERNAL_API_TOKEN = resolve_internal_token(os.environ, Path(__file__).resolve().parents[2])





