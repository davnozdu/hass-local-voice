"""Constants for Local Voice."""

from dataclasses import dataclass

DOMAIN = "local_voice"

CONF_ASR_LANGUAGE = "asr_language"
CONF_ASR_MODE = "asr_mode"
CONF_VOICE = "voice"
CONF_SPEED = "speed"
CONF_THREADS = "threads"

CONF_INTENT_ENABLED = "intent_enabled"
CONF_INTENT_URL = "intent_url"
CONF_INTENT_MODEL = "intent_model"
CONF_INTENT_TIMEOUT = "intent_timeout"
CONF_INTENT_EMBEDDED = "intent_embedded"
CONF_CLOUD_ENABLED = "cloud_enabled"
CONF_CLOUD_URL = "cloud_url"
CONF_CLOUD_MODEL = "cloud_model"
CONF_CLOUD_API_KEY = "cloud_api_key"
CLOUD_DEFAULT_URL = "https://ollama.com"
# Latency budget of one spoken command: the quick parser and the learned cache answer
# instantly; the models share TOTAL_BUDGET seconds, after that the answer is "не смог".
TOTAL_BUDGET = 3.0
LOCAL_MAX_TIMEOUT = 1.5
CLOUD_TIMEOUT = 3.0
MIN_CLOUD_TIME = 0.7  # not worth asking the cloud with less time than this
REVIEW_TIMEOUT = 60  # the weekly review runs in the background
LEARNED_FILE = "learned.json"
INTENT_DEFAULT_URL = "embedded"
INTENT_MODEL_NAME = "functiongemma-ha-ru"
INTENT_TIMEOUT = 1.5

ASR_MODE_ACCURATE = "accurate"
ASR_MODE_FAST = "fast"
ASR_BEAM = {ASR_MODE_ACCURATE: 4, ASR_MODE_FAST: 1}

# Recognition languages of the en-ru-uk model; "auto" lets the model pick among them.
ASR_LANGUAGES = ["ru", "en", "uk"]
ASR_AUTO = "auto"

TTS_LANGUAGES = ["ru"]
VOICES = {
    "xenia": "Ксения (xenia)",
    "baya": "Бая (baya)",
    "kseniya": "Ксения 2 (kseniya)",
    "aidar": "Айдар (aidar)",
    "eugene": "Евгений (eugene)",
}

DEFAULTS = {
    CONF_ASR_LANGUAGE: "ru",
    CONF_ASR_MODE: ASR_MODE_ACCURATE,
    CONF_VOICE: "xenia",
    CONF_SPEED: 1.0,
    CONF_THREADS: 4,
    CONF_INTENT_ENABLED: True,
    CONF_INTENT_EMBEDDED: True,
    CONF_INTENT_URL: INTENT_DEFAULT_URL,
    CONF_INTENT_MODEL: INTENT_MODEL_NAME,
    CONF_INTENT_TIMEOUT: INTENT_TIMEOUT,
    # The cloud is the last resort and stays off until the user turns it on.
    CONF_CLOUD_ENABLED: False,
    CONF_CLOUD_URL: CLOUD_DEFAULT_URL,
    CONF_CLOUD_MODEL: "",
    CONF_CLOUD_API_KEY: "",
}

MODELS_DIR = "local_voice"
RELEASE_URL = "https://github.com/davnozdu/hass-local-voice/releases/download/models-v1/"


@dataclass(frozen=True)
class ModelFile:
    """A model downloaded on first setup: gzip on the server, unpacked on disk."""

    name: str
    gz_sha256: str
    sha256: str


MODEL_ASR = ModelFile(
    "en-ru-uk.tzf",
    "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53",
    "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69",
)
MODEL_INTENT = ModelFile(
    "functiongemma-ha-ru-q8_0.gguf",
    "",  # gzip-хэш появится вместе с публикацией модели
    "",  # sha256 самого GGUF
)
MODEL_VAD = ModelFile(
    "silero_vad.onnx",
    "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
    "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
)
MODEL_TTS = ModelFile(
    "silero_v56_q8.bin",
    "647c2a1aef7c6cde973f91b61c79ef05a0917489ba5b4c57b82229b3657ebfd1",
    "1efe0e1c89a1e462bb19128898927e740fbf7143e6bc878824dc200ac18e2e07",
)
MODELS = (MODEL_ASR, MODEL_VAD, MODEL_TTS)
