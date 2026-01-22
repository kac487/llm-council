"""Dynamic model registry using LiteLLM's model data."""

import os
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import litellm


@dataclass
class ModelInfo:
    """Information about a model."""
    id: str  # LiteLLM model identifier (e.g., "openai/gpt-4o")
    name: str  # Human-readable name
    provider: str  # Provider name
    description: str  # Auto-generated description based on capabilities
    api_key_env: str  # Environment variable for API key
    is_frontier: bool = False  # Whether this is a frontier model
    max_tokens: Optional[int] = None
    supports_vision: bool = False
    supports_reasoning: bool = False


# Map LiteLLM provider names to API key environment variables
PROVIDER_API_KEYS = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "xai": "XAI_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "cohere_chat": "COHERE_API_KEY",
    "groq": "GROQ_API_KEY",
    "together_ai": "TOGETHER_API_KEY",
    "fireworks_ai": "FIREWORKS_API_KEY",
    "perplexity": "PERPLEXITY_API_KEY",
    "replicate": "REPLICATE_API_KEY",
}

# Providers we support (have API key mapping for)
SUPPORTED_PROVIDERS = set(PROVIDER_API_KEYS.keys())

# Frontier models - the best/most capable from each provider
# These are suitable for chairman role
FRONTIER_MODEL_PATTERNS = [
    # OpenAI
    "gpt-4o", "gpt-4.1", "o1", "o3", "o4",
    # Anthropic
    "claude-4", "claude-opus", "claude-sonnet-4",
    # Gemini
    "gemini-2.5-pro", "gemini-3-pro", "gemini-2.5-flash",
    # xAI
    "grok-4", "grok-3",
    # Mistral
    "mistral-large", "magistral-medium",
    # DeepSeek
    "deepseek-reasoner", "deepseek-r1",
    # Cohere
    "command-r-plus",
    # Groq (fast inference)
    "llama-3.3-70b",
]

# Models to exclude (embeddings, image gen, audio, deprecated, etc.)
EXCLUDED_PATTERNS = [
    "embed", "embedding", "tts", "whisper", "dall-e", "imagen", "veo",
    "audio", "vision-preview", "realtime", "search", "moderation",
    "instruct-preview", "code-", "text-", "-ft-", "ft:",
]


def _get_model_name(model_id: str) -> str:
    """Extract a clean model name from the model ID."""
    # Remove provider prefix if present
    if "/" in model_id:
        name = model_id.split("/", 1)[1]
    else:
        name = model_id
    # Clean up the name
    return name.replace("-", " ").replace("_", " ").title()


def _generate_description(model_id: str, info: Dict) -> str:
    """Generate a description based on model capabilities."""
    capabilities = []

    if info.get("supports_reasoning"):
        capabilities.append("advanced reasoning")
    if info.get("supports_vision"):
        capabilities.append("vision/multimodal")
    if info.get("supports_function_calling"):
        capabilities.append("function calling")
    if info.get("supports_response_schema"):
        capabilities.append("structured output")

    max_tokens = info.get("max_output_tokens") or info.get("max_tokens")
    if max_tokens and max_tokens >= 100000:
        capabilities.append("long context")

    if capabilities:
        return f"Supports: {', '.join(capabilities)}"
    return "General-purpose chat model"


def _is_frontier_model(model_id: str) -> bool:
    """Check if a model is a frontier model."""
    model_lower = model_id.lower()
    return any(pattern.lower() in model_lower for pattern in FRONTIER_MODEL_PATTERNS)


def _should_exclude_model(model_id: str, info: Dict) -> bool:
    """Check if a model should be excluded."""
    model_lower = model_id.lower()

    # Exclude non-chat models
    if info.get("mode") != "chat":
        return True

    # Exclude based on patterns
    if any(pattern in model_lower for pattern in EXCLUDED_PATTERNS):
        return True

    # Exclude Azure/Bedrock/Vertex variants (use direct provider instead)
    if any(prefix in model_lower for prefix in ["azure/", "bedrock/", "vertex_ai/"]):
        return True

    return False


def get_all_supported_models() -> Dict[str, ModelInfo]:
    """
    Get all models from LiteLLM that we support.

    Returns:
        Dict mapping model ID to ModelInfo
    """
    models = {}

    for model_id, info in litellm.model_cost.items():
        provider = info.get("litellm_provider", "")

        # Skip unsupported providers
        if provider not in SUPPORTED_PROVIDERS:
            continue

        # Skip excluded models
        if _should_exclude_model(model_id, info):
            continue

        # Ensure model ID has provider prefix
        if "/" not in model_id:
            full_id = f"{provider}/{model_id}"
        else:
            full_id = model_id

        api_key_env = PROVIDER_API_KEYS.get(provider)
        if not api_key_env:
            continue

        models[full_id] = ModelInfo(
            id=full_id,
            name=_get_model_name(model_id),
            provider=provider,
            description=_generate_description(model_id, info),
            api_key_env=api_key_env,
            is_frontier=_is_frontier_model(model_id),
            max_tokens=info.get("max_output_tokens") or info.get("max_tokens"),
            supports_vision=info.get("supports_vision", False),
            supports_reasoning=info.get("supports_reasoning", False),
        )

    return models


# Cache the model registry
_MODEL_REGISTRY: Optional[Dict[str, ModelInfo]] = None


def get_model_registry() -> Dict[str, ModelInfo]:
    """Get the model registry (cached)."""
    global _MODEL_REGISTRY
    if _MODEL_REGISTRY is None:
        _MODEL_REGISTRY = get_all_supported_models()
    return _MODEL_REGISTRY


def get_available_api_keys() -> Dict[str, str]:
    """Get all available API keys from environment."""
    available = {}
    for provider, env_var in PROVIDER_API_KEYS.items():
        value = os.getenv(env_var)
        # Support GOOGLE_API_KEY as alternative for GEMINI_API_KEY
        if env_var == "GEMINI_API_KEY" and not value:
            value = os.getenv("GOOGLE_API_KEY")
        if value:
            available[env_var] = value
    return available


def get_available_models() -> List[ModelInfo]:
    """Get list of models that have valid API keys configured."""
    available_keys = get_available_api_keys()
    registry = get_model_registry()
    return [
        model for model in registry.values()
        if model.api_key_env in available_keys
    ]


def get_available_frontier_models() -> List[ModelInfo]:
    """Get list of frontier models (suitable for chairman) with valid API keys."""
    available_keys = get_available_api_keys()
    registry = get_model_registry()
    return [
        model for model in registry.values()
        if model.is_frontier and model.api_key_env in available_keys
    ]


def get_model_info(model_id: str) -> Optional[ModelInfo]:
    """Get info for a specific model."""
    registry = get_model_registry()
    return registry.get(model_id)


def is_model_available(model_id: str) -> bool:
    """Check if a model is available (in registry and has valid API key)."""
    # First check our registry
    model = get_model_info(model_id)
    if model:
        return bool(os.getenv(model.api_key_env))

    # Fall back to checking LiteLLM's model_cost directly
    # This allows models we filtered out but user explicitly requests
    lookup_id = model_id.split("/", 1)[1] if "/" in model_id else model_id
    info = litellm.model_cost.get(model_id) or litellm.model_cost.get(lookup_id)
    if info:
        provider = info.get("litellm_provider", "")
        api_key_env = PROVIDER_API_KEYS.get(provider)
        if api_key_env:
            return bool(os.getenv(api_key_env))

    return False


def get_default_council() -> List[str]:
    """
    Get a default council selection from available models.
    Picks one frontier model from each available provider.
    """
    available = get_available_frontier_models()
    if not available:
        # Fall back to any available models
        available = get_available_models()

    if not available:
        return []

    # Group by provider and pick first frontier from each
    by_provider: Dict[str, List[ModelInfo]] = {}
    for model in available:
        if model.provider not in by_provider:
            by_provider[model.provider] = []
        by_provider[model.provider].append(model)

    # Sort each provider's models and pick the best
    council = []
    for provider, models in by_provider.items():
        # Sort: frontier first, then by name
        models.sort(key=lambda m: (not m.is_frontier, m.id))
        council.append(models[0].id)

    return council


def get_default_chairman() -> Optional[str]:
    """
    Get the default chairman from available frontier models.
    Prefers most capable models.
    """
    frontier = get_available_frontier_models()
    if not frontier:
        # Fall back to any available model
        available = get_available_models()
        return available[0].id if available else None

    # Preference order for chairman (most capable first)
    preferred_patterns = [
        "gemini-2.5-pro", "gemini-3-pro",
        "claude-opus", "claude-4",
        "o1", "o3", "o4",
        "gpt-4o", "gpt-4.1",
        "claude-sonnet-4",
        "grok-4", "grok-3",
        "deepseek-reasoner",
        "mistral-large",
    ]

    frontier_ids = {m.id for m in frontier}

    for pattern in preferred_patterns:
        for model_id in frontier_ids:
            if pattern in model_id.lower():
                return model_id

    # If none of preferred available, return first frontier
    return frontier[0].id


def model_info_to_dict(model: ModelInfo) -> Dict[str, Any]:
    """Convert ModelInfo to a dictionary for API responses."""
    return {
        "id": model.id,
        "name": model.name,
        "provider": model.provider,
        "description": model.description,
        "is_frontier": model.is_frontier,
        "max_tokens": model.max_tokens,
        "supports_vision": model.supports_vision,
        "supports_reasoning": model.supports_reasoning,
    }


def get_providers_summary() -> Dict[str, Any]:
    """Get a summary of available providers and their models."""
    available = get_available_models()

    by_provider: Dict[str, List[Dict]] = {}
    for model in available:
        if model.provider not in by_provider:
            by_provider[model.provider] = []
        by_provider[model.provider].append(model_info_to_dict(model))

    return {
        "total_models": len(available),
        "providers": list(by_provider.keys()),
        "models_by_provider": by_provider,
    }
