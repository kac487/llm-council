"""FastMCP server for LLM Council."""

from fastmcp import FastMCP
from typing import List, Dict, Any, Optional
import uuid

from . import storage
from .council import (
    run_full_council,
    generate_conversation_title,
)
from .models import (
    get_available_models,
    get_available_frontier_models,
    get_default_council,
    get_default_chairman,
    model_info_to_dict,
    is_model_available,
    get_model_registry,
    get_providers_summary,
)

mcp = FastMCP(
    name="LLM Council",
    instructions="""
LLM Council is a 3-stage deliberation system where multiple LLMs collaboratively answer questions.

## How it works
1. **Stage 1**: Multiple models provide independent answers to your question
2. **Stage 2**: Models anonymously peer-review and rank each other's responses
3. **Stage 3**: A chairman model synthesizes the final answer

## Available Tools

### Core Tools
- `ask_council` - Submit a question to the council (uses default models)
- `ask_council_custom` - Submit with custom model selection

### Model Discovery
- `list_available_models` - See all models you can use (based on your API keys)
- `list_frontier_models` - See models suitable for chairman role
- `get_current_config` - See current default council and chairman

### Conversation Management
- `list_conversations` - List saved conversations
- `get_conversation` - Retrieve a specific conversation

## Quick Start
1. Call `list_available_models` to see what's available
2. Call `ask_council` with your question
""",
)


# =============================================================================
# Model Discovery Tools
# =============================================================================

@mcp.tool()
def list_available_models() -> Dict[str, Any]:
    """
    List all models available based on configured API keys.

    Returns a list of models with their descriptions and capabilities.
    Models are grouped by provider. Uses LiteLLM's model registry dynamically.

    Returns:
        Dict with 'models' list and 'providers' summary
    """
    return get_providers_summary()


@mcp.tool()
def list_frontier_models() -> Dict[str, Any]:
    """
    List frontier models suitable for the chairman role.

    Frontier models are the most capable models from each provider,
    best suited for synthesizing the council's final answer.

    Returns:
        Dict with list of frontier models and their descriptions
    """
    frontier = get_available_frontier_models()

    return {
        "total_available": len(frontier),
        "models": [model_info_to_dict(m) for m in frontier],
        "recommended_chairman": get_default_chairman(),
    }


@mcp.tool()
def get_current_config() -> Dict[str, Any]:
    """
    Get the current council configuration.

    Shows the default council members and chairman that will be used
    if no custom selection is provided.

    Returns:
        Dict with current council_models, chairman_model, and model details
    """
    council_ids = get_default_council()
    chairman_id = get_default_chairman()
    registry = get_model_registry()

    council_details = []
    for model_id in council_ids:
        if model_id in registry:
            council_details.append(model_info_to_dict(registry[model_id]))

    chairman_details = None
    if chairman_id and chairman_id in registry:
        chairman_details = model_info_to_dict(registry[chairman_id])

    return {
        "council_models": council_ids,
        "council_details": council_details,
        "chairman_model": chairman_id,
        "chairman_details": chairman_details,
    }


# =============================================================================
# Core Council Tools
# =============================================================================

@mcp.tool()
async def ask_council(question: str) -> Dict[str, Any]:
    """
    Ask the LLM Council a question using default model selection.

    The council runs a 3-stage deliberation process:
    1. Multiple models provide independent answers
    2. Models anonymously rank each other's responses
    3. A chairman synthesizes the final answer

    Use `list_available_models` to see available models, or
    `ask_council_custom` to select specific models.

    Args:
        question: The question to ask the council

    Returns:
        Dict containing:
        - stage1: Individual model responses
        - stage2: Peer rankings and evaluations
        - stage3: Chairman's synthesized final answer
        - metadata: Council configuration and aggregate rankings
    """
    stage1_results, stage2_results, stage3_result, metadata = await run_full_council(
        question
    )

    return {
        "stage1": stage1_results,
        "stage2": stage2_results,
        "stage3": stage3_result,
        "metadata": metadata,
    }


@mcp.tool()
async def ask_council_custom(
    question: str,
    council_models: Optional[List[str]] = None,
    chairman_model: Optional[str] = None
) -> Dict[str, Any]:
    """
    Ask the LLM Council a question with custom model selection.

    Allows you to specify exactly which models participate in the council
    and which model serves as chairman.

    Use `list_available_models` to see available model IDs.

    Args:
        question: The question to ask the council
        council_models: List of model IDs for the council (e.g., ["openai/gpt-4o", "anthropic/claude-sonnet-4-20250514"])
                       If not provided, uses default selection.
        chairman_model: Model ID for the chairman (e.g., "gemini/gemini-2.5-pro-preview-06-05")
                       If not provided, uses default selection.

    Returns:
        Dict containing stage1, stage2, stage3 results and metadata
    """
    # Validate council models if provided
    if council_models:
        invalid = [m for m in council_models if not is_model_available(m)]
        if invalid:
            return {
                "error": f"The following models are not available (missing API keys or invalid): {invalid}",
                "available_models": [m.id for m in get_available_models()],
            }

    # Validate chairman if provided
    if chairman_model and not is_model_available(chairman_model):
        return {
            "error": f"Chairman model '{chairman_model}' is not available",
            "available_frontier_models": [m.id for m in get_available_frontier_models()],
        }

    stage1_results, stage2_results, stage3_result, metadata = await run_full_council(
        question,
        council_models=council_models,
        chairman_model=chairman_model
    )

    return {
        "stage1": stage1_results,
        "stage2": stage2_results,
        "stage3": stage3_result,
        "metadata": metadata,
    }


# =============================================================================
# Conversation Management Tools
# =============================================================================

@mcp.tool()
async def ask_council_with_conversation(
    question: str,
    conversation_id: Optional[str] = None,
    council_models: Optional[List[str]] = None,
    chairman_model: Optional[str] = None
) -> Dict[str, Any]:
    """
    Ask the LLM Council a question and save to a conversation.

    Creates a persistent record of the council's deliberation.

    Args:
        question: The question to ask the council
        conversation_id: Optional existing conversation ID. Creates new if not provided.
        council_models: Optional list of model IDs for the council
        chairman_model: Optional chairman model ID

    Returns:
        Dict containing stage results, metadata, and conversation_id
    """
    # Create or get conversation
    if conversation_id is None:
        conversation_id = str(uuid.uuid4())
        storage.create_conversation(conversation_id)
    else:
        conversation = storage.get_conversation(conversation_id)
        if conversation is None:
            conversation_id = str(uuid.uuid4())
            storage.create_conversation(conversation_id)

    # Check if this is the first message
    conversation = storage.get_conversation(conversation_id)
    is_first_message = len(conversation["messages"]) == 0

    # Add user message
    storage.add_user_message(conversation_id, question)

    # Generate title if first message
    if is_first_message:
        title = await generate_conversation_title(question)
        storage.update_conversation_title(conversation_id, title)

    # Run the council
    stage1_results, stage2_results, stage3_result, metadata = await run_full_council(
        question,
        council_models=council_models,
        chairman_model=chairman_model
    )

    # Save assistant message
    storage.add_assistant_message(
        conversation_id,
        stage1_results,
        stage2_results,
        stage3_result
    )

    return {
        "conversation_id": conversation_id,
        "stage1": stage1_results,
        "stage2": stage2_results,
        "stage3": stage3_result,
        "metadata": metadata,
    }


@mcp.tool()
def list_conversations() -> List[Dict[str, Any]]:
    """
    List all saved conversations.

    Returns:
        List of conversation metadata (id, created_at, title, message_count)
    """
    return storage.list_conversations()


@mcp.tool()
def get_conversation(conversation_id: str) -> Dict[str, Any]:
    """
    Get a specific conversation with all messages.

    Args:
        conversation_id: The ID of the conversation to retrieve

    Returns:
        Full conversation with all messages, or error if not found
    """
    conversation = storage.get_conversation(conversation_id)
    if conversation is None:
        return {"error": f"Conversation {conversation_id} not found"}
    return conversation


# =============================================================================
# Resources
# =============================================================================

@mcp.resource("council://models")
def resource_available_models() -> Dict[str, Any]:
    """Get all available models based on configured API keys."""
    available = get_available_models()
    return {
        "total": len(available),
        "models": [model_info_to_dict(m) for m in available],
    }


@mcp.resource("council://config")
def resource_council_config() -> Dict[str, Any]:
    """Get the current council configuration."""
    return {
        "council_models": get_default_council(),
        "chairman_model": get_default_chairman(),
    }


@mcp.resource("council://frontier")
def resource_frontier_models() -> Dict[str, Any]:
    """Get available frontier models for chairman selection."""
    frontier = get_available_frontier_models()
    return {
        "total": len(frontier),
        "models": [model_info_to_dict(m) for m in frontier],
    }


def main():
    """Entry point for the MCP server."""
    mcp.run()


if __name__ == "__main__":
    main()
