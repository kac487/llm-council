"""Configuration for the LLM Council."""

import os
from dotenv import load_dotenv

load_dotenv()

# Data directory for conversation storage
DATA_DIR = "data/conversations"

# Note: Council models and chairman are now dynamically configured
# based on available API keys. See app/models.py for the model registry.
#
# Required environment variables (set any that you have):
#   - OPENAI_API_KEY
#   - ANTHROPIC_API_KEY
#   - GEMINI_API_KEY
#   - XAI_API_KEY
#   - MISTRAL_API_KEY
#   - DEEPSEEK_API_KEY
