"""Initialize the SDK clients used by the source scripts, without embedded credentials."""

import os


def client_for(script):
    if script == "short_gpt":
        from openai import AsyncOpenAI

        return AsyncOpenAI()
    from google import generativeai as genai
    from .short import MODEL_NAME

    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    return genai.GenerativeModel(model_name=MODEL_NAME)
