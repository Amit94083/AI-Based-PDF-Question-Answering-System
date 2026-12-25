
import os
import requests
from dotenv import load_dotenv
from google import genai

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

GEMINI_MODEL = "gemini-3.5-flash-lite"
OPENROUTER_MODEL = "openrouter/free"


def generate_with_gemini(prompt):
    if not GEMINI_API_KEY:
        raise ValueError("Gemini API key is missing!")

    client = genai.Client(api_key=GEMINI_API_KEY)

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    return response.text


def generate_with_openrouter(prompt):
    if not OPENROUTER_API_KEY:
        raise ValueError("OpenRouter API key is missing!")

    url = "https://openrouter.ai/api/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }

    data = {
        "model": OPENROUTER_MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ]
    }

    response = requests.post(
        url,
        headers=headers,
        json=data,
        timeout=60
    )

    response.raise_for_status()

    result = response.json()
    answer = result["choices"][0]["message"]["content"]

    if not answer:
        raise ValueError("OpenRouter returned an empty response.")

    return answer


def generate_answer(prompt):
    # Try Gemini first
    try:
        print("Trying Gemini...")
        answer = generate_with_gemini(prompt)

        print("Answer generated using Gemini.")
        return answer, "Gemini"

    except Exception as error:
        print("Gemini failed:", error)
        print("Switching to OpenRouter...")

    # Use OpenRouter as backup
    try:
        answer = generate_with_openrouter(prompt)

        print("Answer generated using OpenRouter.")
        return answer, "OpenRouter"

    except Exception as error:
        raise RuntimeError(
            f"Both AI providers failed. "
            f"OpenRouter error: {error}"
        )


if __name__ == "__main__":
    question = "Explain what Machine Learning is."

    answer, provider = generate_answer(question)

    print("\nFINAL ANSWER")
    print("----------------------")
    print(answer)
    print("\nAI Provider:", provider)
