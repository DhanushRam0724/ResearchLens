"""List generation-capable Gemini models for your API key."""
from config import gemini_settings

def main():
    from google import genai
    key, _ = gemini_settings()
    if not key or key == "your_api_key_here":
        raise SystemExit("Set GEMINI_API_KEY in .env first.")
    with genai.Client(api_key=key) as client:
        for model in client.models.list():
            if "generateContent" in (model.supported_actions or []):
                print(model.name.removeprefix("models/"))

if __name__ == "__main__":
    main()
