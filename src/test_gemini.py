"""Optional live API smoke test; requires an API key and may incur usage."""
from config import gemini_settings

def main():
    from google import genai
    key, model = gemini_settings()
    if not key or key == "your_api_key_here":
        raise SystemExit("Set GEMINI_API_KEY in .env first.")
    with genai.Client(api_key=key) as client:
        response = client.models.generate_content(model=model, contents="Reply with exactly: OK")
    print("Gemini response:", response.text)

if __name__ == "__main__":
    main()
