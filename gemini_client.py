import requests
import json
from config import GEMINI_API_KEY, GEMINI_MODEL, EMBEDDING_MODEL

class GeminiClient:
    def __init__(self, api_key=None):
        self.api_key = api_key or GEMINI_API_KEY

    def get_embedding(self, text: str) -> list:
        """
        Generates vector embedding for the given text using the Gemini Embedding API.
        """
        if not self.api_key:
            raise ValueError("Gemini API Key is not configured. Please check your .env file or configuration.")
        
        url = f"https://generativelanguage.googleapis.com/v1/models/{EMBEDDING_MODEL}:embedContent?key={self.api_key}"
        payload = {"content": {"parts": [{"text": text}]}}
        headers = {'Content-Type': 'application/json'}
        
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=15)
            if response.status_code == 200:
                res_data = response.json()
                if "embedding" in res_data and "values" in res_data["embedding"]:
                    return res_data["embedding"]["values"]
                else:
                    raise Exception("Embedding values not found in response.")
            else:
                raise Exception(f"API Error (Status {response.status_code}): {response.text}")
        except requests.exceptions.RequestException as e:
            raise Exception(f"Network error during Embedding generation: {str(e)}")

    def generate_content(self, prompt_text: str, temperature: float = 0.2) -> str:
        """
        Generates content using the Gemini Chat/Completion API.
        """
        if not self.api_key:
            raise ValueError("Gemini API Key is not configured. Please check your .env file or configuration.")
        
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={self.api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt_text}]}],
            "generationConfig": {
                "temperature": temperature
            }
        }
        headers = {'Content-Type': 'application/json'}
        
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=30)
            if response.status_code == 200:
                res_data = response.json()
                try:
                    return res_data["candidates"][0]["content"]["parts"][0]["text"]
                except (KeyError, IndexError):
                    raise Exception("Unexpected Gemini API response structure.")
            else:
                raise Exception(f"API Error (Status {response.status_code}): {response.text}")
        except requests.exceptions.RequestException as e:
            raise Exception(f"Network error during text generation: {str(e)}")
