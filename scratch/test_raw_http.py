import os
import httpx
import time
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json"
}

payload = {
    "model": "gemini-3.1-flash-lite",
    "messages": [
        {"role": "user", "content": "Calculate tax for 100000 USD income"}
    ],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "calculate_tax",
                "description": "Calculate tax for a given income.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "income": {"type": "number"}
                    },
                    "required": ["income"]
                }
            }
        }
    ]
}

# Wait for rate limit
print("Waiting for rate limit...")
time.sleep(13)

resp = httpx.post(url, headers=headers, json=payload, timeout=60.0)
print("Status Code:", resp.status_code)
print("Response JSON:")
import json
print(json.dumps(resp.json(), indent=2))
