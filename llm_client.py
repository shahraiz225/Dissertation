import requests

# LM studio end point for chat completion
LM_STUDIO_URL = "http://localhost:1234/v1/chat/completions"

def call_llm(prompt, model, temperature=0.05):

    # Prompt is sent to local hosted lm studio and response returned text response
    # If request fails and a error happens None is returned 

    # history is put into the prompt text
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": temperature
    }

    try:
        response = requests.post(LM_STUDIO_URL, json=payload)
        response.raise_for_status() # raises exception
        return response.json()['choices'][0]['message']['content']

    except requests.exceptions.ConnectionError:
        # Lm studio server is not running
        print(f"!!! CRITICAL: Cannot connect to LM Studio. Check server status.")
        return None
    
    except Exception as e:
        # all other erros
        print(f"!!! API Error with model {model}: {e}")
        return None
