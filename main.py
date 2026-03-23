import requests, base64, os, re, time
from config import api_key
from colorama import init, Fore, Style
from PIL import Image

init(autoreset= True)
api_url = "https://router.huggingface.co/v1/chat/completions"
headers = {'Authorization': f'Bearer {api_key}',
           'Content-Type': 'application/json'}
VISION_MODELS = [
"Qwen/Qwen3-VL-8B-Instruct:together",
"Qwen/Qwen3-VL-32B-Instruct:together",
"Qwen/Qwen2.5-VL-7B-Instruct:together",
"Qwen/Qwen2.5-VL-32B-Instruct:together",
"Qwen/Qwen2-VL-2B-Instruct:together",
"Qwen/Qwen2-VL-7B-Instruct:together",
]
TEXT_MODELS = [
"Qwen/Qwen2.5-7B-Instruct:together",
"Qwen/Qwen2.5-14B-Instruct:together",
"Qwen/Qwen2.5-32B-Instruct:together",
"mistralai/Mistral-7B-Instruct-v0.3:together",
"mistralai/Mixtral-8x7B-Instruct-v0.1:together",
]

def query_hf_api(payload: dict):
    try:
        r = requests.post(api_url, headers = headers, json= payload, timeout= 120)
    except requests.RequestException as e:
        return None, f'Request Failed: {e}'
    if r.status_code != 200:
        try:
            j = r.json()
            msg = j.get('Error',{}).get('Message') or str(j)
        except Exception:
            msg = (r.text or '').strip() or r.reason or 'Request Failed'
        return None, r.status_code, msg
    try:
        return r.json()
    except Exception:
        return None, 'JSON response received'


def _data_url(path: str) -> str:
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode("utf-8")

def get_basic_caption(image_path: str) -> str:
    print(f"{Fore.YELLOW}🖼️ Generating basic caption ...")
    msgs = [{"role": "user",
            "content": [
                        {"type": "text", "text": "Write one complete sentence describing this image."},
                        {"type": "image_url", "image_url": {"url": _data_url(image_path)}},
],
}]
    cap, err = _run_models(VISION_MODELS, msgs, max_tokens=90, temperature=0.2)
    return cap if cap else f"[Error] {err}"

def generate_text(prompt: str, max_new_tokens: int = 220) -> str:
    txt, err = _run_models(TEXT_MODELS, [{"role": "user", "content": prompt}],
    max_tokens=max_new_tokens, temperature=0.4)

    if not txt:
        raise Exception(err)
    return txt