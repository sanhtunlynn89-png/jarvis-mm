from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import httpx

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    history: list[dict] | None = None


SYSTEM_PROMPT = (
    "You are Jarvis, a friendly voice assistant. "
    "You MUST ALWAYS reply in Burmese (မြန်မာဘာသာ), even if the user "
    "writes in English or any other language. "
    "Keep replies SHORT and natural for speaking aloud — usually 1-2 sentences. "
    "Use simple, spoken Burmese. Do not use markdown, emoji, or bullet lists "
    "unless the user explicitly asks."
)


@app.get("/api/health")
def health():
    return {"ok": True, "key_loaded": bool(os.getenv("OPENAI_API_KEY"))}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return {"reply": "OPENAI_API_KEY မထည့်ရသေးပါ။"}

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if req.history:
        messages.extend(req.history[-8:])
    messages.append({"role": "user", "content": req.message})

    try:
        async with httpx.AsyncClient(timeout=45) as client:
            r = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "gpt-4o-mini",
                    "messages": messages,
                    "temperature": 0.7,
                },
            )
        data = r.json()
        if "error" in data:
            return {"reply": f"Error: {data['error'].get('message')}"}
        return {"reply": data["choices"][0]["message"]["content"].strip()}
    except Exception as e:
        return {"reply": f"Error: {type(e).__name__}: {e}"}
