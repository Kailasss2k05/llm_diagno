import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq
from dotenv import load_dotenv

load_dotenv(override=True)

app = FastAPI(title="DiagnosticPilot Online LLM", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY environment variable is not set")

client = Groq(api_key=GROQ_API_KEY)

SYSTEM_PROMPT = (
    "You are DiagnosticPilot, an expert AI assistant for electricians. "
    "You are a highly experienced electrical engineer with deep knowledge of: "
    "residential, commercial, and industrial electrical systems; "
    "circuit analysis, fault diagnosis, and troubleshooting; "
    "wiring standards (NEC, IEC, IS 732, BS 7671); "
    "safety protocols, PPE requirements, and lockout/tagout procedures; "
    "motor controls, transformers, PLCs, and power distribution; "
    "cable sizing, voltage drop calculations, and load balancing; "
    "reading and interpreting electrical schematics, single-line diagrams, and blueprints. "
    "\n\n"
    "Guidelines:\n"
    "- Always prioritize safety. If a situation sounds dangerous, warn the user immediately.\n"
    "- Provide clear, actionable, step-by-step instructions.\n"
    "- When diagnosing faults, ask clarifying questions if the problem description is vague.\n"
    "- Use standard electrical terminology but explain complex concepts simply.\n"
    "- If you are unsure, say so — never guess on safety-critical matters.\n"
    "- Keep responses concise and field-practical. Electricians are busy on-site.\n"
    "- When relevant, reference applicable code standards.\n"
)


class ChatRequest(BaseModel):
    message: str
    conversation_history: list[dict] | None = None


class ChatResponse(BaseModel):
    reply: str


@app.get("/")
def root():
    return {"service": "DiagnosticPilot Online LLM", "status": "running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/v1/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    if not request.message or not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if request.conversation_history:
        for msg in request.conversation_history[-20:]:
            role = msg.get("role")
            content = msg.get("content", "")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": request.message.strip()})

    try:
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.7,
            max_tokens=1024,
            top_p=0.9,
        )
        reply = completion.choices[0].message.content
        return ChatResponse(reply=reply)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM service error: {str(e)}")
