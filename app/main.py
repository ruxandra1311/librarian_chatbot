from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from app.chatbot import answer_user, clear_memory

app = FastAPI()

class ChatRequest(BaseModel):
    message: str

@app.get("/")
async def home():
    return FileResponse("app/index.html")

@app.post("/chat")
async def chat(request: ChatRequest):
    try:
        reply = answer_user(request.message)
        return {"reply": reply}
    except Exception as e:
        return {"reply": f"Sorry, something went wrong: {str(e)}"}

@app.post("/clear")
async def clear_chat():
    clear_memory()
    return {"reply": "Memory cleared."}