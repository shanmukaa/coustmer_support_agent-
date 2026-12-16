import traceback
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langgraph.types import Command
from agent import support_graph

app = FastAPI(title="Customer Support Agent API")
from fastapi.responses import RedirectResponse

@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")


class ChatRequest(BaseModel):
    thread_id: str
    question: str

class ResumeRequest(BaseModel):
    thread_id: str
    decision: str

@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    try:
        result = await support_graph.ainvoke({"question": req.question}, config)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {str(e)}")
        
    if "__interrupt__" in result:
        interrupt_data = result["__interrupt__"][0].value
        return {
            "status": "paused_for_approval",
            "thread_id": req.thread_id,
            "interrupt_details": interrupt_data
        }
        
    return {
        "status": "completed",
        "thread_id": req.thread_id,
        "category": result.get("category"),
        "response": result.get("response")
    }
