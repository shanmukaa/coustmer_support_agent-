import traceback
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from agent import support_graph

app = FastAPI(title="Customer Support Agent API")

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
        result = await support_graph.ainvoke(
            {
                "question": req.question,
                "messages": [HumanMessage(content=req.question)]
            },
            config
        )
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

@app.post("/resume")
async def resume_endpoint(req: ResumeRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    state = await support_graph.aget_state(config)
    if not state.values:
        raise HTTPException(status_code=404, detail="Thread ID not found or already closed.")
        
    result = await support_graph.ainvoke(Command(resume=req.decision), config)
    return {
        "status": "completed",
        "thread_id": req.thread_id,
        "response": result.get("response")
    }

@app.get("/history/{thread_id}")
async def get_history(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    state = await support_graph.aget_state(config)
    if not state.values:
        raise HTTPException(status_code=404, detail="No conversation found for this thread_id.")
    
    history = [
        {"role": msg.type, "content": msg.content}
        for msg in state.values.get("messages", [])
    ]
    return {"thread_id": thread_id, "messages": history}
