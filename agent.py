import os
import ssl
import urllib3
from typing import Annotated, Literal, TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from google.genai import types
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AnyMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt

# Local dev SSL & offline settings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
ssl._create_default_https_context = ssl._create_unverified_context
os.environ["HF_HUB_OFFLINE"] = "1"

load_dotenv(override=True)

MODEL_NAME = "gemini-3.1-flash-lite"

def get_model():
    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=os.environ["GOOGLE_API_KEY"],
        vertexai=False,
        temperature=0,
        http_options=types.HttpOptions(
            client_args={"verify": False},
            async_client_args={"verify": False},
        ),
    )

# --- 1. RAG Setup ---
POLICIES = [
    Document(
        page_content="Refund policy. Customers may request a refund within 30 days of delivery. If an order has not arrived 10 days after the order date, the customer may choose a full refund or a free replacement.",
        metadata={"source": "refund_policy"}
    ),
    Document(
        page_content="Delivery policy. Standard delivery takes 3 to 7 business days. Address changes are possible only before the order ships.",
        metadata={"source": "delivery_policy"}
    ),
]

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"local_files_only": True}
)
store = InMemoryVectorStore.from_documents(POLICIES, embeddings)
retriever = store.as_retriever(search_kwargs={"k": 2})

def format_docs(docs):
    return "\n\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in docs)

# --- 2. Multi-Turn State & Classifier ---
class SupportState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    category: str
    context: str
    response: str

class Ticket(BaseModel):
    category: Literal["delivery", "refund", "billing", "other"]
    priority: Literal["low", "medium", "high"]
    department: str = Field(description="Team that should handle the ticket")

classify_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a support-ticket classifier. Read the conversation history and classify the user's latest intent into delivery, refund, billing, or other."),
    MessagesPlaceholder(variable_name="messages"),
])

classifier = classify_prompt | get_model().with_structured_output(Ticket)

# --- 3. LangGraph Nodes ---
def classify(state: SupportState):
    ticket = classifier.invoke({"messages": state["messages"]})
    return {"category": ticket.category}

def lookup_order(state: SupportState):
    return {"context": "Order A1001: shipped, 12 days since order date."}

def retrieve_policy(state: SupportState):
    # Combine recent user messages so follow-ups still retrieve relevant docs
    recent_queries = " ".join(
        m.content for m in state["messages"] if m.type == "human"
    )
    return {"context": format_docs(retriever.invoke(recent_queries))}

def human_review(state: SupportState):
    decision = interrupt({
        "question": state["question"],
        "ask": "Approve escalation to billing? (yes/no)",
    })
    if decision == "yes":
        reply = "Escalated to a billing specialist."
    else:
        reply = "Request closed by reviewer."
    return {"response": reply, "messages": [AIMessage(content=reply)]}

def ask_clarification(state: SupportState):
    reply = "Could you share a few more details so I can help?"
    return {"response": reply, "messages": [AIMessage(content=reply)]}

answer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful customer support assistant. Answer using ONLY the provided context and conversation history.\n\nContext:\n{context}"),
    MessagesPlaceholder(variable_name="messages"),
])
answer_chain = answer_prompt | get_model() | StrOutputParser()

def generate(state: SupportState):
    reply = answer_chain.invoke({
        "context": state.get("context", "No specific policy context."),
        "messages": state["messages"]
    })
    return {"response": reply, "messages": [AIMessage(content=reply)]}

def route(state: SupportState) -> str:
    return state["category"]

# --- 4. Compile Graph ---
builder = StateGraph(SupportState)
for name, fn in [
    ("classify", classify), ("lookup_order", lookup_order),
    ("retrieve_policy", retrieve_policy), ("human_review", human_review),
    ("ask_clarification", ask_clarification), ("generate", generate)
]:
    builder.add_node(name, fn)

builder.add_edge(START, "classify")
builder.add_conditional_edges("classify", route, {
    "delivery": "lookup_order",
    "refund": "retrieve_policy",
    "billing": "human_review",
    "other": "ask_clarification",
})
builder.add_edge("lookup_order", "generate")
builder.add_edge("retrieve_policy", "generate")
builder.add_edge("generate", END)
builder.add_edge("human_review", END)
builder.add_edge("ask_clarification", END)

memory = InMemorySaver()
support_graph = builder.compile(checkpointer=memory)
