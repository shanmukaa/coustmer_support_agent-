import os
import truststore
truststore.inject_into_ssl()

os.environ["HF_HUB_OFFLINE"] = "1"
from typing import Literal, TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt

# Load keys from .env instead of getpass()
load_dotenv(override=True)


MODEL_NAME = "gemini-3.1-flash-lite"

def get_model():
    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=os.environ["GOOGLE_API_KEY"],
        vertexai=False,
        temperature=0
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

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
store = InMemoryVectorStore.from_documents(POLICIES, embeddings)
retriever = store.as_retriever(search_kwargs={"k": 2})

def format_docs(docs):
    return "\n\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in docs)

# --- 2. Classifier Setup ---
class Ticket(BaseModel):
    category: Literal["delivery", "refund", "billing", "other"]
    priority: Literal["low", "medium", "high"]
    department: str = Field(description="Team that should handle the ticket")

classify_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a support-ticket classifier. Always call the Ticket tool to classify the message."),
    ("human", "{text}"),
])

classifier = (
    {"text": RunnablePassthrough()}
    | classify_prompt
    | get_model().with_structured_output(Ticket)
)

# --- 3. LangGraph Workflow with HITL ---
class SupportState(TypedDict, total=False):
    question: str
    category: str
    context: str
    response: str

def classify(state: SupportState):
    return {"category": classifier.invoke(state["question"]).category}

def lookup_order(state: SupportState):
    return {"context": "Order A1001: shipped, 12 days since order date."}

def retrieve_policy(state: SupportState):
    return {"context": format_docs(retriever.invoke(state["question"]))}

def human_review(state: SupportState):
    # Pauses execution until resumed via API
    decision = interrupt({
        "question": state["question"],
        "ask": "Approve escalation to billing? (yes/no)",
    })
    if decision == "yes":
        return {"response": "Escalated to a billing specialist."}
    return {"response": "Request closed by reviewer."}

def ask_clarification(state: SupportState):
    return {"response": "Could you share a few more details so I can help?"}

answer_prompt = ChatPromptTemplate.from_template(
    "You are a support assistant. Use only this context.\n\nContext:\n{context}\n\nCustomer: {question}"
)
answer_chain = answer_prompt | get_model() | StrOutputParser()

def generate(state: SupportState):
    return {"response": answer_chain.invoke({"context": state["context"], "question": state["question"]})}

def route(state: SupportState) -> str:
    return state["category"]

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

# Compile once at startup
memory = InMemorySaver()
support_graph = builder.compile(checkpointer=memory)
 