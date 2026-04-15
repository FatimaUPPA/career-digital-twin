"""
agent.py — LangGraph agent with four nodes:
  1. classify_intent  — route the question type
  2. retrieve         — fetch relevant chunks from ChromaDB
  3. synthesise       — generate a grounded answer
  4. guardrails       — verify grounding, block out-of-scope answers
"""

import os
import yaml
from typing import TypedDict, Annotated, List
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage
from langchain_chroma import Chroma
from langgraph.graph import StateGraph, END

load_dotenv()


# ─── Config ──────────────────────────────────────────────────────────────────

def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ─── LLM factory ─────────────────────────────────────────────────────────────

def get_llm(config: dict):
    provider = config["llm"]["provider"]
    model = config["llm"]["model"]
    temperature = config["llm"]["temperature"]
    max_tokens = config["llm"]["max_tokens"]

    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=model, temperature=temperature, max_tokens=max_tokens)

    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=temperature, max_tokens=max_tokens)

    elif provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model, temperature=temperature)

    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")


# ─── Embedding factory ────────────────────────────────────────────────────────

def get_embeddings(config: dict):
    provider = config["embedding"]["provider"]
    model = config["embedding"]["model"]

    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(model=model)

    elif provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=model)

    else:
        raise ValueError(f"Unsupported embedding provider: {provider}")


# ─── Agent state ─────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    question: str
    intent: str                        # career | project | skills | out_of_scope
    retrieved_docs: List[Document]
    answer: str
    grounded: bool
    chat_history: List[dict]


# ─── Node 1: classify intent ──────────────────────────────────────────────────

INTENT_PROMPT = """You are classifying a recruiter's question about a candidate.

Classify the question into ONE of these categories:
- career       : work history, experience, education, career goals
- project      : specific projects, code, technical implementations
- skills       : technical skills, tools, certifications, languages
- availability : availability, location, remote work, salary, logistics
- out_of_scope : unrelated to the candidate's professional profile

Question: {question}

Reply with just the category label, nothing else."""


def classify_intent(state: AgentState, llm) -> AgentState:
    response = llm.invoke(INTENT_PROMPT.format(question=state["question"]))
    intent = response.content.strip().lower()

    valid = {"career", "project", "skills", "availability", "out_of_scope"}
    if intent not in valid:
        intent = "career"  # safe default

    return {**state, "intent": intent}


# ─── Node 2: retrieve ─────────────────────────────────────────────────────────

def retrieve(state: AgentState, vectorstore, config: dict) -> AgentState:
    if state["intent"] == "out_of_scope":
        return {**state, "retrieved_docs": []}

    top_k = config["retrieval"]["top_k"]
    threshold = config["retrieval"]["score_threshold"]

    results = vectorstore.similarity_search_with_score(
        state["question"], k=top_k
    )

    # Filter by score threshold (lower = more similar for cosine distance)
    docs = [doc for doc, score in results if score <= threshold]

    return {**state, "retrieved_docs": docs}


# ─── Node 3: synthesise ───────────────────────────────────────────────────────

SYNTHESIS_PROMPT = """You are a professional AI agent representing a candidate to potential employers.
Answer the recruiter's question using ONLY the context provided below.
Be concise, professional, and specific. Write in first person as the candidate.
If the context does not contain enough information, say so honestly.

Context:
{context}

Chat history:
{history}

Question: {question}

Answer:"""


def synthesise(state: AgentState, llm) -> AgentState:
    if state["intent"] == "out_of_scope":
        answer = (
            "That question falls outside my professional profile. "
            "I'm here to answer questions about my experience, skills, projects, and availability."
        )
        return {**state, "answer": answer, "grounded": True}

    if not state["retrieved_docs"]:
        answer = (
            "I don't have enough information in my knowledge base to answer that accurately. "
            "Please reach out directly for more details."
        )
        return {**state, "answer": answer, "grounded": False}

    context = "\n\n".join(
        f"[Source: {doc.metadata.get('source_file', 'unknown')}]\n{doc.page_content}"
        for doc in state["retrieved_docs"]
    )

    history_text = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}"
        for m in state.get("chat_history", [])[-6:]  # last 3 turns
    ) or "None"

    prompt = SYNTHESIS_PROMPT.format(
        context=context,
        history=history_text,
        question=state["question"],
    )

    response = llm.invoke(prompt)
    return {**state, "answer": response.content.strip(), "grounded": True}


# ─── Node 4: guardrails ───────────────────────────────────────────────────────

GUARDRAIL_PROMPT = """You are checking whether an AI-generated answer is grounded
in the provided context and does not contain hallucinations.

Context:
{context}

Answer:
{answer}

Reply with exactly one word: GROUNDED or HALLUCINATED."""


def guardrails(state: AgentState, llm) -> AgentState:
    if not state["retrieved_docs"] or state["intent"] == "out_of_scope":
        return state  # already handled upstream

    context = "\n\n".join(doc.page_content for doc in state["retrieved_docs"])
    prompt = GUARDRAIL_PROMPT.format(context=context, answer=state["answer"])
    response = llm.invoke(prompt)
    verdict = response.content.strip().upper()

    if "HALLUCINATED" in verdict:
        safe_answer = (
            "I want to be transparent: I'm not confident enough in my answer to share it. "
            "Please contact me directly for accurate information on this topic."
        )
        return {**state, "answer": safe_answer, "grounded": False}

    return {**state, "grounded": True}


# ─── Graph assembly ───────────────────────────────────────────────────────────

def build_agent(config_path: str = "config.yaml"):
    config = load_config(config_path)
    llm = get_llm(config)
    embeddings = get_embeddings(config)

    vectorstore = Chroma(
        collection_name=config["vectorstore"]["collection"],
        persist_directory=config["vectorstore"]["path"],
        embedding_function=embeddings,
    )

    graph = StateGraph(AgentState)

    graph.add_node("classify_intent", lambda s: classify_intent(s, llm))
    graph.add_node("retrieve",        lambda s: retrieve(s, vectorstore, config))
    graph.add_node("synthesise",      lambda s: synthesise(s, llm))
    graph.add_node("guardrails",      lambda s: guardrails(s, llm))

    graph.set_entry_point("classify_intent")
    graph.add_edge("classify_intent", "retrieve")
    graph.add_edge("retrieve", "synthesise")
    graph.add_edge("synthesise", "guardrails")
    graph.add_edge("guardrails", END)

    return graph.compile()


# ─── Simple run helper ────────────────────────────────────────────────────────

def run(question: str, chat_history: list = None, config_path: str = "config.yaml") -> dict:
    agent = build_agent(config_path)
    result = agent.invoke({
        "question": question,
        "intent": "",
        "retrieved_docs": [],
        "answer": "",
        "grounded": False,
        "chat_history": chat_history or [],
    })
    return result


if __name__ == "__main__":
    answer = run("What kind of projects have you worked on?")
    print(answer["answer"])
