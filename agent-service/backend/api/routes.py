"""FastAPI 路由层，只负责接入 Agent、Resume、Trace 和 Eval。"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agents.customer_service_agent import CustomerServiceAgent
from api.schemas import *
from config.settings import CASES_PATH, load_agent_capabilities
from evals.runner import EvalRunner
from observability.trace import trace_store

agent = CustomerServiceAgent()
eval_runner = EvalRunner(agent, CASES_PATH)
app = FastAPI(title="David Local Life Customer Service Agent")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    """提供服务健康检查。"""
    return {"status": "ok", "service": "david-local-life-agent"}


@app.get("/capabilities")
def capabilities() -> dict[str, Any]:
    """返回当前服务能力清单。"""
    return load_agent_capabilities()


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """处理一次综合场景聊天请求。"""
    return agent.chat(request)


@app.post("/chat/resume", response_model=ChatResumeResponse)
def chat_resume(request: ChatResumeRequest) -> ChatResumeResponse:
    """恢复一个暂停在 HITL 节点的售后 workflow。"""
    return agent.resume(request)


@app.get("/sessions/{session_id}/trace", response_model=list[TraceEvent])
def session_trace(session_id: str) -> list[TraceEvent]:
    """返回指定会话的公开 Trace。"""
    return trace_store.list(session_id)


@app.post("/eval/run", response_model=EvalRunResponse)
def run_eval(request: EvalRunRequest) -> EvalRunResponse:
    """运行大促综合场景回归评测。"""
    return eval_runner.run(case_id=request.case_id)
