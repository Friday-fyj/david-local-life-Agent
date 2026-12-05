"""Pydantic 请求响应模型。所有公开 API 契约集中放在这里。"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import httpx
import yaml
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

ReasoningView = Literal["default", "off", "summary", "highlight"]
Intent = Literal[
    "general_chat",
    "order_query",
    "refund_status_query",
    "refund_request",
    "return_request",
    "faq_query",
    "promotion_query",
    "product_query",
    "low_confidence_query",
    "degradation_request",
    "security_request",
    "unknown",
]
RiskLevel = Literal["low", "medium", "high"]
NextAction = Literal["answer_user", "ask_clarification", "transfer_to_human"]

CAPABILITIES_PATH = Path(__file__).with_name("agent_capabilities.json")
CASES_PATH = Path(__file__).with_name("cases.yml")
DEFAULT_ENV_FILE_PATH = Path(__file__).resolve().parents[2] / ".env"
DEFAULT_ECOMMERCE_BASE_URL = "http://127.0.0.1:8081"
TRACE_SCHEMA_VERSION = "trace_event_v1"


class HistoryMessage(BaseModel):
    """会话历史消息，仅区分 user/assistant 两种角色。"""

    role: Literal["user", "assistant"]
    content: str


class ToolCandidate(BaseModel):
    """路由模型给出的单个工具候选，含风险等级与推荐理由。"""

    name: str
    domain: str
    risk_level: RiskLevel
    reason: str


class RoutePlanCandidate(BaseModel):
    """路由模型给出的结构化候选；它还不是可直接执行的最终计划。"""

    model_config = ConfigDict(extra="forbid", strict=True)

    intent: Intent
    needs_rag: StrictBool
    needs_business_tools: StrictBool
    required_tools: list[str] = Field(default_factory=list)
    knowledge_domains: list[str] = Field(default_factory=list)
    risk_level: RiskLevel
    requires_workflow: StrictBool
    fallback_policy: Literal[
        "safe_deterministic_path",
        "ask_order_id",
        "knowledge_only",
        "tool_first",
        "workflow_first",
        "transfer_to_human",
    ]

# - `@field_validator("required_tools", "knowledge_domains")` — 声明这是一个字段校验器，
# 当这两个列表字段被赋值（模型实例化）时自动触发。也就是说，只要 LLM 输出的路由候选中这两个字段出现了，
# 就会先经过这里的检查。
# `@field_validator` 只能检查单个字段，不能检查多个字段。
    @field_validator("required_tools", "knowledge_domains")
    @classmethod
    def validate_unique_non_empty_names(cls, values: list[str]) -> list[str]:
        """校验工具/知识域列表元素非空且不重复，拦截 LLM 输出的脏候选。"""
        if any(not value.strip() for value in values):
            raise ValueError("名称不能为空")
        # `if len(values) != len(set(values))` — 利用`set` 自动去重的特性：如果去重后的长度和原列表长度不一致，
        # 说明列表中有重复项，抛出`ValueError("名称不能重复")` 。    
        if len(values) != len(set(values)):
            raise ValueError("名称不能重复")
        return values

# `@model_validator` — Pydantic 的模型级校验器装饰器，在整个模型所有字段都通过字段校验 之后 （或之前）运行，
# 能访问`self` 上的所有字段，所以适合做跨字段检查。
    @model_validator(mode="after")
    def validate_cross_field_contract(self) -> "RoutePlanCandidate":
        """跨字段契约校验：列表与开关一致，workflow 候选必须高危且使用 workflow_first。"""
        if self.required_tools and not self.needs_business_tools:
            raise ValueError("required_tools 非空时 needs_business_tools 必须为 true")
        if self.knowledge_domains and not self.needs_rag:
            raise ValueError("knowledge_domains 非空时 needs_rag 必须为 true")
        if self.requires_workflow and self.risk_level != "high":
            raise ValueError("Workflow 候选必须标记为 high risk")
        if self.requires_workflow and self.fallback_policy != "workflow_first":
            raise ValueError("Workflow 候选必须使用 workflow_first")
        return self


class RoutePlan(BaseModel):
    """模型候选经过服务端业务策略收敛后的结构化执行计划。"""

    intent: Intent
    needs_rag: bool
    needs_business_tools: bool
    required_tools: list[str] = Field(default_factory=list)
    tool_candidates: list[ToolCandidate] = Field(default_factory=list)
    knowledge_domains: list[str] = Field(default_factory=list)
    entity_refs: list[str] = Field(default_factory=list)
    risk_level: RiskLevel = "low"
    requires_workflow: bool = False
    confidence: float = Field(default=1.0, ge=0, le=1)
    source: Literal["llm_with_policy_constraints", "deterministic_fallback"]
    fallback_policy: str = "safe_deterministic_path"
    policy_constraints: list[str] = Field(default_factory=list)


class ClarificationCandidate(BaseModel):
    """结构化追问里的单个候选项，供前端渲染快捷选项。"""

    value: str
    label: str
    hint: str


class ClarificationRequest(BaseModel):
    """工具必填参数不足时，由后端校验并生成的结构化追问。"""

    clarification_field: str
    message: str
    candidates: list[ClarificationCandidate] = Field(default_factory=list)


class ChatRequest(BaseModel):
    """/chat 请求体：会话与运行时用户身份由调用方确认，Agent 不自行推断。"""

    session_id: str = Field(..., description="当前对话会话 ID")
    runtime_user_id: str = Field(..., description="当前登录用户 ID，由调用方确认")
    runtime_nickname: str | None = Field(default=None, description="当前用户昵称")
    runtime_member_level: str | None = Field(default=None, description="当前会员等级，由调用方确认")
    runtime_risk_level: str | None = Field(default=None, description="当前账号风险等级，由调用方确认")
    user_message: str = Field(..., description="用户输入的问题")
    reasoning_view: ReasoningView = "default"
    debug: bool = True
    runtime_context: dict[str, Any] | None = None
    history_messages: list[HistoryMessage] = Field(default_factory=list)


class Citation(BaseModel):
    """单条知识引用，携带来源、片段、得分与可选政策元数据。"""

    source: str
    title: str
    snippet: str
    score: float
    retrieval_stage: Literal["pre_retrieval", "tool_retrieval"] | None = None
    metadata: dict[str, Any] | None = None


class ToolCallTrace(BaseModel):
    """单次工具调用的公开轨迹：参数摘要、状态、追问与候选信息。"""

    tool_name: str
    arguments: dict[str, Any]
    output_summary: str
    status: Literal["success", "error"]
    tool_source: Literal["function", "mcp", "preload"] | None = "function"
    risk_level: RiskLevel | None = None
    needs_human_approval: bool | None = None
    next_action: str | None = None
    error_type: str | None = None
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    clarification_field: str | None = None
    clarification_prompt: str | None = None


class TraceEvent(BaseModel):
    """公开 Trace 事件结构：只暴露业务结论与摘要，不包含模型推理原文。"""

    event_type: str
    timestamp: datetime
    agent_mode: str | None = None
    step: int | None = None
    schema_version: str
    category: str
    stage: str
    name: str
    status: str
    target: dict[str, Any]
    ids: dict[str, Any]
    summary: dict[str, Any]
    signals: list[str]
    safety: dict[str, Any]
    payload: dict[str, Any]


class ChatResponse(BaseModel):
    """/chat 响应体：回答、引用、工具轨迹与公开会话状态。"""

    session_id: str
    answer: str
    citations: list[Citation]
    tool_calls: list[ToolCallTrace]
    clarification: ClarificationRequest | None = None
    reasoning_summary: list[str]
    reasoning_content: str | None = None
    session_state: dict[str, Any]


class EvalRunRequest(BaseModel):
    """评测请求体：case_id 为空时运行全部用例。"""

    case_id: str | None = None


class EvalCaseResult(BaseModel):
    """单个评测 case 结果：正向缺失项与禁止性命中项两类失败明细。"""

    case_id: str
    passed: bool
    user_message: str
    expected_signals: list[str]
    actual_answer: str
    actual_tools: list[str]
    missing_signals: list[str]
    actual_citations: list[str] = []
    actual_trace_events: list[str] = []
    missing_tools: list[str] = []
    unexpected_tools: list[str] = []
    missing_citations: list[str] = []
    forbidden_citation_hits: list[str] = []
    missing_trace_events: list[str] = []
    missing_session_state: list[str] = []
    forbidden_text_hits: list[str] = []
    failure_categories: list[str] = []


class EvalRunResponse(BaseModel):
    """一次评测运行的整体汇总与逐 case 明细。"""

    total: int
    passed: int
    failed: int
    summary: dict[str, Any]
    results: list[EvalCaseResult]


class ChatResumeRequest(BaseModel):
    """/chat/resume 请求体：必须携带暂停时返回的恢复令牌与审批人身份。"""

    session_id: str = Field(..., description="要恢复的会话 ID")
    workflow_id: str = Field(..., description="待恢复 workflow ID")
    resume_token: str = Field(..., description="暂停时返回的恢复令牌")
    reviewer_id: str = Field(..., description="审批人 ID")
    reviewer_role: str = Field(..., description="审批人角色")
    decision: Literal["approved", "rejected", "needs_more_info"]
    reviewer_note: str | None = None


class ChatResumeResponse(BaseModel):
    """/chat/resume 响应体：恢复结果、业务事实复核结论与会话状态。"""

    session_id: str
    workflow_id: str
    status: Literal["completed", "paused", "rejected", "blocked"]
    answer: str
    resume_result: dict[str, Any]
    workflow: dict[str, Any] | None
    business_recheck: dict[str, Any]
    session_state: dict[str, Any]
