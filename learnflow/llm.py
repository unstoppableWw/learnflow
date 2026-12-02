"""模型接口、工具说明和三个模型实现。已提供 —— 不要修改。

消息格式（messages 是 dict 列表，和 OpenAI / 通义千问的格式一一对应）：

    {"role": "system",    "content": str}
    {"role": "user",      "content": str}
    {"role": "assistant", "content": str, "tool_calls": [{"id": str, "name": str, "args": dict}]}
                                          # tool_calls 可省略
    {"role": "tool",      "tool_call_id": str, "name": str, "content": str}

规则：assistant 消息里的每个工具调用（包括被拒绝的），都必须在下一次调用模型之前，
用一条 tool_call_id 相同的 role="tool" 消息给出结果，否则真实模型会报错。

tools 参数是 TOOL_SPECS 里的条目组成的列表。
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Protocol, Sequence

from .models import LLMResponse, ToolCall

TOOL_SPECS: dict[str, dict[str, Any]] = {
    "explain": {
        "name": "explain",
        "description": "取出这节课的讲解内容，用来给学生讲课。",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    "ask_question": {
        "name": "ask_question",
        "description": "给学生出下一道选择题。出题后等学生回答。",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    "grade_answer": {
        "name": "grade_answer",
        "description": "给学生对当前这道题的回答判分。choice 是学生选的字母 A–D。",
        "parameters": {
            "type": "object",
            "properties": {"choice": {"type": "string", "description": "A、B、C 或 D"}},
            "required": ["choice"],
        },
    },
}


class LLMError(Exception):
    """模型调用失败。"""


class LLMClient(Protocol):
    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse: ...


class ScriptedLLM:
    """按顺序返回预先写好的回复（是 Exception 实例时抛出），并记录每次调用。写测试用。"""

    def __init__(self, responses: Sequence[LLMResponse | Exception]):
        self._responses = list(responses)
        self.calls: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []

    def complete(self, messages, tools):
        self.calls.append((json.loads(json.dumps(messages, default=str)), list(tools)))
        if not self._responses:
            raise LLMError("ScriptedLLM: no more scripted responses")
        r = self._responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class DemoLLM:
    """离线假模型，命令行默认用它。规则很简单：

    - 学生说的是单个字母 A–D，且能判分 → 调 grade_answer；
    - 否则能讲解 → 调 explain；否则能出题 → 调 ask_question；
    - 拿到工具结果后，必要时接着出题，最后把这轮所有工具结果拼成回复。

    fail_every=n 时每第 n 次调用抛 LLMError，用来演示失败处理。
    """

    def __init__(self, fail_every: int = 0):
        self.fail_every = fail_every
        self.calls = 0

    def complete(self, messages, tools):
        self.calls += 1
        if self.fail_every and self.calls % self.fail_every == 0:
            raise LLMError("DemoLLM: simulated failure")
        names = [t["name"] for t in tools]
        last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
        after = messages[last_user + 1:]
        results = [m for m in after if m.get("role") == "tool"]
        called = [c["name"] for m in after if m.get("role") == "assistant" for c in m.get("tool_calls") or []]
        n = sum(1 for m in after if m.get("role") == "assistant")

        def call(name, **args):
            return LLMResponse(tool_calls=(ToolCall(f"demo-{self.calls}-{name}", name, args),))

        if not results:
            text = messages[last_user]["content"].strip() if last_user >= 0 else ""
            if "grade_answer" in names and re.fullmatch(r"[A-Da-d]", text):
                return call("grade_answer", choice=text)
            if "explain" in names:
                return call("explain")
            if "ask_question" in names:
                return call("ask_question")
            return LLMResponse(text=f"（离线演示模型）这一步没有可用的工具。你说的是：{text}")

        if "ask_question" in names and "ask_question" not in called and n < 3:
            return call("ask_question")
        body = "\n\n".join(m["content"] for m in results)
        return LLMResponse(text=body)


class QwenLLM:
    """通义千问（DashScope 的 OpenAI 兼容接口）。需要环境变量 DASHSCOPE_API_KEY。

    国际站可设置 DASHSCOPE_BASE_URL=https://dashscope-intl.aliyuncs.com/compatible-mode/v1
    """

    def __init__(self, model: str = "qwen-plus", api_key: str | None = None,
                 base_url: str | None = None, timeout: float = 60.0):
        self.api_key = api_key or os.environ.get("DASHSCOPE_API_KEY")
        if not self.api_key:
            raise LLMError("缺少环境变量 DASHSCOPE_API_KEY")
        self.model = model
        self.base_url = (base_url or os.environ.get("DASHSCOPE_BASE_URL")
                         or "https://dashscope.aliyuncs.com/compatible-mode/v1").rstrip("/")
        self.timeout = timeout

    @staticmethod
    def to_openai(messages, tools) -> dict[str, Any]:
        out = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                out.append({
                    "role": "assistant", "content": m.get("content") or "",
                    "tool_calls": [{"id": c["id"], "type": "function",
                                    "function": {"name": c["name"],
                                                 "arguments": json.dumps(c.get("args") or {}, ensure_ascii=False)}}
                                   for c in m["tool_calls"]],
                })
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                out.append({"role": m["role"], "content": m.get("content") or ""})
        body: dict[str, Any] = {"messages": out}
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        return body

    @staticmethod
    def from_openai(data: dict[str, Any]) -> LLMResponse:
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"unexpected response: {data!r}") from e
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(c.get("id", ""), fn.get("name", ""), args if isinstance(args, dict) else {}))
        return LLMResponse(text=msg.get("content") or "", tool_calls=tuple(calls))

    def complete(self, messages, tools):
        body = self.to_openai(messages, tools)
        body["model"] = self.model
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            raise LLMError(f"Qwen call failed: {e}") from e
        return self.from_openai(data)
