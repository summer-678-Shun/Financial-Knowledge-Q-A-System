"""会话记忆管理工具。

本模块实现一个轻量级记忆方案：
- 短期记忆：从 sessions.json 中读取当前 session 最近 3 轮 user/assistant 对话；不做压缩。
- 长期记忆：从历史对话中生成简短摘要，保存到 data/memories.json；回答前按当前问题相关性取 top-k 条注入 Prompt。

说明：当前项目没有用户系统，因此长期记忆暂时绑定到 session_id / kb_id，而不是 user_id。
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Iterable, List, Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from config import config
from src.retriever import count_tokens, truncate_text_by_tokens

SESSIONS_FILE = os.path.join(config.DATA_DIR, "sessions.json")
MEMORIES_FILE = os.path.join(config.DATA_DIR, "memories.json")

_memory_lock = threading.RLock()

SHORT_TERM_ROUNDS = 3
LONG_TERM_TOP_K = 3
LONG_TERM_MAX_TOKENS = 500
LONG_TERM_TRIGGER_TURNS = 3

MEMORY_SUMMARY_PROMPT = PromptTemplate.from_template(
    """请从下面的对话中提取一条长期有用的记忆，用于后续多轮问答辅助理解用户背景。

要求：
1. 只保留长期有用的信息，例如用户当前项目背景、关注的问题、偏好或正在解决的任务。
2. 不要保存临时闲聊、一次性的无关细节。
3. 如果没有值得保存的长期信息，请只输出：NONE。
4. 输出格式严格为两行：
主题：<不超过20字的主题>
记忆：<不超过120字的记忆内容>

历史对话：
{chat_history}

当前问答：
用户：{question}
助手：{answer}
"""
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json_file(filepath: str, default: Any) -> Any:
    if not os.path.exists(filepath):
        return default
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _write_json_file(filepath: str, data: Any) -> None:
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _read_sessions() -> list[dict]:
    return _read_json_file(SESSIONS_FILE, [])


def _read_memories() -> list[dict]:
    with _memory_lock:
        return _read_json_file(MEMORIES_FILE, [])


def _write_memories(memories: list[dict]) -> None:
    with _memory_lock:
        _write_json_file(MEMORIES_FILE, memories)


def get_session_messages(session_id: Optional[str]) -> list[dict]:
    """读取指定 session 的全部消息。"""
    if not session_id:
        return []
    sessions = _read_sessions()
    for session in sessions:
        if session.get("id") == session_id:
            return session.get("messages", []) or []
    return []


def get_recent_short_term_history(session_id: Optional[str], rounds: int = SHORT_TERM_ROUNDS) -> list[dict]:
    """获取最近 N 轮短期历史。

    一轮通常包含 user + assistant 两条消息，因此最近 3 轮最多取 6 条消息。
    只读取已经保存到 sessions.json 的历史，不包含当前正在生成的这一轮。
    """
    messages = get_session_messages(session_id)
    if not messages:
        return []

    filtered = [
        {"role": m.get("role", ""), "content": m.get("content", "")}
        for m in messages
        if m.get("role") in {"user", "assistant"} and m.get("content")
    ]
    return filtered[-rounds * 2 :]


def format_chat_history(messages: Iterable[dict], max_tokens: int = 1200) -> str:
    """将短期历史格式化为 Prompt 文本，并控制最大 token。"""
    lines: list[str] = []
    for message in messages or []:
        role = message.get("role")
        content = str(message.get("content", "")).strip()
        if not content:
            continue
        role_name = "用户" if role == "user" else "助手" if role == "assistant" else role
        lines.append(f"{role_name}：{content}")

    text = "\n".join(lines).strip()
    return truncate_text_by_tokens(text, max_tokens) if text else ""


def build_history_aware_query(question: str, chat_history: str) -> str:
    """构造用于检索的历史感知 query。

    这里不额外调用 LLM 改写问题，只把最近短期历史和当前问题合并，
    使“它、这个、上述内容”等指代性问题在检索时能带上上下文。
    """
    question = question.strip()
    if not chat_history:
        return question
    return f"最近对话：\n{chat_history}\n\n当前问题：{question}"


def _memory_candidate_allowed(memory: dict, session_id: Optional[str], kb_id: Optional[str]) -> bool:
    scope = memory.get("scope", "session")
    if scope == "global":
        return True
    if session_id and memory.get("session_id") == session_id:
        return True
    if kb_id and memory.get("kb_id") == kb_id and scope in {"kb", "session"}:
        return True
    return False


def _text_terms(text: str) -> set[str]:
    """提取粗粒度检索词，兼顾英文单词、数字和中文字符 bigram。"""
    text = (text or "").lower()
    words = set(re.findall(r"[a-zA-Z0-9_]+", text))
    chinese_chars = re.findall(r"[\u4e00-\u9fff]", text)
    chinese_bigrams = {"".join(chinese_chars[i : i + 2]) for i in range(len(chinese_chars) - 1)}
    return {w for w in words | chinese_bigrams if w.strip()}


def _memory_score(question: str, memory: dict) -> float:
    query_terms = _text_terms(question)
    memory_text = f"{memory.get('topic', '')} {memory.get('content', '')}"
    memory_terms = _text_terms(memory_text)
    if not query_terms or not memory_terms:
        return 0.0

    overlap = len(query_terms & memory_terms)
    lexical_score = overlap / max(1, len(query_terms))
    importance = float(memory.get("importance", 0.5) or 0.5)
    return lexical_score * 0.8 + importance * 0.2


def get_relevant_long_term_memories(
    question: str,
    *,
    session_id: Optional[str] = None,
    kb_id: Optional[str] = None,
    top_k: int = LONG_TERM_TOP_K,
    max_tokens: int = LONG_TERM_MAX_TOKENS,
) -> str:
    """根据当前问题动态选择相关长期记忆。

    一个会话中可能包含多个话题，因此不能把该 session 的所有长期记忆都放入 Prompt。
    这里先按 session_id / kb_id / scope 过滤，再用轻量相关性打分选 top-k。
    """
    memories = [m for m in _read_memories() if _memory_candidate_allowed(m, session_id, kb_id)]
    if not memories:
        return ""

    scored = []
    for memory in memories:
        score = _memory_score(question, memory)
        if score > 0:
            scored.append((score, memory))

    if not scored:
        return ""

    scored.sort(key=lambda x: (x[0], float(x[1].get("importance", 0.5) or 0.5), x[1].get("updated_at", "")), reverse=True)
    selected = [m for _, m in scored[:top_k]]

    lines = []
    for i, memory in enumerate(selected, start=1):
        topic = memory.get("topic") or "长期记忆"
        content = memory.get("content") or ""
        if content:
            lines.append(f"{i}. [{topic}] {content}")

    text = "\n".join(lines).strip()
    return truncate_text_by_tokens(text, max_tokens) if text else ""


def _parse_memory_summary(raw_text: str) -> Optional[dict]:
    text = (raw_text or "").strip()
    if not text or text.upper() == "NONE":
        return None

    topic = "长期记忆"
    content = text
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("主题："):
            topic = line.replace("主题：", "", 1).strip() or topic
        elif line.startswith("记忆："):
            content = line.replace("记忆：", "", 1).strip() or content

    content = re.sub(r"^记忆[:：]", "", content).strip()
    if not content or content.upper() == "NONE":
        return None
    return {"topic": topic[:30], "content": content[:300]}

def _fallback_memory(question: str, answer: str) -> dict:
    """LLM 总结失败时的兜底记忆。"""
    text = f"用户近期关注的问题：{question.strip()}"
    if answer:
        text += f"；系统回答重点：{answer.strip()[:80]}"
    return {"topic": question.strip()[:20] or "长期记忆", "content": text[:300]}


def _should_update_memory(session_id: Optional[str], total_user_turns: int) -> bool:
    """触发长期记忆总结的规则：首轮生成一次，之后每 3 轮生成一次。"""
    if not session_id:
        return False
    return total_user_turns <= 1 or total_user_turns % LONG_TERM_TRIGGER_TURNS == 0

# 更新长期记忆
def _append_memory(
    *,
    session_id: str,
    kb_id: Optional[str],
    topic: str,
    content: str,
    importance: float = 0.7,
) -> None:
    memories = _read_memories()
    now = _now()

    # 简单去重：同一 session 下，内容高度相近时只更新时间，不重复追加。
    normalized_content = re.sub(r"\s+", "", content)
    for memory in memories:
        if memory.get("session_id") == session_id:
            old_content = re.sub(r"\s+", "", str(memory.get("content", "")))
            if normalized_content and (normalized_content in old_content or old_content in normalized_content):
                memory["updated_at"] = now
                memory["importance"] = max(float(memory.get("importance", 0.5) or 0.5), importance)
                _write_memories(memories)
                return

    memories.append(
        {
            "memory_id": f"mem_{uuid.uuid4().hex[:12]}",
            "scope": "session",
            "session_id": session_id,
            "kb_id": kb_id,
            "topic": topic,
            "content": content,
            "importance": importance,
            "created_at": now,
            "updated_at": now,
            "last_used_at": None,
        }
    )

    # 防止 JSON 无限增长；当前无用户系统，先保留最近 200 条。
    memories = memories[-200:]
    _write_memories(memories)

# 更新长期记忆
async def maybe_update_long_term_memory(
    *,
    model: Any,
    session_id: Optional[str],
    kb_id: Optional[str],
    question: str,
    answer: str,
    short_term_history: str,
) -> None:
    """在合适时机根据历史对话和当前问答生成长期记忆。

    该函数通常在本轮回答生成完成后调用。
    """
    if not session_id:
        return

    messages = get_session_messages(session_id)
    total_user_turns = len([m for m in messages if m.get("role") == "user"]) + 1
    if not _should_update_memory(session_id, total_user_turns):
        return

    try:
        chain = MEMORY_SUMMARY_PROMPT | model | StrOutputParser()
        raw = await chain.ainvoke(
            {
                "chat_history": short_term_history or "无",
                "question": question,
                "answer": answer,
            }
        )
        parsed = _parse_memory_summary(raw)
        if parsed is None:
            return
    except Exception:
        parsed = _fallback_memory(question, answer)

    _append_memory(
        session_id=session_id,
        kb_id=kb_id,
        topic=parsed["topic"],
        content=parsed["content"],
        importance=0.7,
    )


def schedule_long_term_memory_update(**kwargs: Any) -> None:
    """异步触发长期记忆更新，避免阻塞 SSE 的 done 事件。"""
    try:
        asyncio.create_task(maybe_update_long_term_memory(**kwargs))
    except RuntimeError:
        # 如果当前没有事件循环，则退化为同步运行。
        asyncio.run(maybe_update_long_term_memory(**kwargs))
