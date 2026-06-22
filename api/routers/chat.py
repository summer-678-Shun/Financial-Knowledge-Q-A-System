import asyncio
import json
import logging
import os
from operator import itemgetter
from typing import AsyncGenerator, Optional

from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableMap
from langchain_community.chat_models import ChatTongyi
from langchain_deepseek import ChatDeepSeek
from pydantic import BaseModel, Field

from config import config
from src.callback import OutCallbackHandler
from src.prompt import QUERY_PROMPT, GENERAL_CHAT_PROMPT
from src.retriever import MilvusRetriever, retrieved_deal
from src.memory import (
    build_history_aware_query,
    format_chat_history,
    get_recent_short_term_history,
    get_relevant_long_term_memories,
    schedule_long_term_memory_update,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# 加载环境变量（确保 API Keys 可用）
load_dotenv()

MODELS_FILE = os.path.join(config.DATA_DIR, "models.json")
KBS_FILE = os.path.join(config.DATA_DIR, "knowledge_bases.json")


def _read_json(filepath: str) -> list:
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户问题")
    model_id: str = Field(..., description="使用的模型 ID")
    kb_id: Optional[str] = Field(default=None, description="知识库 ID，不传则走通用对话")
    session_id: Optional[str] = Field(default=None, description="会话 ID，用于读取短期历史和长期记忆")


def _create_model(provider: str, model_name: str, callbacks: list, api_key: str = "", streaming: bool = True):
    """根据提供商创建对应的 LangChain 模型实例"""
    if provider == "deepseek":
        kwargs = {"model": model_name, "streaming": streaming, "callbacks": callbacks}
        if api_key:
            kwargs["api_key"] = api_key
        return ChatDeepSeek(**kwargs)
    elif provider == "qwen":
        kwargs = {"model": model_name, "streaming": streaming, "callbacks": callbacks}
        if api_key:
            kwargs["api_key"] = api_key
        return ChatTongyi(**kwargs)
    else:
        raise ValueError(f"不支持的模型提供商: {provider}")


def _documents_to_chunks(documents: list) -> list[dict]:
    """将 LangChain Document 转为可序列化的 chunk 字典列表"""
    chunks = []
    for doc in documents or []:
        metadata = doc.metadata or {}
        source = metadata.get("source") or metadata.get("filepath") or "未知来源"
        score = metadata.get("score")
        chunks.append({
            "source": source,
            "text": doc.page_content or "",
            "score": round(float(score), 4) if score is not None else 0,
        })
    return chunks


async def _stream_events(request: ChatRequest) -> AsyncGenerator[str, None]:
    """生成 SSE 事件流"""
    try:
        # 1. 加载模型配置
        models = _read_json(MODELS_FILE)

        model_config = next((m for m in models if m["id"] == request.model_id), None)
        if model_config is None:
            yield f"event: error\ndata: {json.dumps({'type': 'error', 'message': f'模型 {request.model_id} 不存在'})}\n\n"
            return

        callback = OutCallbackHandler()
        model = _create_model(model_config["provider"], model_config["model_name"], [callback], model_config.get("api_key", ""), streaming=True)

        # 读取记忆上下文：短期记忆取最近 3 轮，不压缩；长期记忆按当前问题动态选择相关条目。
        short_term_messages = get_recent_short_term_history(request.session_id, rounds=3)
        chat_history = format_chat_history(short_term_messages)
        long_term_memory = get_relevant_long_term_memories(
            request.question,
            session_id=request.session_id,
            kb_id=request.kb_id,
            top_k=3,
        )
        question_for_retrieval = build_history_aware_query(request.question, chat_history)

        # 2. 分支：有知识库 → RAG 检索，无知识库 → 通用对话
        if request.kb_id:
            kbs = _read_json(KBS_FILE)
            kb = next((k for k in kbs if k["id"] == request.kb_id), None)
            if kb is None:
                yield f"event: error\ndata: {json.dumps({'type': 'error', 'message': f'知识库 {request.kb_id} 不存在'})}\n\n"
                return

            idx_cfg = kb.get("index_config", {})
            # 根据知识库配置选择 dense / hybrid，避免 collection 字段和检索方式不匹配
            search_type = "hybrid" if kb.get("hybrid_search") else "dense"
            retriever = MilvusRetriever(
                search_type=search_type,
                collection_name=kb["collection_name"],
                nprobe=idx_cfg.get("nprobe"),
            )

            # 使用知识库自定义提示词时，也统一注入长期记忆和短期历史。
            kb_prompt_template = kb.get("prompt_template", "").strip()
            if kb_prompt_template:
                prompt = PromptTemplate(
                    template=(
                        "长期记忆（仅供理解用户长期任务背景，若为空或无关可忽略）：\n"
                        "{long_term_memory}\n\n"
                        "短期历史（最近 3 轮对话，仅用于理解指代关系和上下文连续性）：\n"
                        "{chat_history}\n\n"
                        + kb_prompt_template
                    ),
                    input_variables=["retrieve_context", "question", "chat_history", "long_term_memory"],
                )
            else:
                prompt = QUERY_PROMPT

            chain = (
                RunnableMap({
                    "retrieve_docs": itemgetter("question_for_retrieval") | retriever,
                    "question": lambda x: x["question"],
                    "chat_history": lambda x: x.get("chat_history", ""),
                    "long_term_memory": lambda x: x.get("long_term_memory", ""),
                })
                | RunnableMap({
                    # retrieve_docs 现在是 LangChain 标准 List[Document]
                    # retrieved_deal 内部会做去重、单 chunk 截断和总 token 预算控制
                    "retrieve_context": lambda x: retrieved_deal(x["retrieve_docs"]),
                    "retrieve_chunks": lambda x: _documents_to_chunks(x["retrieve_docs"]),
                    "question": lambda x: x["question"],
                    "chat_history": lambda x: x.get("chat_history", ""),
                    "long_term_memory": lambda x: x.get("long_term_memory", ""),
                })
                | RunnableMap({
                    "retrieve_context": lambda x: x["retrieve_context"],
                    "retrieve_chunks": lambda x: x["retrieve_chunks"],
                    "question": lambda x: x["question"],
                    "chat_history": lambda x: x.get("chat_history", ""),
                    "long_term_memory": lambda x: x.get("long_term_memory", ""),
                    "prompt": prompt,
                })
                | RunnableMap({
                    "retrieve_context": lambda x: x["retrieve_context"],
                    "retrieve_chunks": lambda x: x["retrieve_chunks"],
                    "chat_history": lambda x: x.get("chat_history", ""),
                    "long_term_memory": lambda x: x.get("long_term_memory", ""),
                    "answer": itemgetter("prompt") | model | StrOutputParser(),
                })
            )

            task = asyncio.create_task(chain.ainvoke({
                "question": request.question,
                "question_for_retrieval": question_for_retrieval,
                "chat_history": chat_history,
                "long_term_memory": long_term_memory,
            }))

            async for token in callback.aiter():
                yield f"event: token\ndata: {json.dumps({'type': 'token', 'token': token})}\n\n"

            result = await task

            summary_model = _create_model(
                model_config["provider"],
                model_config["model_name"],
                [],
                model_config.get("api_key", ""),
                streaming=False,
            )
            schedule_long_term_memory_update(
                model=summary_model,
                session_id=request.session_id,
                kb_id=request.kb_id,
                question=request.question,
                answer=result.get("answer", ""),
                short_term_history=chat_history,
            )

            done_data = {
                'type': 'done',
                'answer': result['answer'],
                'context': result['retrieve_context'],
                'chunks': result.get('retrieve_chunks', []),
                'chat_history': result.get('chat_history', ''),
                'long_term_memory': result.get('long_term_memory', ''),
            }
            yield f"event: done\ndata: {json.dumps(done_data, ensure_ascii=False)}\n\n"
        else:
            # 通用对话：不检索，直接调用模型
            chain = (
                RunnableMap({
                    "question": lambda x: x["question"],
                    "chat_history": lambda x: x.get("chat_history", ""),
                    "long_term_memory": lambda x: x.get("long_term_memory", ""),
                    "prompt": GENERAL_CHAT_PROMPT,
                })
                | RunnableMap({
                    "chat_history": lambda x: x.get("chat_history", ""),
                    "long_term_memory": lambda x: x.get("long_term_memory", ""),
                    "answer": itemgetter("prompt") | model | StrOutputParser(),
                })
            )

            task = asyncio.create_task(chain.ainvoke({
                "question": request.question,
                "chat_history": chat_history,
                "long_term_memory": long_term_memory,
            }))

            async for token in callback.aiter():
                yield f"event: token\ndata: {json.dumps({'type': 'token', 'token': token})}\n\n"

            result = await task

            #这里需要调用_append_short_term_memory()函数，才可以正在更新短期记忆，可在memory.py中实现该函数

            summary_model = _create_model(
                model_config["provider"],
                model_config["model_name"],
                [],
                model_config.get("api_key", ""),
                streaming=False,
            )
            schedule_long_term_memory_update(
                model=summary_model,
                session_id=request.session_id,
                kb_id=request.kb_id,
                question=request.question,
                answer=result.get("answer", ""),
                short_term_history=chat_history,
            )

            done_data = {
                'type': 'done',
                'answer': result.get('answer', ''),
                'context': '',
                'chat_history': result.get('chat_history', ''),
                'long_term_memory': result.get('long_term_memory', ''),
            }
            yield f"event: done\ndata: {json.dumps(done_data, ensure_ascii=False)}\n\n"

    except ValueError as e:
        yield f"event: error\ndata: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
    except Exception as e:
        logger.exception("Chat stream 处理异常")
        yield f"event: error\ndata: {json.dumps({'type': 'error', 'message': f'服务器内部错误: {str(e)}'})}\n\n"


@router.post("/stream")
async def chat_stream(request: ChatRequest):
    """流式对话：用户提问 → 检索知识库 → LLM 生成 → SSE 逐 token 返回"""
    return StreamingResponse(
        _stream_events(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
