import itertools
import json
import logging
from typing import Any, Iterable, List, Optional

import numpy as np
from langchain.embeddings import CacheBackedEmbeddings
from langchain.retrievers import MultiQueryRetriever, RePhraseQueryRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models import BaseLLM
from langchain_core.output_parsers import BaseOutputParser
from langchain_core.retrievers import BaseRetriever
from milvus_model.hybrid import BGEM3EmbeddingFunction
from pydantic.v1 import BaseModel
from pymilvus import AnnSearchRequest, Collection, Hits, RRFRanker, WeightedRanker

from config import config
from src.prompt import MULTI_QUERY_PROMPT_TEMPLATE, RE_QUERY_PROMPT_TEMPLATE
from src.utils import MilvusUtils, get_cached_embedder, unique_objects_by_id

import warnings

warnings.filterwarnings("ignore", message=".*XLMRobertaTokenizerFast tokenizer.*")

logger = logging.getLogger(__name__)

# 检索上下文默认最多使用模型窗口的 40%。
# 如果你的模型上下文窗口更大或更小，可以在调用 retrieved_deal() 时覆盖 model_context_window / max_context_tokens。
DEFAULT_MODEL_CONTEXT_WINDOW = getattr(config, "MODEL_CONTEXT_WINDOW", 8192)
DEFAULT_CONTEXT_WINDOW_RATIO = getattr(config, "RAG_CONTEXT_WINDOW_RATIO", 0.4)
DEFAULT_MAX_CONTEXT_TOKENS = getattr(
    config,
    "RAG_MAX_CONTEXT_TOKENS",
    int(DEFAULT_MODEL_CONTEXT_WINDOW * DEFAULT_CONTEXT_WINDOW_RATIO),
)
DEFAULT_MAX_CHUNK_TOKENS = getattr(config, "RAG_MAX_CHUNK_TOKENS", 1024)


try:
    import tiktoken

    _TOKEN_ENCODER = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover - tiktoken 不可用时使用近似统计
    _TOKEN_ENCODER = None


def count_tokens(text: str) -> int:
    """统计文本 token 数。

    优先使用 tiktoken；如果环境没有 tiktoken，则使用一个保守近似值。
    对中文场景，近似统计不完全等于真实模型 tokenizer，但足够做上下文预算控制。
    """
    if not text:
        return 0
    if _TOKEN_ENCODER is not None:
        return len(_TOKEN_ENCODER.encode(text))
    # 兜底：中文按字符近似，英文按 4 字符约 1 token 近似；这里取更保守的 len(text) // 2。
    return max(1, len(text) // 2)


def truncate_text_by_tokens(text: str, max_tokens: int) -> str:
    """将文本截断到指定 token 数以内。"""
    if not text or max_tokens <= 0:
        return ""
    if count_tokens(text) <= max_tokens:
        return text

    if _TOKEN_ENCODER is not None:
        token_ids = _TOKEN_ENCODER.encode(text)[:max_tokens]
        return _TOKEN_ENCODER.decode(token_ids).rstrip() + "……"

    # 兜底近似截断
    approx_chars = max(1, max_tokens * 2)
    return text[:approx_chars].rstrip() + "……"


def _normalize_metadata(metadata: Any) -> dict:
    """将 Milvus 里取出的 metadata 统一转换成 dict。"""
    if metadata is None:
        return {}
    if isinstance(metadata, dict):
        return metadata
    if isinstance(metadata, str):
        try:
            parsed = json.loads(metadata)
            return parsed if isinstance(parsed, dict) else {"raw_metadata": metadata}
        except (json.JSONDecodeError, TypeError):
            return {"source": metadata}
    return {"raw_metadata": str(metadata)}


def _get_hit_field(hit: Any, field: str, default: Any = None) -> Any:
    """兼容不同 pymilvus Hit 对象的字段读取方式。"""
    try:
        if hasattr(hit, "entity") and hit.entity is not None:
            value = hit.entity.get(field)
            if value is not None:
                return value
    except Exception:
        pass

    try:
        value = getattr(hit, field)
        if value is not None:
            return value
    except Exception:
        pass

    try:
        return hit[field]
    except Exception:
        return default


def hit_to_document(hit: Any) -> Document:
    """将 Milvus Hit 转成 LangChain 标准 Document。

    这样 MilvusRetriever 就符合 LangChain BaseRetriever 的约定：
    _get_relevant_documents() 返回 List[Document]，而不是 pymilvus Hits。
    """
    text = _get_hit_field(hit, "text", "") or ""
    metadata = _normalize_metadata(_get_hit_field(hit, "metadata", {}))

    hit_id = _get_hit_field(hit, "id", None)
    if hit_id is None:
        hit_id = getattr(hit, "id", None)

    score = getattr(hit, "distance", None)
    metadata.update(
        {
            "id": str(hit_id) if hit_id is not None else "",
            "score": float(score) if score is not None else None,
        }
    )

    return Document(page_content=text, metadata=metadata)


def hits_to_documents(hits: Iterable[Any]) -> List[Document]:
    """批量将 Milvus Hits 转换为 LangChain Document，并按 id / 内容去重。"""
    docs: List[Document] = []
    seen = set()

    for hit in hits or []:
        doc = hit_to_document(hit)
        doc_id = doc.metadata.get("id")
        # 如果没有 id，则用 source + 文本前缀做兜底去重 key。
        dedup_key = doc_id or f"{doc.metadata.get('source', '')}:{doc.page_content[:120]}"
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        docs.append(doc)

    return docs


def deduplicate_documents(documents: Iterable[Document]) -> List[Document]:
    """对 LangChain Document 去重，优先按 metadata.id，其次按 source + 文本内容。"""
    result: List[Document] = []
    seen = set()

    for doc in documents or []:
        doc_id = doc.metadata.get("id") if isinstance(doc.metadata, dict) else None
        source = doc.metadata.get("source", "") if isinstance(doc.metadata, dict) else ""
        key = doc_id or f"{source}:{doc.page_content[:120]}"
        if key in seen:
            continue
        seen.add(key)
        result.append(doc)

    return result


class MilvusRetriever(BaseRetriever):
    """Milvus 检索器。

    注意：
    - LangChain 标准入口 `_get_relevant_documents()` 返回 `List[Document]`。
    - 如果评估模块或调试代码需要原始 pymilvus Hits，可调用 `get_relevant_hits()`。
    """

    milvus_client: Optional[MilvusUtils] = None
    embedder: Optional[CacheBackedEmbeddings] = None
    collection: Optional[Collection] = None
    search_type: Optional[str] = None
    bgem3_ef: Optional[BGEM3EmbeddingFunction] = None
    collection_name: Optional[str] = None
    nprobe: Optional[int] = None

    def __init__(
        self,
        search_type: str = config.MILVUS_RETRIEVER_SEARCH_TYPE,
        collection_name: Optional[str] = None,
        nprobe: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        object.__setattr__(self, "collection_name", collection_name or config.COLLECTION_NAME)
        object.__setattr__(self, "milvus_client", MilvusUtils())
        object.__setattr__(self, "collection", self.milvus_client.get_collection(self.collection_name))
        if not self.milvus_client.is_collection_loaded(collection_name=self.collection_name):
            self.collection.load()

        object.__setattr__(self, "search_type", search_type)
        object.__setattr__(self, "nprobe", nprobe if nprobe is not None else config.NPROBE)

        if search_type == "hybrid":
            object.__setattr__(
                self,
                "bgem3_ef",
                BGEM3EmbeddingFunction(use_fp16=config.BGEM3_USE_FP16, device=config.BGEM3_DEVICE),
            )
        else:
            object.__setattr__(self, "embedder", get_cached_embedder(config.EMBEDDINGS_CACHE_PATH))

    def _search_single_query(self, qry: str, k: Optional[int] = None) -> List[Any]:
        """普通 dense 检索，返回原始 Milvus Hits。"""
        try:
            logger.info("embedding and query vector execute. query is -> %s", qry)
            query_vector = self.embedder.embed_query(qry)
            query_vector = np.array([query_vector], dtype=np.float32).tolist()

            search_params = {
                "metric_type": config.METRIC_TYPE,
                "params": {"nprobe": self.nprobe},
            }

            results = self.collection.search(
                data=query_vector,
                anns_field=config.EMBEDDING_FIELD_NAME,
                param=search_params,
                limit=k or config.TOP_K,
                output_fields=["id", "text", "metadata"],
            )
            return results[0]
        except Exception as e:
            logger.error("Error occurred during search for query: %s, error: %s", qry, str(e))
            return []

    def get_relevant_hits(self, query: str, k: Optional[int] = None) -> List[Any]:
        """返回原始 pymilvus Hits，供评估模块或调试模块使用。"""
        query_list = [q for q in query.split("\n") if q.strip()]
        if not query_list:
            return []

        if self.search_type == "hybrid":
            result_list = [
                milvus_hybrid_retrieve(
                    collection=self.collection,
                    bgem3_ef=self.bgem3_ef,
                    query=qry,
                    k=k or config.TOP_K,
                    nprobe=self.nprobe,
                )
                for qry in query_list
            ]
        else:
            result_list = [self._search_single_query(qry, k=k) for qry in query_list]

        flat_list = list(itertools.chain.from_iterable(result_list))
        return unique_objects_by_id(flat_list)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
    ) -> List[Document]:
        """LangChain 标准检索入口：返回 List[Document]。"""
        hits = self.get_relevant_hits(query)
        return hits_to_documents(hits)


def retrieved_deal(
    documents: List[Document],
    *,
    max_context_tokens: Optional[int] = None,
    model_context_window: int = DEFAULT_MODEL_CONTEXT_WINDOW,
    context_window_ratio: float = DEFAULT_CONTEXT_WINDOW_RATIO,
    max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
) -> str:
    """将检索到的 Document 列表处理成 LLM 上下文。

    改进点：
    1. 输入使用 LangChain 标准 `List[Document]`。
    2. 对 chunk 去重。
    3. 对单个超长 chunk 做截断。
    4. 对总上下文做 token budget 控制，默认不超过模型窗口的约 40%。
    """
    if not documents:
        return ""

    # 兼容旧代码：如果传进来的仍然是 Milvus Hit，则先转换成 Document。
    first = documents[0]
    if not isinstance(first, Document):
        documents = hits_to_documents(documents)  # type: ignore[assignment]

    docs = deduplicate_documents(documents)
    budget = max_context_tokens or int(model_context_window * context_window_ratio)
    budget = max(1, budget)

    context_parts: List[str] = []
    used_tokens = 0

    for i, doc in enumerate(docs, start=1):
        metadata = doc.metadata or {}
        source = metadata.get("source") or metadata.get("filepath") or "未知来源"
        score = metadata.get("score")

        chunk_text = (doc.page_content or "").strip()
        if not chunk_text:
            continue

        chunk_text = truncate_text_by_tokens(chunk_text, max_chunk_tokens)
        source_line = f"—— 来源：{source}"
        if score is not None:
            source_line += f"；检索分数：{float(score):.4f}"

        part = f"[文本块 {i}]\n{chunk_text}\n{source_line}\n"
        part_tokens = count_tokens(part)

        if used_tokens + part_tokens > budget:
            remaining = budget - used_tokens
            # 如果还有一定空间，截断当前块后加入；否则直接停止。
            if remaining > 80:
                safe_overhead = count_tokens(f"[文本块 {i}]\n\n{source_line}\n")
                available_for_text = max(1, remaining - safe_overhead)
                truncated_text = truncate_text_by_tokens(chunk_text, available_for_text)
                part = f"[文本块 {i}]\n{truncated_text}\n{source_line}\n"
                context_parts.append(part)
            break

        context_parts.append(part)
        used_tokens += part_tokens

    return "\n".join(context_parts).strip()


def retrieved_deal_eval(documents: List[Document]) -> tuple[str, str]:
    """评估展示用：返回检索上下文和分数信息。"""
    if not documents:
        return "", ""

    if not isinstance(documents[0], Document):
        documents = hits_to_documents(documents)  # type: ignore[assignment]

    retrieved_context = retrieved_deal(documents)
    similarity_lines = []
    for i, doc in enumerate(documents, start=1):
        score = (doc.metadata or {}).get("score")
        similarity_lines.append(f"文本块 {i}: {float(score):.4f}" if score is not None else f"文本块 {i}: Nan")

    return retrieved_context, "\n".join(similarity_lines)


def query_rewrite_retriever(retriever: BaseRetriever, model: BaseLLM) -> BaseRetriever:
    retriever_from_llm = RePhraseQueryRetriever.from_llm(
        retriever=retriever,
        llm=model,
        prompt=RE_QUERY_PROMPT_TEMPLATE,
    )
    return retriever_from_llm


class LineListOutputParser(BaseOutputParser[List[str]]):
    def parse(self, text: str) -> List[str]:
        lines = text.strip().split("\n")
        return list(filter(None, lines))


def query_multi_retiever(retriever: BaseRetriever, model: BaseModel) -> BaseRetriever:
    output_parser = LineListOutputParser()
    llm_chain = MULTI_QUERY_PROMPT_TEMPLATE | model | output_parser

    retriever = MultiQueryRetriever(
        retriever=retriever,
        llm_chain=llm_chain,
        parser_key="lines",
    )

    return retriever


def milvus_hybrid_retrieve(
    collection: Collection,
    bgem3_ef: BGEM3EmbeddingFunction,
    query: str,
    k: int = config.TOP_K,
    rerank_method: str = config.RERANK_METHOD_RRF,
    nprobe: Optional[int] = None,
) -> List[Any]:
    """在 Milvus 中执行稠密和稀疏向量混合检索，并对结果进行重排。"""
    _nprobe = nprobe if nprobe is not None else config.NPROBE
    dense_params = {
        "metric_type": config.METRIC_TYPE,
        "params": {"nprobe": _nprobe},
    }
    sparse_params = {
        "metric_type": config.SPARSE_METRIC_TYPE,
        "params": {},
    }

    query_embeddings = bgem3_ef([query])

    dense_req = AnnSearchRequest(
        data=[query_embeddings["dense"][0]],
        anns_field=config.DENSE_VECTOR_FIELD,
        param=dense_params,
        limit=2 * k,
    )
    sparse_req = AnnSearchRequest(
        data=[query_embeddings["sparse"]._getrow(0)],
        anns_field=config.SPARSE_VECTOR_FIELD,
        param=sparse_params,
        limit=3 * k,
    )

    if rerank_method == config.RERANK_METHOD_WEIGHTED:
        dense_weights = config.DENSE_WEIGHTED
        sparse_weights = config.SPARSE_WEIGHTED
        rerank = WeightedRanker(dense_weights, sparse_weights)
    else:
        rerank = RRFRanker(config.RRF_K)

    # 可能会有多条提问，[0] 表示第一个提问的结果，由于我每次只上传一个提问，所以这里取 [0]。针对的 reqs=[dense_req, sparse_req]
    # reqs=[dense_req_1, sparse_req_1, dense_req_2, sparse_req_2],表示多条提问，[0] 表示第一个提问的结果，[1] 表示第二个提问的结果。
    results = collection.hybrid_search(
        reqs=[dense_req, sparse_req],
        rerank=rerank,
        limit=k,
        output_fields=["id", "text", "metadata"],
    )[0]

    return results
