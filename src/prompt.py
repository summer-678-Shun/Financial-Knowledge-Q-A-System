from langchain_core.prompts import PromptTemplate

check_prompt_template = """你是一位十分熟悉国家金融监督管理总局政策法规的专家，请判断下面问题是否和国家金融监督总局的政策法规相关，相关请回答：YES，不想关请回答：NO，不允许其它回答，不允许在答案中添加其他任何成分。
问题: {question}
"""

CHECK_NFRA_PROMPT = PromptTemplate(
    template=check_prompt_template, input_variables=["question"]
)

# 初始版本
prompt_template = """你是一位十分熟悉国家金融监督管理总局政策法规的专家，请你结合以下内容回答问题:
{retrieve_context}

问题: {question}
"""
# 更新版本，增加了回答要求
prompt_template_2 = """你是一位十分熟悉国家金融监督管理总局政策法规的专家，请你结合长期记忆、短期历史和知识库上下文回答问题。

长期记忆（仅供理解用户长期任务背景，若为空或无关可忽略）：
{long_term_memory}

短期历史（最近 3 轮对话，仅用于理解指代关系和上下文连续性）：
{chat_history}

知识库上下文（回答应优先依据这里的内容）：
{retrieve_context}

当前问题: {question}

#要求：
1. 回答要简洁明了，通俗易懂
2. 要符合国家金融监督管理总局政策法规或当前知识库内容
3. 如果当前问题依赖“它、这个、上述内容”等指代，请结合短期历史理解
4. 不要把长期记忆当作事实依据，事实性回答应优先依据知识库上下文
"""

QUERY_PROMPT = PromptTemplate(
    template=prompt_template_2,
    input_variables=["retrieve_context", "question", "chat_history", "long_term_memory"],
)

re_query_prompt_template = """您是 AI 语言模型助手。您的任务是生成给定问题的3个不同问法，用来从矢量数据库中检索相关文档。
通过对问题生成多个不同的问法，来克服基于内积（IP）的相似性检索的一些限制。提供这些用换行符分隔的替代问题，不要给出多余的回答。
问题：{question}"""
RE_QUERY_PROMPT_TEMPLATE = PromptTemplate(
    template=re_query_prompt_template, input_variables=["question"]
)

multi_query_prompt_template = """您是 AI 语言模型助手。您的任务是生成给定用户问题的3个不同版本，用来从矢量数据库中检索相关文档。
通过对用户问题生成多个视角，来帮助用户克服基于内积（IP）的相似性搜索的一些限制。提供这些用换行符分隔的替代问题，不要给出多余的回答。
问题：{question}"""
MULTI_QUERY_PROMPT_TEMPLATE = PromptTemplate(
    template=multi_query_prompt_template, input_variables=["question"]
)

hyde_query_prompt_template = """您是一位非常熟悉国家金融监督总局政策法规的专家。您的任务是根据问题补充合理、合适的知识，用来从矢量数据库中
检索出最相关的国家金融监督总局的政策法规条文。通过对问题的补充和扩展，来克服基于内积（IP）的相似性搜索的一些限制。提供最终的结果，不要给出多余的回答。
问题：{question}"""

hyde_query_prompt_template_2 = """您是一位非常熟悉国家金融监督总局政策法规的专家。您的任务是根据问题进行合理、合适的扩展，用来从矢量数据库中
检索出最相关的国家金融监督总局的政策法规条文。通过对问题的扩展，来克服基于内积（IP）的相似性搜索的一些限制。只提供扩展后的问题，不要给出多余的回答。
问题：{question}"""

hyde_query_prompt_template_3 = """请根据问题进行合理、合适的扩展。只提供扩展后的问题，不要给出多余的回答。
问题：{question}"""
HYDE_QUERY_PROMPT = PromptTemplate(
    template=hyde_query_prompt_template_3, input_variables=["question"]
)

# 通用对话（不选知识库时使用）
GENERAL_CHAT_TEMPLATE = """你是一个智能 AI 助手，请结合长期记忆和短期历史回答用户的问题。

长期记忆（仅供理解用户长期任务背景，若为空或无关可忽略）：
{long_term_memory}

短期历史（最近 3 轮对话，仅用于理解上下文连续性）：
{chat_history}

当前问题: {question}

请给出有用、准确、简洁的回答。"""

GENERAL_CHAT_PROMPT = PromptTemplate(
    template=GENERAL_CHAT_TEMPLATE,
    input_variables=["question", "chat_history", "long_term_memory"],
)
