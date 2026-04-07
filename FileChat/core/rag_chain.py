"""
RAG链 - 完整的检索增强生成流程
"""
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
import config
from .vector_store import VectorStoreManager
from .retriever import DocumentRetriever
from .utils import format_context


# RAG提示词模板
RAG_PROMPT = """你是一个专业的文档问答助手。请根据参考文档回答用户问题。

【回答规范】
1. 严格基于参考文档内容回答
2. 如果文档中没有相关信息，请明确说明
3. 回答应当准确、简洁

【参考文档】
{context}

【用户问题】
{question}

请回答："""

# 多轮对话提示词模板
MULTI_TURN_PROMPT = """你是一个专业的文档问答助手。请根据参考文档和对话历史回答用户问题。

【回答规范】
1. 严格基于参考文档内容回答
2. 结合对话历史理解问题上下文
3. 如果文档中没有相关信息，请明确说明

【参考文档】
{context}

【对话历史】
{history}

【用户问题】
{question}

请回答："""


class RAGChain:
    """
    RAG链
    负责：检索文档 + 生成回答
    """
    
    def __init__(self):
        # 初始化组件
        self.vector_manager = VectorStoreManager()
        self.vector_store = self.vector_manager.get_store()
        self.retriever = DocumentRetriever(self.vector_store)
        
        # 初始化LLM
        config.check_api_key()
        self.llm = ChatOpenAI(
            model=config.LLM_MODEL,
            api_key=config.DASHSCOPE_API_KEY,
            base_url=config.DASHSCOPE_BASE_URL,
            temperature=config.LLM_TEMPERATURE
        )
        
        # 初始化提示词
        self.rag_prompt = PromptTemplate(
            template=RAG_PROMPT,
            input_variables=["context", "question"]
        )
        self.multi_turn_prompt = PromptTemplate(
            template=MULTI_TURN_PROMPT,
            input_variables=["context", "history", "question"]
        )
    
    def run(self, question, history=""):
        """
        执行RAG流程（非流式）
        
        Args:
            question: 用户问题
            history: 对话历史（可选）
        
        Returns:
            包含answer、docs、context的字典
        """
        # Step 1: 检索文档
        docs = self.retriever.retrieve(question)
        
        # Step 2: 格式化上下文
        context = format_context(docs)
        
        # Step 3: 生成回答
        prompt = self._build_prompt(question, history, context)
        response = self.llm.invoke(prompt)
        
        return {
            "question": question,
            "answer": response.content,
            "docs": docs,
            "context": context
        }
    
    def stream(self, question, history=""):
        """
        执行RAG流程（流式输出）
        
        Args:
            question: 用户问题
            history: 对话历史（可选）
        
        Yields:
            每个生成的文本片段
        """
        # Step 1: 检索文档
        docs = self.retriever.retrieve(question)
        
        # Step 2: 格式化上下文
        context = format_context(docs)
        
        # Step 3: 流式生成回答
        prompt = self._build_prompt(question, history, context)
        
        for chunk in self.llm.stream(prompt):
            if chunk.content:
                yield chunk.content
    
    def _build_prompt(self, question, history, context):
        """构建提示词"""
        if history:
            return self.multi_turn_prompt.format(
                context=context,
                history=history,
                question=question
            )
        else:
            return self.rag_prompt.format(
                context=context,
                question=question
            )
