"""
对话会话管理 - 整合RAG和对话历史
"""
import config
from .history import ChatHistory
from core import RAGChain


class ChatSession:
    """
    对话会话
    
    整合RAG链和对话历史，提供完整的对话体验
    """
    
    def __init__(self, storage_path=None):
        self.rag = RAGChain()
        self.history = ChatHistory(
            max_turns=config.MAX_HISTORY,
            storage_path=storage_path
        )
    
    def chat(self, question):
        """
        进行一轮对话
        
        Args:
            question: 用户问题
        
        Returns:
            包含回答和元数据的字典
        """
        # 获取历史上下文
        history_text = self.history.get_history_text()
        
        # 执行RAG（流式）
        full_answer = []
        for chunk in self.rag.stream(question, history=history_text):
            full_answer.append(chunk)
        answer = "".join(full_answer)
        
        # 获取检索的文档
        docs = self.rag.retriever.retrieve(question)
        
        # 记录到历史
        self.history.add_user(question)
        self.history.add_ai(answer)
        self.history.save()
        
        return {
            "question": question,
            "answer": answer,
            "docs": docs,
            "history_turns": len(self.history)
        }
    
    def show_history(self):
        """显示对话历史"""
        if not self.history.messages:
            print("（暂无对话历史）")
            return
        
        print("-" * 40)
        print("对话历史")
        print("-" * 40)
        
        for i, msg in enumerate(self.history.messages, 1):
            icon = "👤" if msg.role == "human" else "🤖"
            name = "用户" if msg.role == "human" else "助手"
            content = msg.content[:80]
            if len(msg.content) > 80:
                content += "..."
            print(f"\n{i}. {icon} {name}: {content}")
        
        print("-" * 40)
    
    def clear(self):
        """清空会话"""
        self.history.clear()
        print("对话历史已清空")
