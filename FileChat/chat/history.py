"""
对话历史管理
"""
import json
import os
from datetime import datetime


class Message:
    """单条消息"""
    
    def __init__(self, role, content, timestamp=None):
        self.role = role
        self.content = content
        if timestamp is None:
            self.timestamp = datetime.now().isoformat()
        else:
            self.timestamp = timestamp
    
    def to_dict(self):
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp
        }
    
    @classmethod
    def from_dict(cls, data):
        return cls(
            role=data["role"],
            content=data["content"],
            timestamp=data.get("timestamp", "")
        )


class ChatHistory:
    """
    对话历史管理器
    
    功能：
    - 保存多轮对话
    - 控制历史长度
    - 持久化到文件
    """
    
    def __init__(self, max_turns=5, storage_path=None):
        self.max_turns = max_turns
        self.storage_path = storage_path
        self.messages = []
        
        # 尝试加载历史
        if storage_path and os.path.exists(storage_path):
            self.load()
    
    def add(self, role, content):
        """添加消息"""
        self.messages.append(Message(role=role, content=content))
        self._trim()
    
    def add_user(self, content):
        """添加用户消息"""
        self.add("human", content)
    
    def add_ai(self, content):
        """添加AI消息"""
        self.add("ai", content)
    
    def get_recent(self, n=None):
        """获取最近的消息"""
        if n is None:
            return self.messages.copy()
        return self.messages[-n:]
    
    def get_history_text(self, max_messages=4):
        """
        获取格式化的历史文本
        
        用于构建多轮对话的上下文
        """
        recent = self.get_recent(max_messages)
        lines = []
        
        for msg in recent:
            role_name = "用户" if msg.role == "human" else "助手"
            # 限制长度
            content = msg.content[:150]
            if len(msg.content) > 150:
                content += "..."
            lines.append(f"{role_name}: {content}")
        
        return "\n".join(lines)
    
    def clear(self):
        """清空历史"""
        self.messages = []
    
    def _trim(self):
        """修剪历史长度"""
        # 保留最近N轮（每轮2条消息）
        max_messages = self.max_turns * 2
        if len(self.messages) > max_messages:
            self.messages = self.messages[-max_messages:]
    
    def save(self):
        """保存到文件"""
        if not self.storage_path:
            return
        
        data = {
            "updated_at": datetime.now().isoformat(),
            "messages": [m.to_dict() for m in self.messages]
        }
        
        os.makedirs(os.path.dirname(self.storage_path), exist_ok=True)
        with open(self.storage_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def load(self):
        """从文件加载"""
        if not self.storage_path or not os.path.exists(self.storage_path):
            return
        
        try:
            with open(self.storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            self.messages = [
                Message.from_dict(m) for m in data.get("messages", [])
            ]
        except Exception as e:
            print(f"加载历史失败: {e}")
    
    def __len__(self):
        """返回对话轮数"""
        return len(self.messages) // 2
