"""
工具函数 - 通用辅助函数、文档加载、Embedding模型管理
"""
import os
import math
from langchain.schema import Document
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_community.embeddings import DashScopeEmbeddings
import config


# ============ Embedding模型管理 ============

_embeddings_instance = None


def get_embeddings():
    """
    获取embedding模型实例
    
    使用 LangChain 的 DashScopeEmbeddings，专门用于通义千问
    """
    global _embeddings_instance
    if _embeddings_instance is None:
        config.check_api_key()
        _embeddings_instance = DashScopeEmbeddings(
            model=config.EMBEDDING_MODEL,
            dashscope_api_key=config.DASHSCOPE_API_KEY
        )
    return _embeddings_instance


# ============ 文档加载 ============

def load_documents(folder_path):
    """
    加载文件夹中的所有文档
    
    支持格式：
    - .txt 文本文件
    - .pdf PDF文件
    
    Args:
        folder_path: 文档文件夹路径
    
    Returns:
        Document对象列表
    """
    documents = []
    
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        
        # 跳过非文件项
        if not os.path.isfile(file_path):
            continue
        
        # 获取文件信息
        file_stat = os.stat(file_path)
        
        # 加载TXT文件
        if filename.endswith(".txt"):
            loader = TextLoader(file_path, encoding="utf-8")
            docs = loader.load()
            
            # 添加元数据
            for doc in docs:
                doc.metadata.update({
                    "filename": filename,
                    "filepath": file_path,
                    "size": file_stat.st_size,
                    "type": "txt"
                })
            
            documents.extend(docs)
        
        # 加载PDF文件
        elif filename.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
            docs = loader.load()
            
            # 添加元数据
            for doc in docs:
                doc.metadata.update({
                    "filename": filename,
                    "filepath": file_path,
                    "size": file_stat.st_size,
                    "type": "pdf"
                })
            
            documents.extend(docs)
    
    return documents


# ============ 相似度计算工具 ============

def cosine_similarity(vec1, vec2):
    """
    计算两个向量的余弦相似度
    
    返回值范围：-1（完全相反）到 1（完全相同）
    """
    def vector_length(v):
        total = 0
        for x in v:
            total += x * x
        return math.sqrt(total)
    
    norm1 = vector_length(vec1)
    norm2 = vector_length(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    dot_product = 0
    for i in range(len(vec1)):
        dot_product += vec1[i] * vec2[i]
    
    return dot_product / (norm1 * norm2)


def jaccard_similarity(text1, text2, n=3):
    """
    计算两段文本的Jaccard相似度
    
    使用字符n-gram计算
    """
    text1 = text1.lower().replace(" ", "")
    text2 = text2.lower().replace(" ", "")
    
    set1 = set()
    set2 = set()
    
    for i in range(len(text1) - n + 1):
        set1.add(text1[i:i+n])
    
    for i in range(len(text2) - n + 1):
        set2.add(text2[i:i+n])
    
    if len(set1) == 0 or len(set2) == 0:
        return 0.0
    
    intersection = 0
    for item in set1:
        if item in set2:
            intersection += 1
    
    union = len(set1) + len(set2) - intersection
    
    if union == 0:
        return 0.0
    
    return intersection / union


# ============ 上下文格式化 ============

def format_context(docs):
    """
    将文档格式化为上下文字符串
    
    格式：
    [文档 1] 来源：xxx.txt
    文档内容...
    
    [文档 2] 来源：yyy.txt
    文档内容...
    """
    if not docs:
        return "（未找到相关文档）"
    
    parts = []
    for i, doc in enumerate(docs, 1):
        filename = doc.metadata.get("filename", "未知来源")
        content = doc.page_content.strip()
        parts.append(f"[文档 {i}] 来源：{filename}\n{content}")
    
    return "\n\n---\n\n".join(parts)
