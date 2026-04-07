"""
向量库管理 - 构建和加载向量库
"""
import os
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
import config
from .utils import get_embeddings, load_documents


class VectorStoreManager:
    """
    向量库管理器
    负责：构建、保存、加载向量库
    """
    
    def __init__(self):
        self.embeddings = get_embeddings()
        self.vector_store = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", "。", "，", " ", ""]
        )
    
    def _get_latest_mtime(self, folder_path):
        """获取文件夹中最新文件的修改时间"""
        latest = 0
        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)
            if os.path.isfile(file_path):
                latest = max(latest, os.path.getmtime(file_path))
        return latest
    
    def need_rebuild(self):
        """检查是否需要重建向量库"""
        faiss_path = os.path.join(config.VECTOR_STORE_PATH, "index.faiss")
        pkl_path = os.path.join(config.VECTOR_STORE_PATH, "index.pkl")
        
        # 文件不存在需要重建
        if not os.path.exists(faiss_path) or not os.path.exists(pkl_path):
            return True
        
        # 数据文件比索引新需要重建
        index_mtime = os.path.getmtime(faiss_path)
        data_mtime = self._get_latest_mtime(config.DATA_DIR)
        
        return data_mtime > index_mtime
    
    def build(self):
        """构建向量库"""
        print("正在构建向量库...")
        
        # 检查数据目录
        if not os.path.exists(config.DATA_DIR):
            os.makedirs(config.DATA_DIR, exist_ok=True)
            print("数据目录不存在，已创建空目录")
            return None
        
        # 1. 加载文档
        documents = load_documents(config.DATA_DIR)
        print(f"加载了 {len(documents)} 个原始文档")
        
        if not documents:
            print("警告：没有找到任何文档")
            return None
        
        # 2. 分割文档
        split_docs = self.text_splitter.split_documents(documents)
        print(f"分割为 {len(split_docs)} 个文本块")
        
        # 3. 创建向量库
        self.vector_store = FAISS.from_documents(split_docs, self.embeddings)
        
        # 4. 保存向量库
        os.makedirs(config.VECTOR_STORE_PATH, exist_ok=True)
        self.vector_store.save_local(config.VECTOR_STORE_PATH)
        
        # 统计
        unique_files = len(set(doc.metadata.get("filename", "") for doc in split_docs))
        print(f"向量库构建完成，来源 {unique_files} 个文件")
        
        return self.vector_store
    
    def load(self):
        """加载向量库"""
        print("正在加载向量库...")
        self.vector_store = FAISS.load_local(
            config.VECTOR_STORE_PATH,
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        print("向量库加载完成")
        return self.vector_store
    
    def get_store(self):
        """获取向量库（自动判断构建或加载）"""
        if self.vector_store is None:
            if self.need_rebuild():
                self.build()
            else:
                self.load()
        return self.vector_store
