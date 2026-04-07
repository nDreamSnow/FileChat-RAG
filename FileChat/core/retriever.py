"""
检索模块 - 文档检索和去重
"""
import config
from .utils import cosine_similarity, jaccard_similarity, get_embeddings


class DocumentRetriever:
    """
    文档检索器
    负责：检索相关文档、去重、过滤
    """
    
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.embeddings = None  # 延迟加载
    
    def _get_embeddings(self):
        """获取embedding模型（延迟加载）"""
        if self.embeddings is None:
            self.embeddings = get_embeddings()
        return self.embeddings
    
    def retrieve(self, query, k=None):
        """
        检索相关文档
        
        流程：
        1. 多检索（扩大候选池）
        2. 过滤短内容
        3. Embedding去重
        """
        k = k or config.RETRIEVAL_K
        fetch_k = k * config.FETCH_MULTIPLIER
        
        # Step 1: 检索更多文档
        docs = self.vector_store.similarity_search(query, k=fetch_k)
        
        # Step 2: 过滤太短的文档
        docs = [d for d in docs if len(d.page_content.strip()) >= config.MIN_CHUNK_LENGTH]
        
        if not docs:
            return []
        
        # Step 3: Embedding去重
        unique_docs = self._deduplicate(docs, k)
        
        return unique_docs
    
    def _deduplicate(self, docs, max_docs):
        """
        基于Embedding相似度去重
        
        策略：
        - 计算所有文档的embedding
        - 贪心选择：保留与已选文档相似度都低于阈值的
        - 优先保留排序靠前的（相关性更高）
        """
        if len(docs) <= 1:
            return docs
        
        # 提取文本
        texts = [doc.page_content for doc in docs]
        
        # 批量计算embedding
        try:
            embedding_model = self._get_embeddings()
            embeddings = embedding_model.embed_documents(texts)
        except Exception as e:
            print(f"Embedding计算失败，使用文本去重: {e}")
            return self._deduplicate_by_text(docs, max_docs)
        
        # 贪心去重
        unique_docs = []
        unique_embeddings = []
        
        for doc, emb in zip(docs, embeddings):
            is_duplicate = False
            
            # 与已保留的文档比较
            for existing_emb in unique_embeddings:
                similarity = cosine_similarity(emb, existing_emb)
                if similarity >= config.SIMILARITY_THRESHOLD:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_docs.append(doc)
                unique_embeddings.append(emb)
                
                if len(unique_docs) >= max_docs:
                    break
        
        # 输出去重统计
        if len(docs) > len(unique_docs):
            removed_count = len(docs) - len(unique_docs)
            print(f"  去重: 从 {len(docs)} 个文档中移除 {removed_count} 个重复项")
        
        return unique_docs
    
    def _deduplicate_by_text(self, docs, max_docs):
        """
        基于文本相似度的降级去重方案
        
        使用Jaccard相似度
        """
        unique_docs = []
        
        for doc in docs:
            is_duplicate = False
            
            for existing in unique_docs:
                similarity = jaccard_similarity(doc.page_content, existing.page_content)
                if similarity >= 0.8:  # 文本相似度阈值
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_docs.append(doc)
                if len(unique_docs) >= max_docs:
                    break
        
        return unique_docs
