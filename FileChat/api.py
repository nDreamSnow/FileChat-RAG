"""
FileChat RAG - FastAPI 服务
简单的文档问答 API 服务，支持流式输出
"""
import os
import sys
import uuid
import json

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import uvicorn

import config
from core import RAGChain
from chat import ChatSession
from core.vector_store import VectorStoreManager


# ============ 数据模型 ============

class ChatRequest(BaseModel):
    """对话请求"""
    question: str
    session_id: str = None


class ChatResponse(BaseModel):
    """对话响应"""
    answer: str
    sources: list
    session_id: str


class QueryRequest(BaseModel):
    """单轮查询请求"""
    question: str


class QueryResponse(BaseModel):
    """单轮查询响应"""
    answer: str
    sources: list


class UploadResponse(BaseModel):
    """上传响应"""
    success: bool
    message: str


# ============ 全局变量 ============

# 保存所有会话（实际项目应该用 Redis 或数据库）
sessions = {}

# 向量库管理器
vector_manager = None


def get_vector_manager():
    """获取向量库管理器（单例模式）"""
    global vector_manager
    if vector_manager is None:
        vector_manager = VectorStoreManager()
    return vector_manager


# ============ 辅助函数 ============

def format_sse(data: dict) -> str:
    """格式化SSE数据"""
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def get_or_create_session(session_id):
    """
    获取已有会话或创建新会话
    
    参数:
        session_id: 会话ID，如果为None则创建新会话
    
    返回:
        (session_id, session对象)
    """
    if session_id and session_id in sessions:
        return session_id, sessions[session_id]
    
    # 创建新会话
    new_id = session_id or str(uuid.uuid4())
    storage_path = os.path.join(config.CONVERSATION_PATH, f"{new_id}.json")
    session = ChatSession(storage_path=storage_path)
    sessions[new_id] = session
    
    return new_id, session


def doc_to_dict(doc):
    """
    将文档对象转换为字典
    
    参数:
        doc: Document对象
    
    返回:
        包含文件名和内容的字典
    """
    return {
        "filename": doc.metadata.get("filename", "未知"),
        "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
    }


# ============ 创建 FastAPI 应用 ============

app = FastAPI(
    title="FileChat RAG API",
    description="文档问答系统 API",
    version="1.0.0"
)


# ============ API 路由 ============

@app.get("/")
def hello():
    """服务根路径，返回欢迎信息"""
    return {"message": "FileChat RAG API 服务运行中"}


@app.post("/chat")
def chat(request: ChatRequest):
    """
    多轮对话接口（流式输出）
    
    支持会话保持，自动维护对话历史，使用 SSE 格式返回流式响应
    """
    try:
        # 获取或创建会话
        session_id, session = get_or_create_session(request.session_id)
        
        # 获取历史上下文
        history_text = session.history.get_history_text()
        
        # 创建RAG链进行流式生成
        rag = RAGChain()
        
        # 收集完整回答用于保存历史
        full_answer = []
        
        def generate():
            nonlocal full_answer
            for chunk in rag.stream(request.question, history=history_text):
                full_answer.append(chunk)
                yield format_sse({'content': chunk})
            
            # 保存对话历史
            answer = "".join(full_answer)
            session.history.add_user(request.question)
            session.history.add_ai(answer)
            session.history.save()
            
            # 返回会话ID和结束标记
            yield format_sse({'session_id': session_id, 'done': True})
            yield "data: [DONE]\n\n"
        
        return StreamingResponse(
            generate(),
            media_type="text/event-stream"
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 保留 /chat/stream 作为别名，兼容旧版本
@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    """
    多轮对话接口（流式输出）
    
    使用 SSE 格式返回流式响应，同时保存对话历史
    """
    try:
        # 获取或创建会话
        session_id, session = get_or_create_session(request.session_id)
        
        # 获取历史上下文
        history_text = session.history.get_history_text()
        
        # 创建RAG链进行流式生成
        rag = RAGChain()
        
        # 收集完整回答用于保存历史
        full_answer = []
        
        def generate():
            nonlocal full_answer
            for chunk in rag.stream(request.question, history=history_text):
                full_answer.append(chunk)
                yield format_sse({'content': chunk})
            
            # 保存对话历史
            answer = "".join(full_answer)
            session.history.add_user(request.question)
            session.history.add_ai(answer)
            session.history.save()
            
            # 返回会话ID和结束标记
            yield format_sse({'session_id': session_id, 'done': True})
            yield "data: [DONE]\n\n"
        
        return StreamingResponse(
            generate(),
            media_type="text/event-stream"
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query")
def query(request: QueryRequest):
    """
    单轮查询接口（流式输出）
    
    无历史记录，每次独立查询，使用 SSE 格式返回流式响应
    """
    try:
        rag = RAGChain()
        
        def generate():
            for chunk in rag.stream(request.question):
                yield format_sse({'content': chunk})
            yield "data: [DONE]\n\n"
        
        return StreamingResponse(
            generate(),
            media_type="text/event-stream"
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 保留 /query/stream 作为别名，兼容旧版本
@app.post("/query/stream")
def query_stream(request: QueryRequest):
    """
    单轮查询接口（流式输出）
    
    使用 SSE 格式返回流式响应
    """
    try:
        rag = RAGChain()
        
        def generate():
            for chunk in rag.stream(request.question):
                yield format_sse({'content': chunk})
            yield "data: [DONE]\n\n"
        
        return StreamingResponse(
            generate(),
            media_type="text/event-stream"
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload", response_model=UploadResponse)
def upload_file(file: UploadFile = File(...)):
    """
    上传文档接口
    
    支持 .txt 和 .pdf 格式，上传后自动重建向量库
    """
    try:
        # 检查文件类型
        if not (file.filename.endswith(".txt") or file.filename.endswith(".pdf")):
            raise HTTPException(
                status_code=400, 
                detail=f"不支持的文件格式: {file.filename}，仅支持 .txt 和 .pdf"
            )
        
        # 保存文件
        file_path = os.path.join(config.DATA_DIR, file.filename)
        content = file.file.read()
        with open(file_path, "wb") as f:
            f.write(content)
        
        # 重建向量库
        get_vector_manager().build()
        
        return UploadResponse(
            success=True,
            message=f"文件 {file.filename} 上传成功，向量库已重建"
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"上传失败: {str(e)}")


@app.get("/documents")
def list_documents():
    """列出已上传的所有文档"""
    try:
        documents = []
        if os.path.exists(config.DATA_DIR):
            for filename in os.listdir(config.DATA_DIR):
                file_path = os.path.join(config.DATA_DIR, filename)
                if os.path.isfile(file_path):
                    file_size = os.path.getsize(file_path)
                    documents.append({
                        "filename": filename,
                        "size": file_size
                    })
        
        return {"documents": documents}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/documents/{filename}")
def delete_document(filename: str):
    """删除指定文档"""
    try:
        file_path = os.path.join(config.DATA_DIR, filename)
        
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="文件不存在")
        
        os.remove(file_path)
        
        # 重建向量库
        get_vector_manager().build()
        
        return {"success": True, "message": f"文件 {filename} 已删除"}
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/rebuild")
def rebuild_vector_store():
    """手动重建向量库"""
    try:
        get_vector_manager().build()
        
        return {"success": True, "message": "向量库重建完成"}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/sessions/{session_id}")
def clear_session(session_id: str):
    """清除指定会话"""
    try:
        if session_id in sessions:
            del sessions[session_id]
        
        # 删除持久化文件
        storage_path = os.path.join(config.CONVERSATION_PATH, f"{session_id}.json")
        if os.path.exists(storage_path):
            os.remove(storage_path)
        
        return {"success": True, "message": f"会话 {session_id} 已清除"}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============ 启动入口 ============

if __name__ == "__main__":
    # 检查 API Key
    try:
        config.check_api_key()
        print("✓ API Key 配置检查通过")
    except ValueError as e:
        print(f"✗ 错误: {e}")
        sys.exit(1)
    
    # 初始化向量库
    print("正在初始化向量库...")
    get_vector_manager().get_store()
    print("✓ 向量库初始化完成")
    
    # 确保目录存在
    os.makedirs(config.DATA_DIR, exist_ok=True)
    os.makedirs(config.CONVERSATION_PATH, exist_ok=True)
    
    print("\n" + "=" * 50)
    print("FileChat RAG API 服务启动")
    print("=" * 50)
    print("接口地址: http://localhost:8000")
    print("API文档:  http://localhost:8000/docs")
    print("=" * 50 + "\n")
    
    # 启动服务
    uvicorn.run(app, host="0.0.0.0", port=8000)
