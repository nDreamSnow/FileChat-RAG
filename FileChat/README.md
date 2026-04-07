# FileChat RAG

基于 RAG（检索增强生成）的本地文档问答系统，支持 TXT/PDF 格式文档的智能检索与回答。

## 功能特性

- 📄 支持 TXT、PDF 格式文档加载
- 🔍 基于向量相似度的智能文档检索
- 🧠 Embedding相似度去重，避免重复内容
- 💬 支持多轮对话，自动维护对话历史
- 🤖 集成大语言模型生成回答
- 💾 向量库持久化存储（自动检测文档更新）
- 🔗 检索结果可追溯来源文档
- 🔐 环境变量管理 API Key

## 技术栈

- **Python 3.8+**
- **LangChain** - RAG流程编排框架
- **FAISS** - 本地向量数据库
- **DashScope** - Embedding & Qwen3 LLM
- **FastAPI** - Web API 框架

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env`，填入你的 DashScope API Key：

```bash
cp .env.example .env
```

编辑 `.env` 文件：

```
DASHSCOPE_API_KEY=your-api-key-here
```

### 3. 准备文档

将文档放入 `data/` 目录，支持 `.txt` 和 `.pdf` 格式。

### 4. 运行

**CLI 模式：**
```bash
python main.py
```

**API 服务模式：**
```bash
python api.py
```

首次运行会自动构建向量库，后续直接加载。

## 项目结构

```
FileChat/
├── main.py              # 主入口（CLI交互）
├── api.py               # FastAPI 服务入口
├── config.py            # 集中配置管理
├── core/                # 核心RAG模块
│   ├── __init__.py
│   ├── vector_store.py  # 向量库管理
│   ├── retriever.py     # 文档检索与去重
│   ├── rag_chain.py     # RAG完整流程
│   └── utils.py         # 工具函数（相似度计算等）
├── chat/                # 对话模块
│   ├── __init__.py
│   ├── history.py       # 对话历史管理
│   └── session.py       # 会话管理
├── data/                # 文档目录
├── vector_store/        # 向量库缓存（自动创建）
├── conversations/       # 对话历史存储
├── .env                 # 环境变量（git忽略）
├── .env.example         # 环境变量示例
└── requirements.txt     # 依赖列表
```

## 使用示例

### 多轮对话模式（默认）

```
==================================================
🤖 FileChat RAG - 文档问答系统
==================================================

支持的命令：
  [问题]      - 输入问题进行对话
  /history    - 查看对话历史
  /clear      - 清空对话历史
  /single     - 切换到单轮模式
  quit/exit   - 退出系统
==================================================

你: Python是什么？

🤖 助手: Python是一种高级编程语言...

📚 参考来源：
   [1] python_intro.txt

💬 当前对话轮数: 1

你: 它有什么特点？

🤖 助手: 根据文档，Python的特点包括...
```

### 单轮对话模式

```bash
python main.py --single
```

单轮模式不保存对话历史，适合一次性问答。

## 配置说明

编辑 `config.py` 调整以下配置：

### 模型配置

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `EMBEDDING_MODEL` | Embedding模型 | text-embedding-v1 |
| `LLM_MODEL` | 大语言模型 | qwen3-vl-235b-a22b-thinking |
| `LLM_TEMPERATURE` | 生成温度 | 0.7 |

### 文本分割配置

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `CHUNK_SIZE` | 文本分块大小 | 800 |
| `CHUNK_OVERLAP` | 分块重叠大小 | 100 |

### 检索配置

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `RETRIEVAL_K` | 返回文档数 | 3 |
| `FETCH_MULTIPLIER` | 检索倍数（扩大候选池） | 3 |
| `SIMILARITY_THRESHOLD` | 去重相似度阈值 | 0.95 |

### 对话配置

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `MAX_HISTORY` | 最大对话轮数 | 5 |
| `MAX_CONTEXT_TOKENS` | 上下文最大token数 | 2000 |

## API 接口

启动 API 服务后，访问 `http://localhost:8000/docs` 查看完整接口文档。

### 主要接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/chat` | POST | 多轮对话（流式输出） |
| `/chat/stream` | POST | 多轮对话（流式输出，别名） |
| `/query` | POST | 单轮查询（流式输出） |
| `/query/stream` | POST | 单轮查询（流式输出，别名） |
| `/upload` | POST | 上传文档 |
| `/documents` | GET | 列出所有文档 |
| `/documents/{filename}` | DELETE | 删除文档 |
| `/rebuild` | POST | 手动重建向量库 |
| `/sessions/{session_id}` | DELETE | 清除指定会话 |

### 流式输出示例

```python
import requests

# 流式对话
response = requests.post(
    "http://localhost:8000/chat/stream",
    json={"question": "Python是什么？"},
    stream=True
)

for line in response.iter_lines():
    if line:
        print(line.decode('utf-8'))
```

## License

MIT
