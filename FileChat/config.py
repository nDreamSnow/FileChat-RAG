"""
配置文件 - 集中管理所有配置项
"""
import os
import logging
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============ 路径配置 ============
DATA_DIR = "data"
VECTOR_STORE_PATH = "vector_store"
CONVERSATION_PATH = "conversations"

# ============ API配置 ============
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# ============ 模型配置 ============
EMBEDDING_MODEL = "text-embedding-v1"
LLM_MODEL = "qwen3-vl-235b-a22b-thinking"
LLM_TEMPERATURE = 0.7

# ============ 文本分割配置 ============
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# ============ 检索配置 ============
RETRIEVAL_K = 3              # 返回文档数
FETCH_MULTIPLIER = 3         # 检索倍数
MIN_CHUNK_LENGTH = 20        # 最小块长度
SIMILARITY_THRESHOLD = 0.95  # 去重阈值

# ============ 对话配置 ============
MAX_HISTORY = 5              # 最大对话轮数
MAX_CONTEXT_TOKENS = 2000    # 上下文最大token数


def check_api_key():
    """检查API Key是否配置"""
    if not DASHSCOPE_API_KEY:
        raise ValueError(
            "未设置 DASHSCOPE_API_KEY 环境变量，\n"
            "请复制 .env.example 为 .env 并填入你的API Key"
        )
