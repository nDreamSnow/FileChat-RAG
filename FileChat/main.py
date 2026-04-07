"""
FileChat RAG - 主入口

基于RAG（检索增强生成）的本地文档问答系统
"""
import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from chat import ChatSession
from core import RAGChain


def print_banner():
    """打印启动横幅"""
    print("\n" + "=" * 50)
    print("FileChat RAG - 文档问答系统")
    print("=" * 50)
    print("\n支持的命令：")
    print("  [问题]      - 输入问题进行对话")
    print("  /history    - 查看对话历史")
    print("  /clear      - 清空对话历史")
    print("  /single     - 切换到单轮模式")
    print("  quit/exit   - 退出系统")
    print("=" * 50 + "\n")


def run_multi_turn_mode():
    """多轮对话模式"""
    # 创建会话（自动加载历史）
    session = ChatSession(
        storage_path=os.path.join(config.CONVERSATION_PATH, "history.json")
    )
    
    print_banner()
    
    # 显示恢复的历史
    if len(session.history) > 0:
        print(f"已恢复 {len(session.history)} 轮历史对话\n")
    
    # 对话循环
    while True:
        try:
            user_input = input("你: ").strip()
            
            if not user_input:
                continue
            
            # 处理命令
            if user_input.lower() in ["quit", "exit", "退出"]:
                print("\n再见！")
                break
            
            elif user_input == "/history":
                session.show_history()
                continue
            
            elif user_input == "/clear":
                session.clear()
                continue
            
            elif user_input == "/single":
                print("\n切换到单轮模式...\n")
                run_single_mode()
                break
            
            # 执行对话（流式输出）
            print("\n助手: ", end="", flush=True)
            
            # 获取历史上下文
            history_text = session.history.get_history_text()
            
            # 流式生成回答
            full_answer = []
            for chunk in session.rag.stream(user_input, history=history_text):
                print(chunk, end="", flush=True)
                full_answer.append(chunk)
            answer = "".join(full_answer)
            print("\n")
            
            # 获取检索的文档
            docs = session.rag.retriever.retrieve(user_input)
            
            # 记录到历史
            session.history.add_user(user_input)
            session.history.add_ai(answer)
            session.history.save()
            
            # 显示来源
            if docs:
                print("参考来源：")
                for i, doc in enumerate(docs, 1):
                    filename = doc.metadata.get('filename', '未知')
                    print(f"   [{i}] {filename}")
                print()
            
            # 显示轮数
            print(f"当前对话轮数: {len(session.history)}\n")
            
        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"\n错误: {e}\n")


def run_single_mode():
    """单轮对话模式"""
    print("\n" + "=" * 50)
    print("单轮对话模式（无历史记录）")
    print("=" * 50)
    print("提示：输入 /multi 切换到多轮模式\n")
    
    # 创建RAG链
    rag = RAGChain()
    
    while True:
        try:
            user_input = input("你: ").strip()
            
            if not user_input:
                continue
            
            # 处理命令
            if user_input.lower() in ["quit", "exit", "退出"]:
                print("\n再见！")
                break
            
            elif user_input == "/multi":
                print("\n切换到多轮模式...\n")
                run_multi_turn_mode()
                break
            
            # 执行RAG（流式输出）
            print("\n助手: ", end="", flush=True)
            docs = rag.retriever.retrieve(user_input)
            for chunk in rag.stream(user_input):
                print(chunk, end="", flush=True)
            print("\n")
            
            # 显示来源
            if docs:
                print("参考来源：")
                for i, doc in enumerate(docs, 1):
                    filename = doc.metadata.get('filename', '未知')
                    print(f"   [{i}] {filename}")
                print()
            
        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"\n错误: {e}\n")


def main():
    """主函数"""
    # 检查API Key
    try:
        config.check_api_key()
    except ValueError as e:
        print(f"\n❌ {e}\n")
        return
    
    # 检查命令行参数
    if len(sys.argv) > 1 and sys.argv[1] == "--single":
        run_single_mode()
    else:
        run_multi_turn_mode()


if __name__ == "__main__":
    main()
