import os
from typing import Annotated, TypedDict

# LangChain & LangGraph 核心组件
from langchain_core.messages import BaseMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

# 向量库与 Embedding
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# 使用 OpenAI 兼容接口接入 DeepSeek
from langchain_openai import ChatOpenAI

# ==========================================
# 1. 加载本地向量库（你刚生成的 2512 个完美切片）
# ==========================================
print("🧠 正在加载本地向量大脑...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cuda'}
)
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})


# ==========================================
# 2. 定义 Agent 的文献检索工具
# ==========================================
@tool
def query_academic_papers(query: str) -> str:
    """
    核心文献检索工具。
    当用户的提问涉及具体算法原理、实验对比指标（如具有挑战性的聚类指标等）、
    数据集细节或需要学术证据支持时，必须调用此工具。
    参数 query 应当是提炼后的英文或中文学术关键词。
    """
    print(f"\n[Agent 正在检索库中向量切片 🔍] 关键词: {query}")
    docs = retriever.invoke(query)
    # 将检索到的纯净 Markdown 文本拼接，完美保留公式与表格
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


# ==========================================
# 3. 初始化 DeepSeek 大脑并绑定工具
# ==========================================
from dotenv import load_dotenv

# 自动寻找并加载项目根目录下的 .env 文件
load_dotenv()

# 从环境变量中获取真实密钥
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY")

if not DEEPSEEK_API_KEY:
    raise ValueError("❌ 错误：在 .env 文件中未找到 DEEPSEEK_API_KEY！请检查文件内容。")

llm = ChatOpenAI(
    model="deepseek-chat",               
    api_key=DEEPSEEK_API_KEY,            # 现在的密钥是纯净的了
    base_url="https://api.deepseek.com/v1", 
    temperature=0.1                      
)

# 让 DeepSeek 拥有调用检索工具的能力
llm_with_tools = llm.bind_tools([query_academic_papers])


# ==========================================
# 4. 构建 LangGraph 状态图与短期记忆系统
# ==========================================
# 定义状态机的数据流：一个包含多轮对话、不断累加的 messages 列表
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# 定义思考节点
def call_deepseek_brain(state: AgentState):
    # DeepSeek 会在这里审视所有的对话历史（记忆），并决定下一步行动
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# 创建状态图
workflow = StateGraph(AgentState)

# 添加节点
workflow.add_node("chatbot", call_deepseek_brain)
workflow.add_node("tools", ToolNode([query_academic_papers]))

# 设置入口
workflow.set_entry_point("chatbot")

# 条件路由：如果 DeepSeek 认为需要查文献，走 tools 节点；否则直接结束回答
workflow.add_conditional_edges("chatbot", tools_condition)
workflow.add_edge("tools", "chatbot")

# 🔥 核心：挂载 LangGraph 原生内存检查点，实现完美的短期对话记忆
short_term_memory = MemorySaver()
agent_executor = workflow.compile(checkpointer=short_term_memory)


# ==========================================
# 5. 启动多轮对话终端
# ==========================================
if __name__ == "__main__":
    print("\n✅ 基于 LangGraph + DeepSeek 的学术级 RAG Agent 已成功上线！")
    print("💡 输入 'exit' 可退出。系统已挂载短期记忆，支持连续上下文追问。")
    print("-" * 60)
    
    # 线程配置：同一个 thread_id 代表同一个会话 Session
    # 只要 thread_id 不变，DeepSeek 就会永远记住你们之前的对话
    session_config = {"configurable": {"thread_id": "academic_research_session_01"}}
    
    while True:
        user_query = input("\n🧑‍🔬 你: ")
        if user_query.lower() in ['exit', 'quit', 'q']:
            print("再见！祝科研顺利！")
            break
            
        if not user_query.strip():
            continue
            
        # 将新问题送入状态机，并附带 Session ID
        state_output = agent_executor.stream(
            {"messages": [("user", user_query)]}, 
            session_config, 
            stream_mode="values"
        )
        
        # 实时捕获图遍历的最终决策输出
        for event in state_output:
            last_msg = event["messages"][-1]
            # 过滤掉调用工具的中间日志，只在控制台打印 DeepSeek 给出的最终学术文本
            if last_msg.type == "ai" and not last_msg.tool_calls:
                print(f"\n🤖 DeepSeek:\n{last_msg.content}")