import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_openai import ChatOpenAI
from langchain_classic.chains import RetrievalQA
# 1. 加载环境变量
load_dotenv()

def init_system():
    print("⏳ 正在初始化 RAG 核心系统与本地向量库，请稍候...\n")
    
    # 加载本地 Embedding 模型和 Chroma 数据库
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cuda'} # 继续使用显卡加速
    )
    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    chroma_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 加载文献供 BM25 使用 (静默加载)
    loader = PyPDFLoader("data/sample_paper.pdf")
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(docs)
    
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 3

    # 构建混合检索器
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, chroma_retriever], 
        weights=[0.3, 0.7]
    )

    # 初始化 DeepSeek
    llm = ChatOpenAI(
        model_name="deepseek-chat", 
        temperature=0, 
        openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
        openai_api_base="https://api.deepseek.com/v1"
    )

    # 构建问答链
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=ensemble_retriever,
        return_source_documents=True 
    )
    
    print("✅ 系统初始化完成！\n")
    print("="*50)
    return qa_chain

def main():
    qa_chain = init_system()
    
    print("👨‍💻 欢迎来到学术论文 RAG 智能问答系统 (CLI版)")
    print("输入 'q', 'quit' 或 'exit' 退出系统。")
    print("="*50)
    
    # 构建无限循环的对话窗口
    while True:
        # 等待用户输入
        query = input("\n📝 请提问 (关于 sample_paper.pdf): ")
        
        # 退出机制
        if query.lower() in ['q', 'quit', 'exit', '退出']:
            print("👋 感谢使用，再见！")
            break
            
        if not query.strip():
            continue
            
        print("🤖 DeepSeek 思考与检索中...")
        
        # 调用大模型
        result = qa_chain.invoke({"query": query})
        
        # 打印生成的答案
        print("\n💡 【回答】:")
        print(result["result"])
        
        # 打印检索到的原文来源（硬核佐证）
        print("\n" + "-"*30)
        print("📖 【参考的原文片段】:")
        for i, doc in enumerate(result["source_documents"]):
            # 获取页码，如果提取不到就显示未知
            page = doc.metadata.get('page', '未知页码')
            # 截取前 150 个字符展示，避免刷屏
            snippet = doc.page_content[:150].replace('\n', ' ') + "..."
            print(f"   [{i+1}] (第 {page} 页): {snippet}")
        print("="*50)

if __name__ == "__main__":
    main()