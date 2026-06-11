import os
import shutil
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 1. 明确指向 MinerU 产出的结构化文件夹 data_md
md_dir = "data_md"
print(f"📂 正在地毯式扫描 [{md_dir}] 目录下的高质量 Markdown 文献...")

# 【核心修改】换用 TextLoader 读取纯文本，防乱码，递归扫描所有 .md 文件
loader = DirectoryLoader(
    md_dir, 
    glob="**/*.md", 
    loader_cls=TextLoader, 
    loader_kwargs={'encoding': 'utf-8'}  # <--- 就是这行改了！
)
documents = loader.load()
print(f"📄 成功加载了所有结构化文献，共计 {len(documents)} 个纯净 Markdown 文件。")

# 2. 文本切分 (使用你验证过的最新导包，参数针对学术文献优化)
print("✂️ 正在使用学术优化的参数切分文本...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,    # 确保完整的公式和表格不被腰斩
    chunk_overlap=150, # 保持段落连贯
    separators=["\n\n", "\n", "。", "！", ".", " ", ""] 
)
chunks = text_splitter.split_documents(documents)
print(f"🧩 所有文献共被切分成了 {len(chunks)} 个高质量语义块。")

# 3. 初始化本地 Embedding 模型 (保留了你完美的 CUDA 加速配置)
print("🧠 正在加载本地 Embedding 模型...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cuda'} 
)
print("⚡ 显卡加速 (CUDA) 已就绪！")

# 4. 【关键清理】在存入新数据前，彻底清空旧的 PDF 碎片库
db_dir = "./chroma_db"
if os.path.exists(db_dir):
    shutil.rmtree(db_dir)
    print("🧹 已彻底清空旧的向量库缓存！")

# 5. 向量化并持久化存储到本地 ChromaDB
print("💾 正在将高质量 Markdown 文本向量化并存入 ChromaDB (请耐心等待)...")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=db_dir
)

print("✅ 完美！基于 MinerU 结构化数据的全新向量数据库构建成功！所有数据已保存在 ./chroma_db 目录下。")