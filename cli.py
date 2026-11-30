"""
命令行界面 - 与知识库交互
"""
import yaml
from pathlib import Path
from src.document_loader import DocumentLoader
from src.text_splitter import TextSplitter
from src.embeddings import EmbeddingManager
from src.vector_store import VectorStoreManager
from src.retriever import AdvancedRetriever
from src.qa_chain import RAGQuestionAnswering
from langchain_ollama import ChatOllama


def load_config(config_path: str = "config.yaml") -> dict:
    """加载配置文件"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    """主程序"""
    # 1. 加载配置
    config = load_config()
    print("✅ 配置加载成功")

    # 2. 初始化组件
    print("\n🚀 正在初始化组件...")

    # Embedding 模型
    embedding_manager = EmbeddingManager(
        model=config["embedding"]["model"],
        base_url=config["embedding"]["base_url"]
    )
    embeddings = embedding_manager.get_embeddings()
    print("  ✅ Embedding 模型已加载")

    # LLM
    llm = ChatOllama(
        model=config["llm"]["model"],
        base_url=config["llm"]["base_url"],
        temperature=config["llm"]["temperature"]
    )
    print("  ✅ LLM 已加载")

    # 向量数据库
    vectorstore_manager = VectorStoreManager(
        embeddings=embeddings,
        persist_directory=config["vectorstore"]["persist_directory"],
        collection_name=config["vectorstore"]["collection_name"]
    )

    # 3. 索引文档（如果数据库不存在）
    vectorstore = vectorstore_manager.load_vectorstore()

    if vectorstore is None:
        print("\n📚 开始索引文档...")
        loader = DocumentLoader(config["paths"]["data_dir"])
        documents = loader.load_directory()

        print("\n✂️ 开始分块...")
        text_splitter = TextSplitter(
            chunk_size=config["text_splitter"]["chunk_size"],
            chunk_overlap=config["text_splitter"]["chunk_overlap"]
        )
        split_documents = text_splitter.split_documents(documents)

        print("\n💾 创建向量数据库...")
        vectorstore = vectorstore_manager.create_vectorstore(split_documents)

    # 4. 创建检索器和 QA 系统
    print("\n🔍 初始化检索器...")
    retriever = AdvancedRetriever(
        vectorstore=vectorstore,
        search_type=config["retriever"]["search_type"],
        k=config["retriever"]["k"]
    ).get_reranking_retriever(
        top_n=config["reranking"]["top_n"]
    ) if config["reranking"]["enabled"] else AdvancedRetriever(
        vectorstore=vectorstore
    ).get_basic_retriever()

    print("\n💬 初始化 QA 系统...")
    qa_system = RAGQuestionAnswering(
        llm=llm,
        retriever=retriever
    )

    # 5. 交互式问答
    print("\n" + "=" * 50)
    print("🎯 个人知识库 RAG 系统已就绪！")
    print("=" * 50)
    print("输入你的问题，输入 'exit' 退出\n")

    chat_history = []

    while True:
        question = input("🧑 你: ").strip()

        if question.lower() in ["exit", "quit", "q"]:
            print("👋 再见！")
            break

        if not question:
            continue

        # 回答问题
        result = qa_system.answer(question, chat_history)

        # 显示答案
        print(f"\n🤖 AI: {result['answer']}\n")

        # 显示来源
        if result["source_documents"]:
            print("📚 参考来源：")
            for i, doc in enumerate(result["source_documents"], 1):
                source = doc.metadata.get("source", "未知来源")
                print(f"  [{i}] {source}")

        print()

        # 更新对话历史
        chat_history.append((question, result["answer"]))


if __name__ == "__main__":
    main()
