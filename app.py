"""
Web UI - 使用 Streamlit 构建可视化界面
"""
import yaml
import streamlit as st
from pathlib import Path
from src.document_loader import DocumentLoader
from src.text_splitter import TextSplitter
from src.embeddings import EmbeddingManager
from src.vector_store import VectorStoreManager
from src.retriever import AdvancedRetriever
from src.qa_chain import RAGQuestionAnswering
from langchain_ollama import ChatOllama

# 页面配置
st.set_page_config(
    page_title="个人知识库 RAG 系统",
    page_icon="📚",
    layout="wide"
)


# 加载配置
@st.cache_resource
def load_config():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@st.cache_resource
def init_components(config):
    """初始化组件（带缓存）"""
    # Embedding
    embedding_manager = EmbeddingManager(
        model=config["embedding"]["model"],
        base_url=config["embedding"]["base_url"]
    )
    embeddings = embedding_manager.get_embeddings()

    # LLM
    llm = ChatOllama(
        model=config["llm"]["model"],
        base_url=config["llm"]["base_url"],
        temperature=config["llm"]["temperature"]
    )

    # 向量数据库
    vectorstore_manager = VectorStoreManager(
        embeddings=embeddings,
        persist_directory=config["vectorstore"]["persist_directory"],
        collection_name=config["vectorstore"]["collection_name"]
    )

    vectorstore = vectorstore_manager.load_vectorstore()

    return llm, vectorstore_manager, vectorstore


# 主界面
def main():
    st.title("📚 个人知识库 RAG 系统")

    config = load_config()

    # 侧边栏
    with st.sidebar:
        st.header("⚙️ 配置")

        # 索引管理
        st.subheader("📦 文档索引")
        if st.button("🔄 重新索引所有文档"):
            with st.spinner("正在索引文档..."):
                loader = DocumentLoader(config["paths"]["data_dir"])
                documents = loader.load_directory()

                text_splitter = TextSplitter(
                    chunk_size=config["text_splitter"]["chunk_size"],
                    chunk_overlap=config["text_splitter"]["chunk_overlap"]
                )
                split_docs = text_splitter.split_documents(documents)

                _, vectorstore_manager, _ = init_components(config)
                vectorstore_manager.create_vectorstore(split_docs)

                st.success(f"✅ 索引完成！共 {len(split_docs)} 个文档块")
                st.experimental_rerun()

        # 检索配置
        st.subheader("🔍 检索配置")
        k = st.slider("检索文档数", min_value=1, max_value=10, value=config["retriever"]["k"])
        reranking_enabled = st.checkbox("启用重排序", value=config["reranking"]["enabled"])

        st.divider()
        st.caption("Powered by LangChain + Ollama + Chroma")

    # 主界面
    tab1, tab2, tab3 = st.tabs(["💬 问答", "📤 上传文档", "ℹ️ 关于"])

    with tab1:
        st.header("对话式问答")

        # 初始化对话历史
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # 显示对话历史
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if "sources" in message:
                    with st.expander("📚 参考来源"):
                        for src in message["sources"]:
                            st.caption(src)

        # 用户输入
        if prompt := st.chat_input("输入你的问题..."):
            # 显示用户消息
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # 生成回答
            with st.chat_message("assistant"):
                message_placeholder = st.empty()
                with st.spinner("🤔 思考中..."):
                    # 初始化组件
                    llm, vectorstore_manager, vectorstore = init_components(config)

                    if vectorstore is None:
                        message_placeholder.error("⚠️ 请先索引文档！")
                        return

                    # 创建检索器和 QA 系统
                    retriever = AdvancedRetriever(
                        vectorstore=vectorstore,
                        k=k
                    ).get_reranking_retriever(top_n=3) if reranking_enabled else AdvancedRetriever(
                        vectorstore=vectorstore,
                        k=k
                    ).get_basic_retriever()

                    qa_system = RAGQuestionAnswering(llm=llm, retriever=retriever)

                    # 获取对话历史
                    chat_history = [
                        (m["content"], st.session_state.messages[i + 1]["content"])
                        for i, m in enumerate(st.session_state.messages[:-1])
                        if m["role"] == "user" and i + 1 < len(st.session_state.messages)
                    ]

                    # 回答问题
                    result = qa_system.answer(prompt, chat_history)

                    # 显示答案
                    message_placeholder.markdown(result["answer"])

                    # 显示来源
                    sources = []
                    if result["source_documents"]:
                        with st.expander("📚 参考来源"):
                            for i, doc in enumerate(result["source_documents"], 1):
                                source = doc.metadata.get("source", "未知来源")
                                st.caption(f"[{i}] {source}")
                                sources.append(source)

                    # 保存到历史
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": sources
                    })

    with tab2:
        st.header("📤 上传文档")
        st.info("将文档放入 `data/` 目录下对应的子文件夹，然后点击侧边栏的「重新索引」按钮")

        # 显示当前文档列表
        data_dir = Path(config["paths"]["data_dir"])
        if data_dir.exists():
            st.subheader("当前已索引的文档：")
            for file_path in data_dir.rglob("*"):
                if file_path.is_file():
                    st.text(f"📄 {file_path.relative_to(data_dir)}")

    with tab3:
        st.header("ℹ️ 关于")
        st.markdown("""
        **个人知识库 RAG 系统**

        技术栈：
        - 🦜 LangChain - RAG 编排框架
        - 🦙 Ollama - 本地 LLM 运行时
        - 🎨 Chroma - 向量数据库
        - 🎈 Streamlit - Web UI

        功能特性：
        - ✅ 多格式文档支持（PDF、Word、Markdown、TXT）
        - ✅ 语义搜索（理解意图，不是关键词匹配）
        - ✅ 对话式问答（带上下文记忆）
        - ✅ 重排序优化（提高检索精准度）
        - ✅ 本地部署（数据不出本地）
        """)


if __name__ == "__main__":
    main()
