"""
Embedding 模块 - 文本向量化
"""
from typing import List
from langchain_ollama import OllamaEmbeddings
from langchain.embeddings.base import Embeddings


class EmbeddingManager:
    """Embedding 管理器"""

    def __init__(
            self,
            model: str = "nomic-embed-text",
            base_url: str = "http://localhost:11434/api"
    ):
        """
        初始化 Embedding 模型

        Args:
            model: Embedding 模型名称（Ollama 拉取的模型）
            base_url: Ollama API 地址
        """
        self.model = model
        self.base_url = base_url
        self.embeddings = OllamaEmbeddings(
            model=model,
            base_url=base_url
        )

    def get_embeddings(self) -> Embeddings:
        """
        获取 LangChain Embeddings 对象

        Returns:
            LangChain Embeddings 实例
        """
        return self.embeddings

    def embed_query(self, text: str) -> List[float]:
        """
        将查询文本向量化（用于检索）

        Args:
            text: 查询文本

        Returns:
            向量表示
        """
        return self.embeddings.embed_query(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        将文档列表向量化（用于存储）

        Args:
            texts: 文档文本列表

        Returns:
            向量列表
        """
        return self.embeddings.embed_documents(texts)
