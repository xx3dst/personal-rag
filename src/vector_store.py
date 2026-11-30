"""
向量数据库模块 - Chroma 封装
"""
from pathlib import Path
from typing import List, Optional
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain.embeddings.base import Embeddings


class VectorStoreManager:
    """向量数据库管理器"""

    def __init__(
            self,
            embeddings: Embeddings,
            persist_directory: str = "./vectorstore",
            collection_name: str = "personal_knowledge_base"
    ):
        """
        初始化向量数据库

        Args:
            embeddings: Embedding 模型
            persist_directory: 数据库持久化目录
            collection_name: 集合名称
        """
        self.embeddings = embeddings
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name

        # 确保目录存在
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        self.vectorstore = None

    def create_vectorstore(self, documents: List[Document]) -> Chroma:
        """
        创建向量数据库（首次索引）

        Args:
            documents: 分块后的文档列表

        Returns:
            Chroma 向量数据库实例
        """
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=str(self.persist_directory),
            collection_name=self.collection_name
        )
        print(f"✅ 向量数据库创建成功！共索引 {len(documents)} 个文档块")
        return self.vectorstore

    def load_vectorstore(self) -> Optional[Chroma]:
        """
        加载已有的向量数据库

        Returns:
            Chroma 向量数据库实例，如果不存在返回 None
        """
        if not self.persist_directory.exists():
            print("⚠️ 向量数据库不存在，请先创建")
            return None

        self.vectorstore = Chroma(
            persist_directory=str(self.persist_directory),
            embedding_function=self.embeddings,
            collection_name=self.collection_name
        )
        count = self.vectorstore._collection.count()
        print(f"✅ 向量数据库加载成功！当前有 {count} 个文档块")
        return self.vectorstore

    def add_documents(self, documents: List[Document]):
        """
        向已有数据库添加新文档

        Args:
            documents: 新文档列表
        """
        if self.vectorstore is None:
            raise ValueError("向量数据库未初始化，请先调用 create_vectorstore 或 load_vectorstore")

        self.vectorstore.add_documents(documents)
        print(f"✅ 已添加 {len(documents)} 个新文档块")

    def similarity_search(
            self,
            query: str,
            k: int = 5,
            filter: Optional[dict] = None
    ) -> List[Document]:
        """
        相似度搜索

        Args:
            query: 查询文本
            k: 返回的最相似文档数
            filter: 元数据过滤条件

        Returns:
            最相似的文档列表
        """
        if self.vectorstore is None:
            raise ValueError("向量数据库未初始化")

        return self.vectorstore.similarity_search(
            query=query,
            k=k,
            filter=filter
        )

    def similarity_search_with_score(
            self,
            query: str,
            k: int = 5
    ) -> List[tuple]:
        """
        带相似度分数的搜索

        Args:
            query: 查询文本
            k: 返回的最相似文档数

        Returns:
            (文档, 相似度分数) 元组列表
        """
        if self.vectorstore is None:
            raise ValueError("向量数据库未初始化")

        return self.vectorstore.similarity_search_with_score(
            query=query,
            k=k
        )

    def delete_collection(self):
        """删除整个集合（慎用）"""
        if self.vectorstore:
            self.vectorstore.delete_collection()
            print("✅ 集合已删除")
