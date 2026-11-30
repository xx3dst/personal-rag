"""
检索器模块 - 包含重排序等高级检索技术
"""
from typing import List
from langchain_core.documents import Document
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import DocumentCompressorPipeline
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers import MergerRetriever
from langchain_classic.retrievers.multi_query import MultiQueryRetriever


class AdvancedRetriever:
    """高级检索器（含重排序、多查询等）"""

    def __init__(
            self,
            vectorstore,
            search_type: str = "mmr",
            k: int = 5,
            fetch_k: int = 20,
            lambda_mult: float = 0.5
    ):
        """
        初始化检索器

        Args:
            vectorstore: 向量数据库实例
            search_type: 搜索类型（similarity/mmr）
            k: 返回的文档数
            fetch_k: MMR 候选集大小
            lambda_mult: MMR 多样性参数（0=最多样，1=最相关）
        """
        self.vectorstore = vectorstore
        self.search_type = search_type
        self.k = k
        self.fetch_k = fetch_k
        self.lambda_mult = lambda_mult

    def get_basic_retriever(self):
        """获取基础检索器"""
        if self.search_type == "mmr":
            return self.vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": self.k,
                    "fetch_k": self.fetch_k,
                    "lambda_mult": self.lambda_mult
                }
            )
        else:
            return self.vectorstore.as_retriever(
                search_kwargs={"k": self.k}
            )

    def get_reranking_retriever(self, top_n: int = 3):
        """
        获取带重排序的检索器

        重排序（Reranking）的作用：
        - 基础检索可能返回不太相关的文档
        - 重排序模型会重新打分，提高最相关文档的排名

        Args:
            top_n: 重排序后保留的文档数

        Returns:
            带重排序的检索器
        """
        # 基础检索器
        base_retriever = self.get_basic_retriever()

        # 重排序模型（需提前下载：pip install sentence-transformers）
        reranker = CrossEncoderReranker(
            model="BAAI/bge-reranker-base",
            top_n=top_n
        )

        # 压缩管道
        pipeline = DocumentCompressorPipeline(
            transformers=[reranker]
        )

        # 上下文压缩检索器
        compression_retriever = ContextualCompressionRetriever(
            base_compressor=pipeline,
            base_retriever=base_retriever
        )

        return compression_retriever

    def get_multi_query_retriever(self, llm):
        """
        获取多查询检索器

        多查询检索的作用：
        - 自动生成多个不同角度的查询
        - 提高召回率

        Args:
            llm: 语言模型实例

        Returns:
            多查询检索器
        """
        return MultiQueryRetriever.from_llm(
            retriever=self.get_basic_retriever(),
            llm=llm
        )
