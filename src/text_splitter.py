"""
文本分块模块 - 将长文档分割成合适大小的块
"""
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownTextSplitter,
    PythonCodeTextSplitter,
)


class TextSplitter:
    """智能文本分块器"""

    def __init__(
            self,
            chunk_size: int = 512,
            chunk_overlap: int = 50,
            separator: str = "\n\n"
    ):
        """
        初始化文本分块器

        Args:
            chunk_size: 每个块的最大字符数
            chunk_overlap: 块之间的重叠字符数（保持上下文连贯）
            separator: 分割符优先级
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator

    def split_documents(
            self,
            documents: List[Document],
            doc_type: str = "general"
    ) -> List[Document]:
        """
        将文档列表分块

        Args:
            documents: 原始文档列表
            doc_type: 文档类型（general/markdown/python）

        Returns:
            分块后的文档列表
        """
        if doc_type == "markdown":
            splitter = MarkdownTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap
            )
        elif doc_type == "python":
            splitter = PythonCodeTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap
            )
        else:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=["\n\n", "\n", "。", "；", " ", ""]
            )

        split_docs = splitter.split_documents(documents)

        # 添加分块元数据
        for i, doc in enumerate(split_docs):
            doc.metadata["chunk_id"] = i
            doc.metadata["chunk_size"] = len(doc.page_content)

        print(f"✅ 分块完成: {len(documents)} 个文档 → {len(split_docs)} 个块")
        return split_docs

    def estimate_tokens(self, text: str) -> int:
        """
        估算 token 数量（用于分块大小规划）

        Args:
            text: 文本内容

        Returns:
            估算的 token 数
        """
        # 粗略估算：1 个中文字符 ≈ 2 个 token，1 个英文单词 ≈ 1.3 个 token
        chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
        english_words = len(text.split())
        return int(chinese_chars * 2 + english_words * 1.3)
