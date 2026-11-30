"""
文档加载模块 - 支持多种格式的文档加载
"""
import os
from pathlib import Path
from typing import List, Optional
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    WebBaseLoader,
    CSVLoader,
    JSONLoader,
)


class DocumentLoader:
    """统一的文档加载器"""

    def __init__(self, data_dir: str = "./data"):
        self.data_dir = Path(data_dir)
        self.supported_extensions = {
            ".pdf": self._load_pdf,
            ".docx": self._load_docx,
            ".txt": self._load_txt,
            ".md": self._load_markdown,
            ".csv": self._load_csv,
            ".json": self._load_json,
        }

    def load_file(self, file_path: str) -> List[Document]:
        """
        加载单个文件

        Args:
            file_path: 文件路径

        Returns:
            加载的文档列表
        """
        path = Path(file_path)
        extension = path.suffix.lower()

        if extension not in self.supported_extensions:
            raise ValueError(f"不支持的文件格式: {extension}")

        loader_func = self.supported_extensions[extension]
        return loader_func(str(path))

    def load_directory(self, directory: Optional[str] = None) -> List[Document]:
        """
        加载整个目录下的所有支持的文件

        Args:
            directory: 目录路径，默认为 self.data_dir

        Returns:
            加载的文档列表
        """
        target_dir = Path(directory) if directory else self.data_dir
        documents = []

        for file_path in target_dir.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in self.supported_extensions:
                try:
                    docs = self.load_file(str(file_path))
                    # 添加元数据
                    for doc in docs:
                        doc.metadata["source"] = str(file_path)
                        doc.metadata["filename"] = file_path.name
                    documents.extend(docs)
                    print(f"✅ 已加载: {file_path.name}")
                except Exception as e:
                    print(f"❌ 加载失败 {file_path.name}: {e}")

        return documents

    def load_web_page(self, url: str) -> List[Document]:
        """
        加载网页内容

        Args:
            url: 网页 URL

        Returns:
            加载的文档列表
        """
        loader = WebBaseLoader(url)
        documents = loader.load()
        for doc in documents:
            doc.metadata["source"] = url
            doc.metadata["type"] = "web"
        return documents

    def _load_pdf(self, file_path: str) -> List[Document]:
        """加载 PDF 文件"""
        loader = PyPDFLoader(file_path)
        return loader.load()

    def _load_docx(self, file_path: str) -> List[Document]:
        """加载 Word 文档"""
        loader = Docx2txtLoader(file_path)
        return loader.load()

    def _load_txt(self, file_path: str) -> List[Document]:
        """加载纯文本文件"""
        loader = TextLoader(file_path, encoding="utf-8")
        return loader.load()

    def _load_markdown(self, file_path: str) -> List[Document]:
        """加载 Markdown 文件"""
        loader = UnstructuredMarkdownLoader(file_path)
        return loader.load()

    def _load_csv(self, file_path: str) -> List[Document]:
        """加载 CSV 文件"""
        loader = CSVLoader(file_path)
        return loader.load()

    def _load_json(self, file_path: str) -> List[Document]:
        """加载 JSON 文件"""
        loader = JSONLoader(
            file_path=file_path,
            jq_schema=".",  # 加载整个 JSON
            text_content=False
        )
        return loader.load()


# 使用示例
if __name__ == "__main__":
    loader = DocumentLoader("./data")

    # 加载单个文件
    docs = loader.load_file("./data/pdfs/example.pdf")
    print(f"加载了 {len(docs)} 个文档片段")

    # 加载整个目录
    all_docs = loader.load_directory()
    print(f"总共加载了 {len(all_docs)} 个文档片段")
