"""
问答链模块 - 构建 RAG 问答系统
"""
from typing import Optional,Any,Tuple,List
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_community.chains import create_retrieval_chain
from langchain_community.chains import create_stuff_documents_chain
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import create_history_aware_retriever
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


class RAGQuestionAnswering:
    """RAG 问答系统"""

    def __init__(
            self,
            llm,
            retriever,
            system_prompt: Optional[str] = None
    ):
        """
        初始化问答系统

        Args:
            llm: 语言模型实例
            retriever: 检索器实例
            system_prompt: 系统提示词（可选）
        """
        self.llm = llm
        self.retriever = retriever

        # 默认系统提示词
        self.system_prompt = system_prompt or """你是回答问题的助手。
使用以下检索到的上下文来回答问题。
如果不知道答案，就说不知道，不要编造答案。
保持答案简洁，最多 3-5 句话。

上下文：
{context}

问题：
{question}

回答："""

    def create_basic_qa_chain(self):
        """
        创建基础 QA 链（无对话历史）

        Returns:
            QA 链
        """
        prompt = PromptTemplate(
            template=self.system_prompt,
            input_variables=["context", "question"]
        )

        # 创建文档合并链
        document_chain = create_stuff_documents_chain(
            llm=self.llm,
            prompt=prompt
        )

        # 创建检索 QA 链
        qa_chain = create_retrieval_chain(
            retriever=self.retriever,
            combine_docs_chain=document_chain
        )

        return qa_chain

    def create_conversational_qa_chain(self):
        """
        创建对话式 QA 链（带历史记忆）

        Returns:
            对话式 QA 链
        """
        # 对话历史感知检索器
        history_aware_retriever = create_history_aware_retriever(
            self.llm,
            self.retriever,
            PromptTemplate(
                template="根据对话历史和最新问题，生成一个独立的搜索查询。",
                input_variables=["chat_history", "input"]
            )
        )

        # QA 提示词
        qa_prompt = PromptTemplate(
            template="""根据以下上下文和对话历史回答问题：

上下文：{context}

对话历史：{chat_history}

问题：{input}

回答：""",
            input_variables=["context", "chat_history", "input"]
        )

        # 文档合并链
        document_chain = create_stuff_documents_chain(self.llm, qa_prompt)

        # 检索 QA 链
        qa_chain = create_retrieval_chain(
            history_aware_retriever,
            document_chain
        )

        return qa_chain

    def answer(self, question: str, chat_history: List[tuple] = None) -> Dict[str, Any]:
        """
        回答问题

        Args:
            question: 用户问题
            chat_history: 对话历史 [(human, ai), ...]

        Returns:
            包含答案和检索文档的字典
        """
        if chat_history:
            qa_chain = self.create_conversational_qa_chain()
            result = qa_chain.invoke({
                "input": question,
                "chat_history": chat_history
            })
        else:
            qa_chain = self.create_basic_qa_chain()
            result = qa_chain.invoke({"input": question})

        return {
            "answer": result["answer"],
            "source_documents": result["context"]
        }
