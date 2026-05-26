"""
RAG API 接口测试
测试目标：验证API的各个功能是否正常工作
"""

import pytest
from fastapi.testclient import TestClient
from api import app

# 创建测试客户端（不需要真正启动服务器）
client = TestClient(app)


# ========== 测试1：根路径 ==========
def test_root():
    """
    测试根路径是否返回正确信息

    为什么测试这个：
    - 确保API服务正常启动
    - 验证基本路由配置正确
    """
    # 发送GET请求到根路径
    response = client.get("/")

    # 断言1：HTTP状态码应该是200（成功）
    assert response.status_code == 200

    # 断言2：返回的JSON应该包含name字段
    data = response.json()
    assert "name" in data
    assert data["name"] == "RAG知识库问答API"

    print("✓ 测试通过：根路径正常")


# ========== 测试2：正常问答 ==========
def test_ask_normal_question():
    """
    测试正常的问答流程

    为什么测试这个：
    - 核心功能验证
    - 确保检索+生成链路正常
    """
    # 发送问答请求
    response = client.get("/ask?query=什么是张量")

    # 断言1：状态码200
    assert response.status_code == 200

    # 断言2：返回包含query和answer字段
    data = response.json()
    assert "query" in data
    assert "answer" in data
    assert data["query"] == "什么是张量"
    assert len(data["answer"]) > 0  # 答案不为空

    print(f"✓ 测试通过：问答正常，答案长度={len(data['answer'])}")


# ========== 测试3：show_docs参数 ==========
def test_ask_with_show_docs():
    """
    测试show_docs=true参数

    为什么测试这个：
    - 验证可选参数正常工作
    - 确保检索到的文档能正确返回
    """
    response = client.get("/ask?query=ONNX是什么&show_docs=true")

    assert response.status_code == 200

    data = response.json()
    # 断言：应该包含retrieved_docs字段
    assert "retrieved_docs" in data
    assert len(data["retrieved_docs"]) > 0

    # 断言：每个文档应该有doc_id、similarity、content
    for doc in data["retrieved_docs"]:
        assert "doc_id" in doc
        assert "similarity" in doc
        assert "content" in doc

    print(f"✓ 测试通过：返回了{len(data['retrieved_docs'])}个检索文档")


# ========== 测试4：空query ==========
def test_ask_empty_query():
    """
    测试空查询的处理

    为什么测试这个：
    - 验证错误处理
    - 防止API崩溃
    """
    # FastAPI会自动验证必需参数
    # 缺少query参数会返回422（验证错误）
    response = client.get("/ask")

    # 断言：应该返回422错误
    assert response.status_code == 422

    print("✓ 测试通过：空query正确返回错误")


# ========== 测试5：top_k参数 ==========
def test_ask_with_top_k():
    """
    测试top_k参数

    为什么测试这个：
    - 验证参数传递正确
    - 确保返回文档数量可控
    """
    response = client.get("/ask?query=张量&top_k=5&show_docs=true")

    assert response.status_code == 200

    data = response.json()
    assert "retrieved_docs" in data

    # 断言：返回的文档数量应该是5个（或更少，如果知识库不足5个）
    assert len(data["retrieved_docs"]) <= 5

    print(f"✓ 测试通过：top_k=5，实际返回{len(data['retrieved_docs'])}个文档")


# ========== 运行所有测试的入口 ==========
if __name__ == "__main__":
    """
    直接运行这个文件时执行所有测试
    也可以用命令：pytest test_api.py
    """
    #pytest会自动找到所有 test_ 开头的函数并执行
    pytest.main([__file__, "-v"])