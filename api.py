from fastapi import FastAPI
from sentence_transformers import SentenceTransformer
import numpy as np
import ollama
from typing import List, Dict


#week14-CORS（跨域资源共享）解决前后端问题，前后端地址不一样。
from fastapi.middleware.cors import CORSMiddleware  # ← 新增这行




# 创建Ollama客户端，指向宿主机

#硬编码
# ollama_client = ollama.Client(host='http://host.docker.internal:11434')

# 可以通过yml运行，设置环境,
# http://host.docker.internal:11434,Docker容器内访问宿主机的地址,
# http://localhost:11434直接宿主机运行，不通过ollama
#终端修改环境变量代码：set OLLAMA_HOST=

#Docker Compose时：
# yamlenvironment:
  # - OLLAMA_HOST=http://host.docker.internal:11434  # 覆盖默认值
import os
ollama_host = os.getenv('OLLAMA_HOST', 'http://host.docker.internal:11434')
ollama_client = ollama.Client(host=ollama_host)



# ========== 初始化 ==========
app = FastAPI(title="RAG知识库问答API")


# ← week14-新增：添加CORS支持
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许所有域名访问（开发环境）
    allow_credentials=True,
    allow_methods=["*"],  # 允许所有HTTP方法
    allow_headers=["*"],  # 允许所有请求头
)







# 加载模型
cache_dir = r'D:\PyCharm 2025.1\_pycode\PythonProject\models'
model = SentenceTransformer(
    'paraphrase-multilingual-MiniLM-L12-v2',
    cache_folder=cache_dir
)

# 知识库
documents = [
    "PyTorch中的张量（Tensor）是多维数组，支持GPU加速计算。可以通过torch.randn()创建随机张量。",
    "DataLoader用于批量加载数据，可以设置batch_size、shuffle和num_workers参数。num_workers控制多进程加载。",
    "损失函数CrossEntropyLoss内部会自动执行softmax，所以模型输出的是logits而不是概率。",
    "模型训练时需要调用model.train()启用Dropout和BatchNorm的训练模式，推理时调用model.eval()切换到评估模式。",
    "数据增强技术如RandomHorizontalFlip和RandomRotation可以提高模型泛化能力，但RandomCrop可能裁掉关键特征。",
    "迁移学习通过冻结预训练模型的卷积层，只训练分类头，可以在小数据集上获得好效果。",
    "梯度裁剪（gradient clipping）通过限制梯度的最大范数来防止梯度爆炸，常用clip_grad_norm_函数实现。",
    "混合精度训练使用float16加速前向和反向传播，用GradScaler防止梯度下溢。",
    "ONNX是跨平台的模型格式，可以将PyTorch模型导出后在不同设备上运行，支持动态batch_size。",
    "余弦相似度通过计算两个向量夹角的余弦值来衡量相似程度，值越接近1表示越相似。"
]

print("正在向量化知识库...")
doc_embeddings = model.encode(documents)
print(f"✓ 知识库加载完成！共{len(documents)}个文档")


# ========== 工具函数 ==========
def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot_product / (norm1 * norm2)


def retrieve_documents(query: str, top_k: int = 3):
    """检索最相关的文档"""
    query_embedding = model.encode(query)
    similarities = []
    for i, doc_emb in enumerate(doc_embeddings):
        sim = cosine_similarity(query_embedding, doc_embeddings[i])
        similarities.append({
            "doc_id": i,
            "similarity": float(sim),
            "content": documents[i]
        })
    similarities.sort(key=lambda x: x['similarity'], reverse=True)
    return similarities[:top_k]


def build_prompt(query: str, retrieved_docs: List[Dict]) -> str:
    """构建prompt"""
    docs_text = ""
    for i, doc in enumerate(retrieved_docs, 1):
        docs_text += f"文档{i}: {doc['content']}\n\n"

    prompt = f"""请基于以下文档回答问题：

{docs_text}
问题：{query}

请用中文简洁回答，直接给出答案，不要提及"根据文档"等字样。"""
    return prompt


# ========== API路由 ==========
@app.get("/")
def root():
    """根路径，返回API信息"""
    return {
        "name": "RAG知识库问答API",
        "version": "1.0",
        "endpoints": {
            "/ask": "问答接口",
            "/docs": "API文档"
        }
    }


@app.get("/ask")
def ask_question(query: str, top_k: int = 3, show_docs: bool = False):
    """
    RAG问答接口

    参数：
        query: 用户问题（必需）
        top_k: 检索文档数量（可选，默认3）
        show_docs: 是否返回检索到的文档（可选，默认False）

    示例：
        /ask?query=什么是张量
        /ask?query=如何防止梯度爆炸&top_k=5
        /ask?query=ONNX有什么用&show_docs=true
    """
    try:
        # Step 1: 检索文档
        retrieved_docs = retrieve_documents(query, top_k)

        # Step 2: 构建prompt
        prompt = build_prompt(query, retrieved_docs)

        # Step 3: 调用LLM
        response = ollama_client.chat(
            model='llama3.2',
            messages=[{'role': 'user', 'content': prompt}]
        )


        answer = response['message']['content']

        # Step 4: 构建返回结果
        result = {
            "query": query,
            "answer": answer
        }

        # 可选：返回检索到的文档
        if show_docs:
            result["retrieved_docs"] = retrieved_docs

        return result

    except Exception as e:
        return {
            "error": str(e),
            "query": query
        }


# ========== 启动服务 ==========
if __name__ == '__main__':
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)