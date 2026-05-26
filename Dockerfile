# 使用官方Python镜像作为基础，# 意思：基于Python 3.12官方镜像（已经装好Python了）
FROM python:3.12-slim

# 设置工作目录，# 意思：设置工作目录为/app（类似cd /app）
WORKDIR /app

# 先升级pip和安装构建工具，# 构建镜像时执行（一次性），
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# 复制requirements.txt，# 意思：把本地的requirements.txt复制到容器的/app/
COPY requirements.txt .

# 安装Python依赖
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目文件，# 意思：把本地的api.py复制到容器里，改名为rag_api.py
COPY api.py rag_api.py

# 暴露端口
EXPOSE 8000

# 启动命令，# 启动容器时执行（每次）
CMD ["uvicorn", "rag_api:app", "--host", "0.0.0.0", "--port", "8000"]

# 翻译：
# uvicorn = Web服务器
# rag_api:app = 运行rag_api.py里的app对象
# --host 0.0.0.0 = 监听所有网络接口
# --port 8000 = 监听8000端口