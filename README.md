# RAG-Based PyTorch Knowledge Base Q&A System

A Retrieval-Augmented Generation (RAG) system that combines semantic search with large language models to answer questions about PyTorch and deep learning concepts.

![Python](https://img.shields.io/badge/python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![License](https://img.shields.io/badge/license-MIT-orange)

## 🎯 Features

- **Semantic Search**: Uses SentenceTransformer for multilingual embedding-based document retrieval
- **LLM Integration**: Leverages Ollama with llama3.2 for natural language answer generation
- **REST API**: FastAPI-based web service with CORS support
- **Web Interface**: Clean HTML/JavaScript frontend for easy interaction
- **Performance Testing**: Built-in pytest test suite and performance benchmarks
- **Docker Ready**: Includes Docker Compose configuration for containerized deployment

## 📊 Performance

Based on local testing with llama3.2 (3B parameters):

| Metric | Value |
|--------|-------|
| Average Response Time | 3.1 seconds |
| Retrieval Time | < 0.5 seconds |
| LLM Generation Time | ~2.6 seconds |
| Throughput | ~0.3 requests/second |

*Tested on: CPU-only environment. GPU acceleration can reduce response time to < 1 second.*

## 🛠️ Tech Stack

- **Backend**: FastAPI, Python 3.12
- **Embeddings**: SentenceTransformer (paraphrase-multilingual-MiniLM-L12-v2)
- **LLM**: Ollama (llama3.2)
- **Frontend**: HTML, JavaScript, Fetch API
- **Testing**: pytest, requests
- **Containerization**: Docker, Docker Compose

## 📦 Installation

### Prerequisites

- Python 3.12+
- [Ollama](https://ollama.ai/) installed and running
- llama3.2 model downloaded: `ollama pull llama3.2`

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/rag-pytorch-qa.git
cd rag-pytorch-qa

# Create virtual environment
conda create -n rag-env python=3.12
conda activate rag-env

# Install dependencies
pip install -r requirements.txt
```

### Requirements.txt
fastapi==0.115.0
uvicorn==0.32.0
sentence-transformers==3.3.1
ollama==0.4.4
numpy==2.2.1
pytest==9.0.3
httpx==0.28.1

## 🚀 Quick Start

### 1. Start Ollama Service

```bash
ollama serve
```

### 2. Run the API Server

```bash
# Set Ollama host (optional, defaults to localhost)
export OLLAMA_HOST=http://localhost:11434

# Start the API
python api.py
```

The API will be available at `http://localhost:8000`

### 3. Open the Web Interface

Open `frontend.html` in your browser, or visit the API directly:

```bash
curl "http://localhost:8000/ask?query=What is a tensor?"
```

## 📖 API Documentation

### Endpoints

#### `GET /`

Health check endpoint.

**Response:**
```json
{
  "name": "RAG知识库问答API",
  "version": "1.0",
  "endpoints": {
    "/ask": "问答接口",
    "/docs": "API文档"
  }
}
```

#### `GET /ask`

Ask a question about PyTorch/deep learning concepts.

**Parameters:**
- `query` (required): The question to ask
- `top_k` (optional, default=3): Number of documents to retrieve
- `show_docs` (optional, default=false): Include retrieved documents in response

**Example Request:**
```bash
curl "http://localhost:8000/ask?query=What is gradient clipping&show_docs=true"
```

**Example Response:**
```json
{
  "query": "What is gradient clipping",
  "answer": "Gradient clipping limits the maximum norm of gradients to prevent gradient explosion. It's commonly implemented using clip_grad_norm_ function.",
  "retrieved_docs": [
    {
      "doc_id": 6,
      "similarity": 0.85,
      "content": "梯度裁剪（gradient clipping）通过限制梯度的最大范数来防止梯度爆炸..."
    }
  ]
}
```

### Interactive API Docs

Visit `http://localhost:8000/docs` for Swagger UI documentation.

## 🧪 Testing

### Run All Tests

```bash
pytest test_api.py -v
```

### Run Performance Tests

```bash
python test_performance.py
```

This will generate a `performance_report.md` with detailed metrics.

### Test Coverage

```bash
pytest test_api.py --cov=api --cov-report=term-missing
```

## 🐳 Docker Deployment

### Using Docker Compose

```bash
# Start all services
docker-compose up -d

# Download llama3.2 model inside Ollama container
docker exec -it ollama-service ollama pull llama3.2

# Test the API
curl "http://localhost:8000/ask?query=What is a tensor?"
```

### Environment Variables

- `OLLAMA_HOST`: Ollama service URL (default: `http://localhost:11434`)

## 📁 Project Structure
rag-pytorch-qa/
├── api.py          # FastAPI backend
├── frontend.html              # Web UI
├── test_api.py                # pytest test suite
├── test_performance.py        # Performance benchmarking
├── docker-compose.yml         # Docker orchestration
├── Dockerfile                 # Container image definition
├── requirements.txt           # Python dependencies
├── performance_report.md      # Performance test results
└── README.md                  # This file

## 🎓 Knowledge Base

The system includes a curated knowledge base of 10 PyTorch/deep learning concepts:

- Tensors and GPU computation
- DataLoader and batch processing
- Loss functions (CrossEntropyLoss)
- Training vs evaluation modes
- Data augmentation techniques
- Transfer learning
- Gradient clipping
- Mixed precision training
- ONNX model export
- Cosine similarity

## 🔧 Optimization Tips

### Improve Response Time

1. **Use a smaller model**: `ollama pull llama3.2:1b`
2. **Limit generation length**: Add constraints in the prompt
3. **Enable GPU**: Configure Ollama to use GPU (5-10x faster)
4. **Cache frequent queries**: Store common Q&A pairs

### Scale for Production

- Use async endpoints for concurrent requests
- Implement rate limiting
- Add request queuing with Celery/Redis
- Deploy with multiple workers: `uvicorn app:app --workers 4`

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License.

## 👨‍💻 Author

**Your Name**
- GitHub: [@yourusername](https://github.com/yourusername)
- Email: your.email@example.com

## 🙏 Acknowledgments

- [Ollama](https://ollama.ai/) for local LLM inference
- [SentenceTransformers](https://www.sbert.net/) for embeddings
- [FastAPI](https://fastapi.tiangolo.com/) for the web framework

---

**Built with ❤️ for AI application engineering practice**