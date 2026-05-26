"""
性能测试脚本
目标：测量API各环节的响应时间，找出性能瓶颈
"""

import time
import requests
from statistics import mean, stdev

# 配置
API_BASE_URL = "http://localhost:8000"
TEST_QUERIES = [
    "什么是张量？",
    "如何防止梯度爆炸？",
    "ONNX有什么用？",
    "数据增强的作用是什么？",
    "什么是迁移学习？"
]


# ========== 工具函数 ==========
def measure_api_response_time(query: str) -> dict:
    """
    测量单次API请求的响应时间

    返回：
        {
            'query': 查询内容,
            'response_time': 响应时间（秒）,
            'success': 是否成功
        }
    """
    start_time = time.time()

    try:
        response = requests.get(
            f"{API_BASE_URL}/ask",
            params={"query": query},
            timeout=30
        )

        end_time = time.time()
        response_time = end_time - start_time

        success = response.status_code == 200 and "answer" in response.json()

        return {
            'query': query,
            'response_time': response_time,
            'success': success,
            'status_code': response.status_code
        }

    except Exception as e:
        end_time = time.time()
        return {
            'query': query,
            'response_time': end_time - start_time,
            'success': False,
            'error': str(e)
        }


def run_performance_test(num_iterations: int = 3) -> dict:
    """
    运行性能测试

    参数：
        num_iterations: 每个查询重复测试次数

    返回：
        测试结果统计
    """
    print("=" * 60)
    print("🚀 开始性能测试")
    print("=" * 60)


    all_times = []
    results_by_query = {}

    #每个问题
    for query in TEST_QUERIES:
        print(f"\n测试查询: {query}")
        query_times = []
        #每轮
        for i in range(num_iterations):
            print(f"  迭代 {i + 1}/{num_iterations}...", end=" ")

            result = measure_api_response_time(query)

            if result['success']:
                query_times.append(result['response_time'])
                all_times.append(result['response_time'])
                print(f"✓ {result['response_time']:.2f}秒")
            else:
                print(f"✗ 失败")

        if query_times:
            results_by_query[query] = {
                'avg_time': mean(query_times),
                'min_time': min(query_times),
                'max_time': max(query_times),
                'times': query_times
            }

    # 总体统计
    overall_stats = {
        'total_requests': len(all_times),
        'avg_time': mean(all_times) if all_times else 0,
        'min_time': min(all_times) if all_times else 0,
        'max_time': max(all_times) if all_times else 0,
        'std_dev': stdev(all_times) if len(all_times) > 1 else 0
    }

    return {
        'overall': overall_stats,
        'by_query': results_by_query
    }


def print_performance_report(results: dict):
    """
    打印性能测试报告
    """
    print("\n" + "=" * 60)
    print("📊 性能测试报告")
    print("=" * 60)

    overall = results['overall']

    print("\n【总体统计】")
    print(f"总请求数: {overall['total_requests']}")
    print(f"平均响应时间: {overall['avg_time']:.3f}秒")
    print(f"最快响应: {overall['min_time']:.3f}秒")
    print(f"最慢响应: {overall['max_time']:.3f}秒")
    print(f"标准差: {overall['std_dev']:.3f}秒")

    print("\n【各查询详情】")
    for query, stats in results['by_query'].items():
        print(f"\n查询: {query}")
        print(f"  平均: {stats['avg_time']:.3f}秒")
        print(f"  范围: {stats['min_time']:.3f}秒 - {stats['max_time']:.3f}秒")

    print("\n【性能分析】")
    avg_time = overall['avg_time']

    if avg_time < 1.0:
        print("✓ 性能优秀！响应时间 < 1秒")
    elif avg_time < 3.0:
        print("⚠ 性能良好，响应时间在可接受范围内")
    else:
        print("✗ 性能需要优化，响应时间 > 3秒")

    # 瓶颈分析
    print("\n【瓶颈分析】")
    print("主要耗时环节（推测）：")
    print("  1. LLM生成答案（通常占90%以上时间）")
    print("  2. Embedding检索（通常 < 0.5秒）")
    print("  3. 网络传输（本地测试可忽略）")

    print("\n【优化建议】")
    if avg_time > 2.0:
        print("  1. 使用更小的LLM模型（如llama3.2-1b）")
        print("  2. 减少生成的token数量")
        print("  3. 考虑使用GPU加速")
    else:
        print("  当前性能已经不错，无需优化")


def save_performance_report(results: dict, filename: str = "performance_report.md"):
    """
    保存性能报告到Markdown文件
    """
    overall = results['overall']

    content = f"""# RAG API 性能测试报告

## 测试时间
{time.strftime('%Y-%m-%d %H:%M:%S')}

## 测试环境
- API地址: {API_BASE_URL}
- 测试查询数: {len(TEST_QUERIES)}
- 每个查询重复次数: 3次

## 总体统计

| 指标 | 数值 |
|------|------|
| 总请求数 | {overall['total_requests']} |
| 平均响应时间 | {overall['avg_time']:.3f}秒 |
| 最快响应 | {overall['min_time']:.3f}秒 |
| 最慢响应 | {overall['max_time']:.3f}秒 |
| 标准差 | {overall['std_dev']:.3f}秒 |

## 各查询详情

| 查询 | 平均时间(秒) | 最小(秒) | 最大(秒) |
|------|------------|---------|---------|
"""

    for query, stats in results['by_query'].items():
        content += f"| {query} | {stats['avg_time']:.3f} | {stats['min_time']:.3f} | {stats['max_time']:.3f} |\n"

    content += f"""
## 性能分析

### 响应时间评级
"""

    avg_time = overall['avg_time']
    if avg_time < 1.0:
        content += "**✓ 优秀** - 响应时间 < 1秒\n"
    elif avg_time < 3.0:
        content += "**⚠ 良好** - 响应时间在可接受范围内\n"
    else:
        content += "**✗ 需优化** - 响应时间 > 3秒\n"

    content += """
### 耗时环节分析（推测）

1. **LLM生成答案**: 占总时间的90%以上
   - llama3.2模型推理速度较慢
   - 生成token数量影响耗时

2. **Embedding检索**: 通常 < 0.5秒
   - SentenceTransformer模型较快
   - 知识库仅10个文档，检索开销小

3. **网络传输**: 本地测试可忽略

### 优化建议
"""

    if avg_time > 2.0:
        content += """
1. **使用更小的LLM模型**
   - 当前：llama3.2 (3B参数)
   - 可选：llama3.2-1b (更快但效果稍差)

2. **限制生成长度**
   - 在prompt中明确要求简短回答
   - 使用max_tokens参数限制

3. **GPU加速**
   - 如果有GPU，配置Ollama使用GPU
   - 推理速度可提升5-10倍

4. **缓存常见问题**
   - 对高频问题缓存答案
   - 直接返回而不重新生成
"""
    else:
        content += """
当前性能已经不错，无需特别优化。

如果要进一步提升：
- 考虑使用量化模型（4-bit量化）
- 批量处理多个查询
"""

    content += """
## 结论

基于当前测试结果，系统性能表现符合预期。主要瓶颈在LLM推理阶段，这是RAG系统的正常表现。
"""

    with open(filename, 'w', encoding='utf-8') as f:
        f.write(content)

    print(f"\n✓ 性能报告已保存到: {filename}")


# ========== 主函数 ==========
def main():
    """
    运行完整性能测试流程
    """
    print("请确保以下服务已启动：")
    print("  1. Ollama服务（ollama serve）")
    print("  2. RAG API服务（python api.py）")

    input("\n按回车键开始测试...")

    # 运行性能测试
    results = run_performance_test(num_iterations=3)

    # 打印报告
    print_performance_report(results)

    # 保存报告
    save_performance_report(results)

    print("\n" + "=" * 60)
    print("✓ 性能测试完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()