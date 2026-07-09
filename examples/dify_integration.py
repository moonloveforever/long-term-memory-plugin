"""
Example: Using the memory plugin with Dify.

This shows how to integrate the plugin with a Dify agent workflow.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import memory_add, memory_search, memory_context, memory_stats


def main():
    user_id = "dify_user_001"

    # 1. Store some memories during conversation
    print("=== Adding memories during conversation ===")

    result = memory_add(
        content="用户想要一个能自动分析CSV数据并生成报告的工具",
        user_id=user_id,
    )
    print(f"Added: {result}")

    result = memory_add(
        content="用户的公司是一家电商企业，日均订单量约5000单",
        user_id=user_id,
    )
    print(f"Added: {result}")

    result = memory_add(
        content="用户对数据隐私要求很高，希望数据不要离开本地服务器",
        user_id=user_id,
        metadata='{"priority": "high", "category": "requirement"}',
    )
    print(f"Added: {result}")

    # 2. Before responding to user, get memory context
    print("\n=== Getting memory context for agent ===")
    context = memory_context(
        query="帮我设计一个数据分析方案",
        user_id=user_id,
        top_k=5,
    )
    print(context)

    # 3. Search specific memories
    print("\n=== Searching for privacy requirements ===")
    result = memory_search(
        query="数据隐私 本地部署",
        user_id=user_id,
        top_k=3,
    )
    print(result)

    # 4. Check stats
    print("\n=== Memory stats ===")
    print(memory_stats(user_id=user_id))


if __name__ == "__main__":
    main()
