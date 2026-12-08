"""CLI entrypoint: python -m extract_agent.mcp_server"""
from __future__ import annotations

import argparse

from .server import create_mcp_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Agent 标准 MCP Server")
    parser.add_argument(
        "--transport",
        default="stdio",
        choices=["stdio", "streamable-http"],
        help="MCP 传输方式（默认 stdio；远程容器可选 streamable-http）",
    )
    parser.add_argument("--host", default="127.0.0.1", help="streamable-http 监听地址")
    parser.add_argument("--port", type=int, default=8001, help="streamable-http 监听端口")
    args = parser.parse_args()

    server = create_mcp_server(host=args.host, port=args.port)
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
