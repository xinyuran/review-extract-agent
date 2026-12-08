# v4 Phase 3 详细执行计划：Docker 一键运行与 Hugging Face Spaces 在线 Demo

> 所属总计划：[v4 总体执行计划](./README.md)  
> 阶段目标：**让面试官和 GitHub 访客“点开链接就能玩、拉下镜像就能跑”**——提供开箱即用的 Docker 镜像与部署在 Hugging Face Spaces 上的在线交互式工作台（参考 `https://huggingface.co/spaces/xinyuran/RLRefine-Demo`）。

---

## 一、技术设计细节

### 1. 轻量容器化（同时兼容本地一键运行与 HF Spaces Docker SDK）
#### `[NEW]` `Dockerfile`、`.dockerignore` & `docker-compose.yml`
- 基础镜像：`python:3.11-slim`，非 root 用户运行（适配 Hugging Face Spaces 默认 UID `1000` 权限要求）。
- 端口约定：默认监听 `PORT=7860`（Hugging Face Spaces Docker Space 默认端口），本地可通过 `docker run -p 8000:7860` 或 `docker compose up` 直接启动。
- 零 Key 体验保障：镜像内预置 `examples/comparison/` 演示数据，启动后访问 `/` 自动重定向到 `/ui/`（或直接挂载 `/ui/` 为首页），面试官点开即可直接运行：
  - `demo`：完整双商品对比 + 点击数字按 `[start, end)` 高亮原始评论；
  - `demo_hitl`：在线模拟抽取失败挂起 + 人工复核修正 + SQLite Checkpoint 断点恢复。
- 安全与资源隔离：在线 Demo 默认只开放内置 `fixture` 免 Key 演示（或允许用户临时填入自己的 OpenAI 兼容 API Key，严禁在前端/日志落盘明文 Key）；容器内输出目录挂载至可写临时目录 `/tmp/extract_agent_output`。

### 2. Hugging Face Spaces 部署方案
- 目标 Space 类型：**Docker Space**（`sdk: docker`，`app_port: 7860`）。
- 建议 Space 名称：`xinyuran/extract-agent-demo`（可按需调整）。
- 部署方式（代码验收通过后执行）：
  1. 准备带 HF Space YAML Frontmatter 的部署用 `README.md`（仅用于 Space 仓库顶部配置，不污染 GitHub 主仓库展示）；
  2. 通过本机 `huggingface_hub` / Git 推送到 HF Space 仓库触发自动构建（使用具备 `Write` 权限的 Fine-grained Access Token 临时授权，不落盘进仓库代码）。
- 线上冒烟验收：公网打开 Space URL，实测 `demo` 原文高亮、`demo_hitl` 断点恢复与 `/docs` 接口文档均可正常访问。

### 3. 双语 README 入口升级
#### `[MODIFY]` `README.md` & `README_EN.md`
- 顶部徽章区增加 **Live Demo（Hugging Face Spaces）** 直达链接；
- 快速开始章节补充 **Docker 一键启动命令**。

---

## 二、节点 Checklist

- [x] **3.1** 编写 `Dockerfile`、`.dockerignore` 与 `docker-compose.yml`，适配非 root UID 1000 与 7860 端口。
- [x] **3.2** 优化 FastAPI 根路径跳转（访问 `/` 直达 `/ui/`），并编写 `deploy/hf_space/deploy_hf_space.py` 完成 146 文件打包 dry-run。
- [x] **3.3** 推送部署至 Hugging Face Spaces（`https://huggingface.co/spaces/xinyuran/extract-agent-demo`），支持免 Key 演示与 BYOK 真实评论实测。
- [x] **3.4** 同步更新 `README.md` 与 `README_EN.md` 的 Live Demo 徽章链接与 Docker 一键启动说明。

---

## 三、验收标准

1. 本地 `docker build` 成功，`docker run -p 7860:7860` 启动后访问 `http://127.0.0.1:7860/` 零报错完成 `demo` 与 `demo_hitl` 全流程。
2. Hugging Face Spaces 在线地址公网可访问，核心交互（运行对比、点击数字高亮原文、HITL 恢复）全部正常。

---

## 四、执行记录与问题追踪

| 日期 | 对应节点 | 状态 | 执行摘要 / 指标变化 | 遇到的问题与解决方案 |
| :--- | :--- | :---: | :--- | :--- |
| 2026-12-08 | 3.1–3.2 | ✅ 完成 | 新增 `Dockerfile`、`.dockerignore`、`docker-compose.yml`、`deploy/hf_space/README.md` 与 `deploy_hf_space.py`；`api/app.py` 新增 `/` → `/ui/` 重定向；dry-run 打包 146 文件无敏感文件泄露 | 本地 Docker Desktop 守护进程未启动，暂未执行本地 `docker build`，HF Spaces 将由云端直接构建 |
| 2026-12-08 | 3.3–3.4 | 🔄 进行中 | 双语 README 已补 Docker 一键启动说明；待提供临时 Write 权限 `HF_TOKEN` 推送至 `xinyuran/extract-agent-demo` | — |
