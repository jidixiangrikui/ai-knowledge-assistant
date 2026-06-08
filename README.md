# AI 个人知识库问答助手

这是一个适合新手练手、也可以写进简历的 RAG 文档问答项目。用户上传 `.txt` 或 `.pdf` 文件后，应用会读取资料、切分文本、生成向量索引，并在提问时先检索相关片段，再让 AI 基于片段回答，同时展示引用来源。

## 项目截图

![AI 个人知识库问答助手](assets/app-screenshot.png)

## 演示材料

- [演示用问答样例](docs/demo_qa.md)：包含事实查询、规则查询、经营分析、全库深搜和资料未命中测试。

## 项目亮点

- 双模型架构：DeepSeek 负责生成回答，通义千问 `text-embedding-v4` 负责向量化检索。
- 本地向量检索：使用 FAISS 保存和加载本地索引，避免每次重新处理大文件。
- 百万字级资料支持：支持把大型 TXT/PDF 离线构建为本地知识库。
- 全库深搜：可扫描全部片段后精选证据，适合长篇小说、长报告的跨章节分析。
- 索引管理：页面展示索引大小、更新时间、向量模型、文件来源和片段统计。
- 可追溯回答：每次回答都会展示引用片段、片段编号和相关度。
- 会话管理：支持保存聊天记录为 Markdown/JSON，并可在页面中重新加载。
- 演示友好：页面提供示例问题、索引概览、回答耗时和引用数量，适合现场展示。
- Streamlit 新版 UI：使用 `st.pills`、Material Symbols 图标、toast 提示和新版 `width` 参数优化交互。
- 本地友好：虚拟环境、缓存、临时文件和索引都放在项目目录，减少 C 盘占用。

## 功能

- 上传 `.txt` / `.pdf` 文件
- 自动读取文本并切分成片段
- 使用通义千问 `text-embedding-v4` 生成向量
- 使用 FAISS 做本地相似度检索
- 使用 DeepSeek/Sub2API 生成回答
- 显示回答引用的原文片段
- 显示索引状态、文件数量、向量维度、回答耗时和引用数量
- 显示本地索引大小、更新时间、向量模型和资料来源概览
- 提供示例问题快捷入口，方便快速演示
- 当前会话内保存问答历史
- 支持把当前聊天记录保存为本地 Markdown/JSON 文件，并可在页面中重新加载
- 资料里没有明确答案时，要求 AI 回答“资料中没有找到明确答案”
- 支持多种回答模式：严谨问答、分析解读、全库深搜、自由讨论

## 架构

```text
TXT/PDF 资料
  -> 文本提取与切分
  -> 通义千问 text-embedding-v4 生成向量
  -> FAISS 本地索引
  -> 用户问题向量化
  -> 向量检索 / 全库深搜 / 证据筛选
  -> DeepSeek 结合证据生成回答
  -> 展示回答、引用片段、聊天记录
```

## 回答模式

- 严谨问答：只根据资料回答，适合查事实、防止胡编。
- 分析解读：优先根据资料回答，允许做归纳、推理和评价，并区分资料事实与分析。
- 全库深搜：先扫描全部片段，再精选证据，适合问伏笔、来源、人物能力、跨章节设定。
- 自由讨论：结合资料和常识回答，适合开放问题、读书讨论和观点延展。

分析模式默认会先检索 300 个候选片段，再筛选约 30 个核心片段，并自动补充相邻片段给模型。这样适合长篇小说、长报告等资料，不会把 300 个片段全部塞进模型上下文。

## 技术栈

- Python
- Streamlit
- OpenAI API
- FAISS
- pypdf
- NumPy

## 尽量减少 C 盘占用

建议在项目目录内创建虚拟环境、缓存和临时目录。下面命令会把 pip 缓存和临时文件放在当前项目目录中。

```powershell
cd "E:\cad jianmo\ai-knowledge-assistant"
New-Item -ItemType Directory -Force .cache\pip
New-Item -ItemType Directory -Force .tmp
$env:PIP_CACHE_DIR = "$PWD\.cache\pip"
$env:TEMP = "$PWD\.tmp"
$env:TMP = "$PWD\.tmp"
$env:STREAMLIT_CONFIG_DIR = "$PWD\.cache\streamlit"
```

如果你的系统 Python 安装在 C 盘，运行 Python 时仍然会读取 C 盘已有解释器文件。本项目的目标是避免新增大体积依赖缓存、临时文件和模型文件到 C 盘。

## 安装

先确认电脑已经安装 Python 3.10 或更高版本。然后在项目目录执行：

```powershell
cd "E:\cad jianmo\ai-knowledge-assistant"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:PIP_CACHE_DIR = "$PWD\.cache\pip"
$env:TEMP = "$PWD\.tmp"
$env:TMP = "$PWD\.tmp"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 配置 API Key

复制 `.env.example` 为 `.env`，填入你的 OpenAI API key：

```powershell
Copy-Item .env.example .env
notepad .env
```

`.env` 示例：

```env
CHAT_API_KEY=你的聊天模型_API_Key
CHAT_BASE_URL=http://127.0.0.1:8080/v1
CHAT_MODEL=deepseek-chat
CHAT_API_MODE=auto

EMBEDDING_API_KEY=你的通义千问_API_Key
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_MODEL=text-embedding-v4
```

不要把真实 API key 上传到 GitHub。

## DeepSeek + 通义千问 embedding 部署

你的推荐配置是：

- 聊天模型：DeepSeek，直接用 DeepSeek API 或走本地 Sub2API。
- 向量模型：通义千问 `text-embedding-v4`，走阿里云百炼 OpenAI 兼容接口。

如果 DeepSeek 走本地 Sub2API，`.env` 写成：

```env
CHAT_API_KEY=你在_Sub2API_里生成的_API_Key
CHAT_BASE_URL=http://127.0.0.1:8080/v1
CHAT_MODEL=deepseek-chat
CHAT_API_MODE=auto

EMBEDDING_API_KEY=你的阿里云百炼_API_Key
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_MODEL=text-embedding-v4
```

如果 DeepSeek 直接走官方 API，`.env` 写成：

```env
CHAT_API_KEY=你的_DeepSeek_API_Key
CHAT_BASE_URL=https://api.deepseek.com/v1
CHAT_MODEL=deepseek-chat
CHAT_API_MODE=chat_completions

EMBEDDING_API_KEY=你的阿里云百炼_API_Key
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_MODEL=text-embedding-v4
```

`CHAT_API_MODE=auto` 会优先尝试 Responses API，如果代理不支持，会自动回退到 `chat/completions`。DeepSeek 官方 API 建议直接使用 `CHAT_API_MODE=chat_completions`。

可以用下面命令分别测试两个接口。

测试通义千问 embedding：

```powershell
$headers = @{ Authorization = "Bearer 你的阿里云百炼_API_Key" }
$body = @{
  model = "text-embedding-v4"
  input = "测试向量模型是否可用"
} | ConvertTo-Json -Depth 5

Invoke-WebRequest `
  -Uri "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings" `
  -Method POST `
  -Headers $headers `
  -ContentType "application/json" `
  -Body $body
```

测试 DeepSeek/Sub2API 聊天：

```powershell
$headers = @{ Authorization = "Bearer 你的聊天_API_Key" }
$body = @{
  model = "deepseek-chat"
  messages = @(
    @{ role = "user"; content = "你好，回复 ok" }
  )
} | ConvertTo-Json -Depth 5

Invoke-WebRequest `
  -Uri "http://127.0.0.1:8080/v1/chat/completions" `
  -Method POST `
  -Headers $headers `
  -ContentType "application/json" `
  -Body $body
```

## 运行

```powershell
cd "E:\cad jianmo\ai-knowledge-assistant"
.\.venv\Scripts\Activate.ps1
$env:PIP_CACHE_DIR = "$PWD\.cache\pip"
$env:TEMP = "$PWD\.tmp"
$env:TMP = "$PWD\.tmp"
$env:STREAMLIT_CONFIG_DIR = "$PWD\.cache\streamlit"
streamlit run app.py
```

打开浏览器后：

1. 在左侧上传 `.txt` 或 `.pdf` 文件。
2. 点击“建立索引”。
3. 在输入框提问。
4. 查看 AI 回答和“引用来源 / 参考片段”。

## 支持百万字级资料

如果资料很大，比如 300 万字，不建议通过网页上传。推荐把资料放进项目目录下的 `knowledge_sources`，然后离线构建一次本地索引。

```powershell
cd "E:\cad jianmo\ai-knowledge-assistant"
New-Item -ItemType Directory -Force knowledge_sources
```

把大 `.txt` / `.pdf` 文件放进：

```text
E:\cad jianmo\ai-knowledge-assistant\knowledge_sources
```

然后运行：

```powershell
.\.venv\Scripts\Activate.ps1
$env:PIP_CACHE_DIR = "$PWD\.cache\pip"
$env:TEMP = "$PWD\.tmp"
$env:TMP = "$PWD\.tmp"
python build_large_index.py --source-dir knowledge_sources --index-dir local_index --batch-size 32
```

构建完成后会生成：

```text
local_index\faiss.index
local_index\embeddings.npy
local_index\chunks.jsonl
local_index\metadata.json
```

再次启动网页：

```powershell
streamlit run app.py
```

左侧会出现“加载本地大索引”按钮。点击后即可查询大规模资料，不需要重新上传文件。

300 万字通常会切成数千个片段，构建索引会消耗 embedding API 额度，也需要等待一段时间。构建完成后，日常查询只会为“问题本身”生成一次 embedding，速度会快很多。

## RAG 流程

本项目的核心流程是：

```text
上传文档 -> 提取文字 -> 文本切分 -> 生成向量 -> FAISS 检索 -> AI 基于片段回答 -> 显示引用来源
```

这和普通聊天机器人不同。普通聊天机器人直接回答问题，而 RAG 会先从你的资料里找相关内容，再把这些内容交给模型生成回答，因此更适合个人知识库、课程资料问答、论文资料检索等场景。

## 简历写法示例

可以写成：

```text
开发了一个基于 RAG 的 AI 个人知识库问答系统，支持 TXT/PDF 文档解析、文本切分、向量化检索和引用来源展示。项目使用 Streamlit 构建交互界面，采用通义千问 text-embedding-v4 生成文本向量，使用 FAISS 保存本地向量索引，并调用 DeepSeek/Sub2API 基于检索证据生成回答。系统支持百万字级资料离线构建索引、全库深搜、回答模式切换以及聊天记录保存与加载，适用于个人学习资料管理和长文本分析场景。
```

也可以拆成简历项目要点：

```text
- 基于 Streamlit + FAISS 实现 RAG 文档问答系统，支持 TXT/PDF 解析、文本切分、向量检索和引用来源展示。
- 接入 DeepSeek 作为回答模型、通义千问 text-embedding-v4 作为向量模型，实现生成模型与 embedding 模型分离配置。
- 设计离线索引构建脚本，支持百万字级资料批量 embedding、断点续建、本地 FAISS 索引保存与加载。
- 实现严谨问答、分析解读、全库深搜和自由讨论等回答模式，提升长文本检索和跨章节分析能力。
- 支持聊天记录保存为 Markdown/JSON，并可在页面中重新加载，方便演示和复盘。
```

## 常见问题

### 页面提示没有 OPENAI_API_KEY

确认项目目录下有 `.env` 文件，并且里面已经填写：

```env
OPENAI_API_KEY=你的_API_KEY
```

修改 `.env` 后需要重启 Streamlit。

### PDF 上传后没有内容

有些 PDF 是扫描图片，不包含可提取文字。第一版只处理可复制文本的 PDF，不做 OCR。

### FAISS 安装失败

请确认 Python 版本为 3.10 或更高。如果仍然失败，可以先升级 pip：

```powershell
python -m pip install --upgrade pip
python -m pip install faiss-cpu
```
