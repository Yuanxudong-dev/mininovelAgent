# MiniNovel Agent

基于 Claude AI 的自动化小说写作系统,想看什么自己写~ 只需输入一段故事描述，Agent 就会自动完成从需求分析、世界观构建、角色设计、大纲规划到逐章写作的完整流程，并通过多维度质量审查保证内容质量。

## 功能特性

- **全自动写作流水线** — 8 个阶段：需求分析 → 世界观构建 → 角色设计 → 情节大纲 → 章节写作 → 章节摘要 → 质量审查 → 导出
- **双模式使用** — 命令行交互模式 + Web UI 图形界面
- **多模型支持** — 主写作使用 Sonnet（高创意），摘要使用 Haiku（低成本）
- **质量自动审查** — 8 维度评分（情节逻辑、文风一致性、角色一致性、连贯性等），低分自动重写
- **上下文管理** — 章节摘要 + 角色状态追踪 + 线索跟踪，保证长篇连载的一致性
- **预算控制** — 实时追踪 API 调用费用，超预算自动停止
- **检查点恢复** — 每个阶段自动保存检查点（JSON），支持断点续写
- **多体裁支持** — 奇幻、科幻、言情、悬疑、修仙、武侠、冒险等 12 种体裁

## 项目结构

```
mininovelAgent/
├── config/
│   └── config.yaml          # 全局配置（模型、字数、质量控制等）
├── src/
│   ├── main.py              # CLI 入口
│   ├── api_server.py        # FastAPI Web 服务 + WebSocket
│   ├── agent/
│   │   ├── novel_agent.py   # 核心编排 Agent（8 阶段流水线）
│   │   └── prompts.py       # 所有阶段的 Prompt 模板
│   ├── models/
│   │   ├── novel.py         # 小说数据模型
│   │   ├── chapter.py       # 章节数据模型
│   │   ├── character.py     # 角色数据模型
│   │   └── world.py         # 世界观数据模型
│   ├── services/
│   │   ├── api_client.py    # Claude API 客户端（重试 + Token 追踪）
│   │   └── file_service.py  # 文件读写服务
│   └── utils/
│       └── logger.py        # 日志配置
├── frontend/                # Vue 3 + Vite 前端
├── tests/                   # pytest 测试套件
├── output/                  # 生成的小说输出目录
├── requirements.txt
├── .env.example
└── config.yaml
```

## 快速开始

### 1. 安装依赖

```bash
# Python 3.10+
pip install -r requirements.txt

# 前端（可选，仅 Web UI 需要）
cd frontend
npm install
npm run build
```

### 2. 配置 API Key

```bash
cp .env.example .env
# 编辑 .env，填入你的 Anthropic API Key
```

`.env` 文件内容：

```
ANTHROPIC_API_KEY=sk-ant-api03-your-key-here

# 可选：自定义 API 端点（如使用代理）
# ANTHROPIC_BASE_URL=http://localhost:4000

# 可选：覆盖默认模型
# MODEL_ID=claude-sonnet-4-20250514
```

### 3. 使用方式

#### CLI 模式

```bash
# 单次生成
python -m src.main -p "一个关于茶馆魔法师的温馨奇幻故事"

# 交互式引导模式
python -m src.main -i

# 指定详细参数
python -m src.main \
  -p "赛博朋克背景下的盗窃故事，设定在新东京" \
  --title "霓虹之雨" \
  --genre sci-fi \
  --length short \
  --style "第三人称电影感，氛围浓厚"

# 启用详细日志
python -m src.main -p "Story..." -v
```

**长度预设：**

| 预设 | 章节数 | 字数 |
|------|--------|------|
| `short` | 5 章 | ~5,000 字 |
| `medium` | 10 章 | ~15,000 字 |
| `long` | 20 章 | ~30,000 字 |

#### Web UI 模式

```bash
python -m src.api_server --port 8000
# 浏览器访问 http://localhost:8000
```

Web UI 提供：
- 可视化创建小说（选择体裁、长度、风格）
- 实时进度追踪（WebSocket 推送）
- 在线阅读已生成的章节
- API Key 设置页面

### 4. 运行测试

```bash
pytest tests/ -v
```

## 配置说明

编辑 `config/config.yaml` 可调整以下参数：

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `api.model` | 主写作模型 | `claude-sonnet-4-20250514` |
| `api.summary_model` | 摘要模型 | `claude-haiku-4-20250514` |
| `api.max_tokens` | 每次生成最大 tokens | `4096` |
| `api.temperature` | 写作温度（创意度） | `0.8` |
| `novel.default_chapter_words` | 默认每章字数 | `2000` |
| `quality.min_score` | 质量最低接受分 | `7` |
| `quality.max_rewrites` | 低分最大重写次数 | `3` |
| `budget.max_cost_usd` | 单次生成最大费用 | `5.0` |

## 写作流水线

```
用户输入故事描述
       │
       ▼
┌─────────────────┐
│ 1. 需求分析      │  解析用户意图 → 结构化小说规格
└────────┬────────┘
         ▼
┌─────────────────┐
│ 2. 世界观构建    │  地理、历史、魔法体系、社会结构
└────────┬────────┘
         ▼
┌─────────────────┐
│ 3. 角色设计      │  主角/配角/反派，人物弧线
└────────┬────────┘
         ▼
┌─────────────────┐
│ 4. 情节大纲      │  三幕结构 + 章节计划 + 线索埋设
└────────┬────────┘
         ▼
┌─────────────────┐
│ 5. 逐章写作      │  每章：写作 → 质量审查 → 重写(如需) → 摘要
└────────┬────────┘
         ▼
┌─────────────────┐
│ 6. 导出          │  Markdown 完整合集
└─────────────────┘
```

## 支持的体裁

`fantasy` · `sci_fi` · `romance` · `mystery` · `horror` · `historical` · `contemporary` · `xianxia` · `wuxia` · `adventure` · `slice_of_life` · `other`

## 技术栈

- **后端**: Python 3.10+, FastAPI, Pydantic, Anthropic SDK
- **前端**: Vue 3, Vite, Vue Router, marked
- **AI 模型**: Claude Sonnet (写作), Claude Haiku (摘要)
- **日志**: loguru
- **配置**: PyYAML, python-dotenv

## License

MIT
