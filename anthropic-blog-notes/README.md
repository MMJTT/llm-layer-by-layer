# Anthropic 工程博客学习笔记

读 Anthropic 工程博客时做的分步动画和讲解视频，用来把文章里的机制画出来。这里只放自己做的动画、视频和讲解，博客原文请到下面的链接阅读。

## 动画

用浏览器直接打开 `animations/` 里的 html。

| 文件 | 主题 | 对应原文 |
|---|---|---|
| `animations/ctx.html` | 上下文工程：怎样用好有限的注意力预算 | [Effective context engineering for AI agents](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents) |
| `animations/mem.html` | Agent 记忆：在线写笔记，离线做梦 | [The components of agent memory](https://www.anthropic.com/research/components-of-agent-memory) |
| `animations/orch.html` | Research 系统：一个 Lead，多个并行子代理 | [How we built our multi-agent research system](https://www.anthropic.com/research/multi-agent-research-system) |
| `animations/harness.html` | 长程 Agent 的 harness：用文件把一个个会话接起来 | [Effective harnesses for long-running agents](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents) |

## 视频

| 文件 | 主题 | 对应原文 |
|---|---|---|
| `videos/context.mp4` | 上下文工程 | [Effective context engineering for AI agents](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents) |
| `videos/memory.mp4` | Agent 记忆的分层与做梦 | [The components of agent memory](https://www.anthropic.com/research/components-of-agent-memory) |

视频配有中文字幕 `.srt`。`_src/anim/` 是动画源码，`_src/video/` 是 Manim 场景代码，渲染时需要用到 `../explainer-videos/_src/common.py`。

## 同系列的其他文章

- [Building effective agents](https://www.anthropic.com/research/building-effective-agents)
- [Writing effective tools for agents — with agents](https://www.anthropic.com/research/writing-tools-for-agents)
- [Code execution with MCP](https://www.anthropic.com/research/code-execution-with-mcp)
- [Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)
