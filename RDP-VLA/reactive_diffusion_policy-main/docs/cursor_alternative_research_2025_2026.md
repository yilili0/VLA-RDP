# Cursor 平替方案调研报告

## AI 编程助手企业级评估（2025-2026）

## 1. 评估核心维度

本文档基于以下两个核心需求对各工具进行筛选与评估：

- 国内企业版可用性：支持国内网络环境直连，可正常购买与开具发票，无翻墙需求。
- 模型多样性：能够灵活切换多种主流大模型（包括国内外），适应不同任务场景。

## 2. 综合对比速览

| 工具 | 国内可用 | 模型丰富 | 私有部署 | 企业版起价 | 核心定位 |
| --- | --- | --- | --- | --- | --- |
| Kiro (AWS) | ✅ | ✅ | ❌ | $20/人月起 | 规格驱动开发，AWS 生态 |
| Trae (ByteDance) | ✅ | ✅ | ❌ | 约 $10/人月 | 免费起手，国产 AI IDE |
| CodeBuddy (腾讯) | ✅ | ✅ | ✅ | ~15万/10人/年 | 腾讯生态，企业级治理 |
| OpenCode | ✅ | ✅ | ✅ | 开源自部署 | 极致灵活，自主掌控 |
| Windsurf | ⚠️ | ✅ | ⚠️ | $20/人月起 | Agent 能力强，国内不稳 |
| GitHub Copilot | ⚠️ | ✅ | ❌ | $19/人月起 | 成熟生态，大陆网络受限 |

## 3. Kiro

官网：<https://kiro.dev/enterprise/>

### 3.1 基本信息

| 维度 | 说明 |
| --- | --- |
| 来源 | AWS（亚马逊）开发，2025 年发布，基于 VS Code 分支（Open VSX 插件生态） |
| 国内可用性 | ✅ 支持国内访问，AWS 账号体系管理，企业版通过 AWS IAM Identity Center 统一认证 |
| 核心特色 | 规格驱动（Spec-Driven）开发：prompt → 详细规格文档 → 代码 + 文档 + 测试，全链路自动化 |
| IDE 形态 | 独立 IDE（桌面端 + CLI），支持 GitHub / Google / AWS Builder ID 登录 |

### 3.2 支持模型列表

- Claude 系列：Claude Opus 4.7、Claude Opus 4.6、Claude Opus 4.5、Claude Sonnet 4.6、Claude Sonnet 4.5、Claude Sonnet 4.0、Claude Haiku 4.5
- 国产开源模型：DeepSeek 3.2、Qwen3 Coder Next、MiniMax M2.5、MiniMax M2.1、GLM-5
- 智能路由：Auto（自动择优，默认推荐）

模型说明：国产开源模型（DeepSeek、Qwen3、MiniMax、GLM）仅 AWS IAM Identity Center 企业用户可用，credit 倍率更低（0.05x-0.5x）。Opus 系列需 Pro 及以上套餐，Sonnet 4.0 免费套餐可用。

### 3.3 定价详情

| 版本 | 价格 | 额度 |
| --- | --- | --- |
| Free | $0/月 | 50 credits/月（Sonnet 4.0 / 4.5 / Auto 可用） |
| Pro | $20/月 | 1,000 credits/月，解锁 Opus 系列 |
| Pro+ | $40/月 | 3,000 credits/月 |
| Power | $200/月 | 重度用量，适合全职使用者 |
| Enterprise | 联系销售 | AWS IAM 统一管理，企业模型白名单，数据留存配置 |

超额 credit：$0.04/个，需在设置中手动开启超量计费。不同模型 credit 倍率差异显著（Opus 系列 2.2x，DeepSeek 0.25x，Qwen3 0.05x）。

### 3.4 使用体验

- Spec 模式是 Kiro 核心差异点。需求 → 规格文档（含接受标准）→ 任务列表 → 代码，适合大型项目的完整生命周期管理，团队可追溯每个设计决策。
- Vibe 模式与 Cursor 体验接近，但 Kiro 会频繁建议切换到 Spec 处理复杂任务，有时打断心流。
- Agent Hooks 支持在代码提交、文件保存等事件触发时自动执行 AI 任务，适合嵌入 CI/CD 流程。
- 主要槽点：Pro+ 套餐在重度 Spec 使用下有时 15 分钟内耗尽月度额度，社区投诉强烈；$200 的 Power 套餐与 $40 Pro+ 之间跨度被普遍认为过大。

## 4. Trae

官网：<https://www.trae.cn/enterprise>

### 4.1 基本信息

| 维度 | 说明 |
| --- | --- |
| 来源 | 字节跳动出品，2025 年 1 月发布国际版，3 月推出国内版，月活超百万（截至 2025 年 6 月） |
| 国内可用性 | ✅ 国内版直接可用；海外版下载和账号登录需科学上网 |
| 核心特色 | Builder 模式：自然语言 → 完整项目脚手架（含前后端配置）；支持 MCP 协议与自定义 Agent |
| IDE 形态 | 基于 VS Code 分支的独立 IDE，完整支持 VS Code Marketplace 扩展，支持 SSH Remote |

### 4.2 支持模型列表

- Anthropic：Claude 3.5 Sonnet、Claude 3.7 Sonnet、Claude 4 Sonnet（最新）
- OpenAI：GPT-4o、GPT-4o mini
- DeepSeek：DeepSeek R1、DeepSeek Chat V3
- Google：Gemini 2.5 Pro
- ByteDance：豆包 1.5-pro（国内版）

模型说明：免费版即可访问全部主流模型，区别在于请求额度（快速 vs 慢速请求）。豆包系列仅国内版可用，国际版无法访问字节自有模型。

### 4.3 定价详情

| 版本 | 价格 | 额度 / 说明 |
| --- | --- | --- |
| Free | $0/月 | 5,000 次/月自动补全 + 10 次快速 premium 请求 + 50 次慢速请求 |
| Pro | $10/月（首月 $3 优惠） | 无限自动补全，较高 premium 模型额度 |
| 加量包 | $3 / $7 / $12 | 对应 100 / 300 / 600 次额外请求，30 天有效期 |
| 企业版 | 联系商务定价 | SSO、集中账单、管理后台；无官方公开价格矩阵 |

### 4.4 使用体验

- Builder 模式是最受好评的功能，一句话生成完整多文件项目，实测 CRUD 应用约 38 秒可得到可运行代码，绿地项目体验强于 Cursor。
- 多模态支持：可上传截图或 Figma 链接直接生成 UI 代码，实测复杂列表页设计还原度约 98%。
- 长上下文：对大型已有代码库的深度理解和上下文维持略逊于 Cursor，长会话后质量有所下滑。
- ⚠️ 隐私注意：遥测数据与字节跳动旗下关联公司共享，账号注销后数据保留 5 年，无法关闭遥测，敏感项目需谨慎评估。
- 发版节奏：几乎每日一版，功能成熟度快速爬坡；稳定性敏感场景建议观察后再大规模落地。

## 5. 腾讯云 CodeBuddy

官网：<https://www.codebuddy.ai>

### 5.1 基本信息

| 维度 | 说明 |
| --- | --- |
| 来源 | 腾讯云出品，2025 年正式发布企业版，内部 12,000+ 工程师使用，新增代码 50%+ 由 AI 生成 |
| 国内可用性 | ✅ 完全国内可用，支持腾讯云账号体系，可对接企业微信、钉钉等 |
| 核心特色 | Craft 智能体（多文件协同编码）；企业自定义 Agent 共享；Design to Code；微信小程序深度整合 |
| IDE 形态 | 独立 CodeBuddy IDE + VS Code / JetBrains / 微信开发者工具插件三种形态 |

### 5.2 支持模型列表

- 腾讯自研：Hunyuan（混元）系列、Hy3-preview（最新，295B MoE）
- DeepSeek：DeepSeek R1、DeepSeek V3.1、DeepSeek V3.2
- Claude：Claude 系列（企业版可选）
- 国际版：GPT 系列、Gemini 系列

模型说明：国内版默认使用混元 + DeepSeek，国际版追加 GPT/Gemini；Claude 系列仅企业版可按需开通。Hy3-preview 于 2026 年 4 月发布，agentic 能力大幅提升，已在 CodeBuddy 全量上线。

### 5.3 定价详情

| 版本 | 价格 | 说明 |
| --- | --- | --- |
| 个人版 | 限时免费 | 1,000 credits/月 + 每日 100 credits 赠送 |
| Pro（个人） | $10/月 | 全量高级模型访问，无限 BuddyTab 与 Next Edit Prediction |
| 企业旗舰版 | 限时免费（正式价待定） | SSO、集中账单、管理后台、企业知识库 |
| 企业私有化 | 约 15 万元/10人/年起（按年议价） | 私有化部署 + 现场支持，可申请 30 天 POC 免费体验 |

### 5.4 使用体验

- Craft 智能体从零构建项目时实测突出，一次生成完整项目结构，微信小程序项目实测 38 秒生成可运行代码。
- 企业 Agent 共享：企业账号下创建的 AI Agent 可供全员使用，多个 Agent 之间可相互调用，适合构建企业工具链。
- Design to Code：上传 Figma 链接生成含 Color Token 和 `rpx` 自适应样式的小程序代码，实测复杂列表页还原度约 98%。
- 合规认证：已通过等保三级及国密双加密认证，适合金融、政府等对安全合规要求高的行业。
- 主要不足：Code Review 能力较弱；超长上下文场景偶有死循环问题；企业版正式定价尚未完全公开。

## 6. OpenCode

官网：<https://opencode.ai/>

### 6.1 基本信息

| 维度 | 说明 |
| --- | --- |
| 来源 | 开源 AI 编码 Agent，MIT 协议，社区驱动开发 |
| 国内可用性 | ✅ 完全开源自部署，企业可自行配置任意国内合规大模型 API，无任何网络依赖 |
| 核心特色 | 极致灵活：自主选择模型、自主部署、数据完全不出境，TCO 在大团队规模下最优 |
| IDE 形态 | 终端 TUI / 桌面 GUI / VS Code 扩展三种形态，适合不同工作流，SSH 远程环境友好 |

### 6.2 支持模型列表

- 兼容接口：任意 OpenAI 兼容 API、任意 Anthropic 兼容 API
- 国内模型：通义千问 / Qwen、DeepSeek 系列、混元（Hunyuan）、文心一言（ERNIE）、智谱 GLM、MiniMax等自定义接入
- 国际模型：Claude 全系列、GPT 全系列、Gemini 系列（通过 API Key）

模型说明：模型范围等同于“能提供 API 的所有模型”。企业可接入私有微调模型或本地部署的开源模型（Llama、Qwen 等），是模型自主度最高的方案。

### 6.3 定价说明

OpenCode 本体完全免费开源，部署成本主要来自：

- 模型 API 费用：按调用量计费，接国内大模型成本可控；使用本地模型则几乎零边际成本。
- 运维成本：需自行搭建和维护；有基础 DevOps 能力的团队可快速落地，无商业授权费。
- TCO 优势：团队规模越大，相比按席位收费的商业产品节省越明显。

### 6.4 使用体验

- 终端 TUI 模式对 CLI 重度用户极友好，可在 SSH 远程服务器环境中直接使用，无需图形界面。
- 功能完整度：相比商业 IDE 略简，适合技术能力强、有自定义需求的工程团队，而非开箱即用场景。
- 安全合规：数据完全在本地/私有云流转，对代码安全要求极高（金融、军工、政府）的场景首选。

## 7. Windsurf

官网：<https://windsurf.com/>

> ⚠️ 注意：海外产品，国内访问稳定性无法保障，企业级使用需自行解决网络问题。

### 7.1 基本信息

| 维度 | 说明 |
| --- | --- |
| 来源 | Codeium 公司出品（原名 Codeium），2024 年底以 Windsurf 品牌重新发布 |
| 国内可用性 | ⚠️ 无官方国内加速，但支持微信支付 / 支付宝，付款无障碍，主要阻碍是网络稳定性 |
| 核心特色 | Cascade Agent：深度代码库感知与多步骤推理；支持 Devin 云端 Agent；混合部署（Hybrid Deployment） |
| IDE 形态 | 独立 IDE（基于 VS Code），企业版支持 RBAC、SSO、混合部署 |

### 7.2 支持模型列表

- 自研模型：SWE-1.6（最新前沿 Agent 模型）、SWE-1.5、SWE-1-mini（Tab 补全专用）、Adaptive（智能路由，默认推荐）
- Anthropic：Claude Opus 4.7、Claude Opus 4.6、Claude Opus 4.5、Claude Sonnet 4.6、Claude Sonnet 4.5
- OpenAI：GPT-5.5、GPT-5.4、GPT-5.3-Codex、GPT-5.2-Codex、GPT-5.1-Codex（免费）
- Google：Gemini 3.1 Pro、Gemini 3 Flash、Gemini 2.5 Pro
- xAI：Grok Code Fast（免费）
- BYOK：支持自带 API Key 使用部分模型

模型说明：GPT-5.1-Codex 和 Grok Code Fast 为 0 credit 免费模型，适合日常开发节省配额。Claude Opus 系列消耗最高（约 20x credit），重度使用 Pro 套餐月底前容易耗尽。

### 7.3 定价详情（2026 年 3 月更新）

| 版本 | 价格 | 额度 / 特点 |
| --- | --- | --- |
| Free | $0/月 | 25 credits/月，基础体验 |
| Pro | $20/月 | 500 credits/月，全模型访问（原 $15，2026.3 涨价） |
| Max | $200/月 | Pro 的 20 倍额度上限，重度用量 |
| Teams | $40/人月 | 500 credits/人月，团队协作、使用分析（原 $30） |
| Enterprise | 联系销售 | 1,000 credits/人月，RBAC、SSO、混合部署、专属客户经理 |

超额加购：$10/250 credits，永不过期（新计费模式改善，旧版 credit 有到期问题）。

### 7.4 使用体验

- Cascade Agent 是核心优势：对整个代码库有深度感知，执行多步骤修改时能保持上下文一致，大幅减少“AI 乱改”问题。
- Devin 集成：2026 年 4 月起，可在 Windsurf 内一键将任务委派给 Devin 云端 Agent，Devin 在独立 VM 运行后将修改推送回本地。
- 模型最丰富：在所有工具中支持的模型种类最多，Anthropic、OpenAI、Google、xAI 四大厂全覆盖，加上自研 SWE 系列。
- 2026.3 涨价：Pro $15 → $20、Teams $30 → $40，社区有较大反弹；旧用户继续享受 $15 老价格。
- 国内限制：无官方代理，企业需自行评估网络可用性方案。

## 8. GitHub Copilot

官网：<https://github.com/features/copilot>

> ⚠️ 注意：中国大陆常规企业网络下无法稳定直连。香港地区可正常使用。

### 8.1 基本信息

| 维度 | 说明 |
| --- | --- |
| 来源 | GitHub（Microsoft）出品，目前全球用户规模最大的 AI 编程助手 |
| 国内可用性 | ⚠️ 大陆网络受限；香港区域可使用；Business / Enterprise 支持自带 API Key 扩展模型 |
| 核心特色 | 唯一提供代码开发 → 安全扫描 → CI/CD 完整软件生命周期一体化管理的平台，生态成熟度最高 |
| IDE 形态 | 插件：VS Code、JetBrains、Visual Studio、Neovim 等全主流 IDE 均支持 |

### 8.2 支持模型列表

- Anthropic：Claude Opus 4.7（preview）、Claude Opus 4.6、Claude Sonnet 4.6、Claude Sonnet 4.5、Claude Sonnet 4.0、Claude Haiku 4.5
- OpenAI：GPT-5.5、GPT-5.4、GPT-5.3-Codex、GPT-5.2-Codex、GPT-5.2、GPT-5 mini、GPT-4.1、GPT-4o
- Google：Gemini 3.1 Pro（preview）、Gemini 3 Flash（preview）、Gemini 2.5 Pro
- xAI：Grok Code Fast 1
- BYOK：支持接入 Azure OpenAI、Anthropic API、自定义端点
- Auto：Auto 自动路由（从 GPT-4.1、GPT-5 mini、Claude Sonnet 系列等择优）

模型说明：所有模型均有 premium request 倍率，GPT-4.1 / GPT-4o 倍率为 1x（最经济），Opus 4.7 倍率 7.5x（限时促销）。Business / Enterprise 管理员可启用或禁用特定模型的组织级访问权限。2026 年 6 月起将切换为 usage-based 计费模式。

### 8.3 定价详情

| 版本 | 价格 | 主要权益 |
| --- | --- | --- |
| Free（个人） | $0/月 | 2,000 次/月补全，50 次 chat，基础模型 |
| Pro | $10/人月 | 无限补全，300 次 premium chat/月，更多模型 |
| Pro+ | $21/人月 | 无限补全，1,500 次 premium chat/月，更多模型 |
| Business | $19/人月 | 统一策略管理、组织知识库、审计日志、SAML SSO |
| Enterprise | $39/人月 | 自定义模型 fine-tuning、Advanced Security 集成、专属实例部署 |

### 8.4 核心能力

- 全生命周期：代码托管 → AI 补全 → 安全扫描（CodeQL + Dependabot）→ CI/CD（GitHub Actions）→ 发布，全链路无割裂。
- Agent 编程：Copilot Coding Agent 支持自主完成 PR，Microsoft .NET 团队实测成功率 67-72%；另可接入 Claude / Codex 第三方 Agent。
- 企业治理：多组织集中管理、RBAC、策略统一下推，适合 1000+ 人规模的研发组织。
- 生态：Marketplace 数千扩展可快速接入 Jira、Slack、AWS、Azure 等企业常用工具。

## 9. 选型建议

| 场景 | 推荐方案 |
| --- | --- |
| 合规优先 / 数据不出境 | 通义灵码企业专属版（VPC）或 OpenCode（自部署） |
| 快速落地 / 预算有限 | Trae 国内版（个人近乎免费，企业版联系商务） |
| 腾讯 / 微信小程序生态 | CodeBuddy（深度整合 + 企业 Agent 共享） |
| 需要最广泛模型选择 | Windsurf（六大模型系列，含自研 SWE） |
| 需要完整 DevOps 管线 | GitHub Copilot Enterprise（香港区域或有网络条件时） |
| 技术团队 / 极致灵活 | OpenCode（自部署 + 任意模型 API） |
| AWS 生态 + 规格驱动开发 | Kiro Pro / Enterprise（含国产开源模型低成本选项） |

## 10. 总结

如果企业的优先级是国内可用、采购顺畅、模型选择灵活，那么第一梯队更适合优先评估：

- Trae
- CodeBuddy
- OpenCode
- Kiro

如果企业还希望进一步强化 Agent 能力或 DevOps 一体化能力，则可在具备网络条件的前提下补充评估：

- Windsurf
- GitHub Copilot

本文档基于公开信息及截至 2026 年 4 月的产品状态整理，定价与功能以各产品官网为准。
