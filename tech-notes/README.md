# 跨机技术知识库（`tech-notes`）

本目录用于实现 **工作电脑 ↔ 个人电脑** 的跨机技术文档协同：

- **白天（工作电脑）**：使用 Orca 对在研/历史工控与 MCU 固件模块进行**脱敏提炼**，以纯技术 Markdown 沉淀至本目录并推送到个人私有仓库。
- **晚上（个人电脑）**：拉取更新至本地 Obsidian 阅读复盘，并供 Orca 智能体持续打磨 **嵌入式简历 V0.5**、准备面试高频追问以及系统化推进 **FreeRTOS** 学习与实验。

---

## 一、目录结构导航

```text
tech-notes/
├── README.md                       # 本文件：总索引与双机协同速查指南
├── 项目模块脱敏提炼模板.md            # 工作电脑 Orca 一键脱敏 Prompt + 固件复盘标准骨架
├── 项目脱敏复盘/
│   └── README.md                   # 脉冲拧紧控制、工业总线通信、Boost 升压控制等模块复盘（直通简历 V0.5）
├── FreeRTOS学习与实验/
│   └── README.md                   # 内核机制、NVIC 与 FromISR 边界、调度与同步互斥实验记录
└── 面试追问与题库/
    └── README.md                   # 简历高频追问预判、底层八股与 STAR 应答话术
```

快捷跳转：
- [项目模块脱敏提炼模板](./项目模块脱敏提炼模板.md)
- [项目脱敏复盘](./项目脱敏复盘/README.md)
- [FreeRTOS学习与实验](./FreeRTOS学习与实验/README.md)
- [面试追问与题库](./面试追问与题库/README.md)

---

## 二、工作电脑首次 `clone` 后的局部 Git 身份隔离

在工作电脑上克隆或打开本私有仓库后，**务必仅对当前仓库配置局部身份**，防止提交记录混入公司邮箱，或反过来污染公司项目的全局 Git 配置：

```bash
# 1. 进入本仓库根目录（路径按工作电脑实际位置调整）
cd /path/to/Daily

# 2. 仅设置当前仓库的局部身份（严禁加 --global！）
git config user.name "seashine33"
git config user.email "<你的个人GitHub邮箱>"

# 3. 验证仅局部生效（应看到上面设置的个人 name/email）
git config --local --list | findstr user.
```

> [!WARNING]
> **切勿在工作电脑对个人身份执行 `git config --global`！** 否则会导致公司代码仓库的提交记录变成个人账号/邮箱。

---

## 三、双机分支同步指南（基于本仓库实测分支结构）

### 当前仓库分支现状
- `home`（跟踪 `origin/home`）：个人电脑日常使用分支，包含个人 `time/`、`task/`、`note/` 等目录。
- `work`（跟踪 `origin/work`）：工作电脑日常使用分支，历史提交与 `home` 自 2025 年初起已独立分叉。
- `main`（跟踪 `origin/main`）：历史曾通过 PR 合并过 `work`，目前本地 `main` 落后于 `origin/main`。
- 仓库根目录的旧脚本 `push.bat` 固定执行 `git push origin main`，**双机同步期间请勿使用 `push.bat`**。

### 推荐方案：沿用 `work` / `home` 双分支 + 按目录精准同步（零冲突、隐私隔离）

直接将 `home` 与 `work` 整分支合并容易在 `time/`、`task/` 触发冲突，且会把个人生活记录同步到工作电脑。最稳妥的做法是**保持个人机在 `home`、工作机在 `work`，仅按目录拉取 `tech-notes/`**：

#### 1. 首次初始化（仅执行一次）
```bash
# 【个人电脑 · home 分支】先提交本目录并推送
git add tech-notes
git commit -m "docs(tech-notes): 初始化跨机技术知识库目录与脱敏模板"
git push origin home

# 【工作电脑 · work 分支】拉取远端并仅检出 tech-notes 目录
git fetch origin
git checkout origin/home -- tech-notes
git add tech-notes
git commit -m "docs(tech-notes): 同步跨机技术知识库骨架"
git push origin work
```

#### 2. 日常协同流程
- **白天 · 工作电脑（`work` 分支）**：在 `tech-notes/项目脱敏复盘/` 新增或更新脱敏文档后推送：
  ```bash
  git add tech-notes
  git commit -m "docs(tech-notes): 新增<模块名>脱敏复盘"
  git push origin work
  ```
- **晚上 · 个人电脑（`home` 分支）**：仅把工作电脑的 `tech-notes/项目脱敏复盘`（或整个 `tech-notes`）拉到当前工作区：
  ```bash
  git fetch origin
  # 推荐按子目录精准同步，避免覆盖个人电脑独写的 FreeRTOS/面试笔记：
  git checkout origin/work -- tech-notes/项目脱敏复盘
  # 确认无误后在 home 分支提交留档
  git add tech-notes
  git commit -m "docs(tech-notes): 同步工作机项目复盘笔记"
  git push origin home
  ```
- **反向同步（可选）**：若晚上在个人电脑更新了模板或想让工作电脑也看到最新文档，第二天在工作电脑执行：
  ```bash
  git fetch origin
  git checkout origin/home -- tech-notes/项目模块脱敏提炼模板.md
  ```

> [!TIP]
> **目录写入分工约定（彻底杜绝互相覆盖）**：
> - 工作电脑主写：`tech-notes/项目脱敏复盘/`
> - 个人电脑主写：`tech-notes/FreeRTOS学习与实验/`、`tech-notes/面试追问与题库/`、以及模板迭代与简历加工。

---

## 四、脱敏红线提醒（铁律）

本仓库虽为个人私有仓库，但仍需严格遵守职业保密底线，**任何进入 `tech-notes/` 的文档必须满足以下红线**：

| 允许沉淀（纯工程能力与通用技术） | 严禁入库（涉密与公司资产红线） |
| :--- | :--- |
| 通用系统架构、模块职责划分、状态机与时序图 | 公司原始 `.c` / `.h` / `.ld` / `.ioc` 等源码与工程文件 |
| MCU 外设配置机理（Timer/PWM/ADC/DMA/NVIC 优先级思路） | 公司名称、客户名称、内部项目代号、产品具体型号/料号 |
| 高度抽象的算法伪代码与控制公式（如 PID、软启动、滤波思路） | 私有通信协议完整帧格式表、指令码全表、校验盐值/密钥 |
| 脱敏后的工程量化指标（如控制周期、抖动范围、收敛时间、CPU 占用率） | 原始原理图/PCB 截图、含内部标识的日志/抓包原文件 |
| 排障方法论（示波器/逻辑分析仪/寄存器定位路径与根因总结） | 内部服务器 IP、Git 内网地址、同事姓名或工号 |
