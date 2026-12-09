# 嵌入式技术知识库（`tech-notes`）

本目录定位为**嵌入式技术知识库**，用于系统化沉淀 MCU 固件架构、外设驱动机理、实时控制时序、FreeRTOS 内核实验以及常见底层排障经验，便于在不同开发环境下持续查阅与复用。

---

## 一、目录结构导航

```text
tech-notes/
├── README.md                       # 本文件：知识库总索引、同步速查与写作规范
├── 模块技术复盘模板.md               # AI 辅助代码架构梳理 Prompt + 嵌入式模块笔记标准骨架
├── 架构与模块复盘/
│   └── README.md                   # 电机/脉冲控制、工业总线通信、电源拓扑控制、底层外设驱动复盘
├── FreeRTOS学习与实验/
│   └── README.md                   # 调度机制、NVIC 与 FromISR 边界、同步互斥与内存诊断实验
└── 核心原理与深度问答/
    └── README.md                   # C 语言底层、Cortex-M 内核与中断、RTOS 并发、硬件联合排障解析
```

快捷跳转：
- [模块技术复盘模板](./模块技术复盘模板.md)
- [架构与模块复盘](./架构与模块复盘/README.md)
- [FreeRTOS学习与实验](./FreeRTOS学习与实验/README.md)
- [核心原理与深度问答](./核心原理与深度问答/README.md)

---

## 二、局部 Git 身份配置提醒（多环境邮箱隔离）

在多台开发机切换使用时，建议仅对当前仓库设置局部 `user.name` 与 `user.email`，避免不同环境的提交作者与邮箱混用，同时不影响系统的全局默认 Git 配置：

```bash
# 1. 进入当前仓库根目录（路径按实际位置调整）
cd /path/to/Daily

# 2. 仅配置当前仓库的局部身份（不要加 --global）
git config user.name "seashine33"
git config user.email "<对应环境的提交邮箱>"

# 3. 检查局部配置是否生效
git config --local --list | findstr user.
```

> [!NOTE]
> 请勿对该仓库身份执行 `git config --global`，以免覆盖其他工程目录的默认提交配置。

---

## 三、双机分支同步速查（`home` / `work` 按目录同步）

### 分支约定说明
- `home`（跟踪 `origin/home`）与 `work`（跟踪 `origin/work`）两条分支各自独立演进，包含不同的日常目录（如 `time/`、`task/`、`note/`）。
- 直接跨分支整分支合并容易在日常目录产生大量冲突，推荐采用**各分支保持独立 + 按目录同步 `tech-notes/`** 的方式维护技术笔记。
- 根目录旧脚本 `push.bat` 固定推送至 `main` 分支，同步 `tech-notes/` 时请直接使用下方 Git 命令，不要执行 `push.bat`。

### 1. 首次目录同步（仅需一次）

```bash
# 【home 分支】提交并推送 tech-notes 初始结构
git add tech-notes
git commit -m "docs(tech-notes): 初始化嵌入式技术知识库目录与模板"
git push origin home

# 【work 分支】拉取远端并仅检出 tech-notes 目录
git fetch origin
git checkout origin/home -- tech-notes
git add tech-notes
git commit -m "docs(tech-notes): 同步嵌入式技术知识库骨架"
git push origin work
```

### 2. 日常按目录同步流程

- **在 `work` 分支新增或更新模块复盘后推送**：
  ```bash
  git add tech-notes
  git commit -m "docs(tech-notes): 更新<模块名>技术复盘"
  git push origin work
  ```
- **在 `home` 分支按子目录精准拉取更新**（避免覆盖 `home` 端独立维护的实验与原理笔记）：
  ```bash
  git fetch origin
  git checkout origin/work -- tech-notes/架构与模块复盘
  git add tech-notes
  git commit -m "docs(tech-notes): 同步架构与模块复盘笔记"
  git push origin home
  ```
- **反向同步模板或文档到 `work` 分支（按需）**：
  ```bash
  git fetch origin
  git checkout origin/home -- tech-notes/模块技术复盘模板.md
  ```

> [!TIP]
> **减少冲突的目录写入分工建议**：
> - `work` 分支侧重更新：`tech-notes/架构与模块复盘/`
> - `home` 分支侧重更新：`tech-notes/FreeRTOS学习与实验/`、`tech-notes/核心原理与深度问答/` 以及模板维护。

---

## 四、技术写作与精炼规范

为保证笔记长期具备高参考价值与跨平台复用性，所有入库文档遵循以下工程写作约定：

1. **聚焦原理与架构**：重点沉淀系统拓扑、外设联动机理（Timer / PWM / ADC / DMA / NVIC）、状态机迁移逻辑与控制算法设计思路。
2. **精炼表达，避免源码堆砌**：使用 Mermaid 状态机图/时序图与抽象伪代码说明核心控制流，不堆砌大段业务工程源码，保持笔记精炼可复用。
3. **重视量化指标与实测证据**：尽量记录控制周期、ISR 最坏执行时间（WCET）、波形抖动范围、稳态误差、故障关断时间等关键工程参数，以及示波器/逻辑分析仪抓取的定位过程。
4. **统一通用技术术语**：采用标准硬件与嵌入式术语（如主控 MCU、功率级、工业现场总线、执行机构等）描述模块职责，便于不同硬件平台间的经验迁移与横向对照。
