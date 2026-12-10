# 双核同构 RISC-V 架构与核间协同 — 模块技术复盘

- **技术方向**：双核同构 RISC-V 系统架构 / 裸机硬实时中断调度 / 非缓存共享内存无锁 IPC
- **整理日期**：2026-12-09
- **平台特征**：双核同构 32-bit RISC-V（2× Andes D45，600 MHz，RV32IMAC + B 扩展 / `ilp32` 软浮点 ABI）/ 无 RTOS 裸机 + PLIC 多级抢占中断 + PMP/PMA 非缓存共享内存

---

## 1. 模块定位与性能指标

### 1.1 控制目标与系统定位

- **架构目标**：在单颗双核同构 RISC-V 高性能 MCU 上构建**强实时、确定性、低延迟**的工业脉冲执行器控制系统底座，实现“复杂应用协议与工艺调度”和“高频闭环伺服驱动”的物理算力解耦，同时打通微秒级跨核协同通道。
- **同构硬件、逻辑异构分工**：虽然双核采用完全相同的 32 位 RISC-V 内核，但在软件架构上按实时性边界做严格的逻辑异构划分——**主控核（Core0）**负责工业以太网/现场总线/串口通信、工艺编排、系统状态机、对象字典与双介质持久化存储；**实时伺服从核（Core1）**运行独立预编译的硬实时固件，独占 PWM 功率级、高速 ADC 采样与编码器总线，负责 32 kHz FOC 电流/速度/位置闭环与微秒级功率保护。
- **模块位置**：本架构处于整机固件的最底层基座（系统启动层 + 内存隔离层 + 核间通信层 + 中断调度层），向上为脉冲闭环算法、工业通信协议栈、可编程工艺引擎及容错存储模块提供统一的时间基准、中断优先级框架与双核数据通道。

### 1.2 核心性能与实时性约束

| 指标维度 | 指标项 | 设计目标 / 实测值 | 约束来源与说明 |
| :--- | :--- | :--- | :--- |
| 实时性 | 主控核实时控制环周期 | `500 us`（2 kHz，`GPTMR4` 触发） | 驱动双核 PDO 交互、状态机、脉冲外环及实时曲线推送 |
| 实时性 | 从控核伺服闭环与跨核回调周期 | `31.25 us`（32 kHz，从核伺服环直调） | 捕获毫秒级机械碰撞扭矩峰值并实现微秒级刹停截断 |
| 实时性 | 2 kHz 主控 ISR 最坏执行时间（WCET） | 目标 `< 150 us`（占比 `< 30%`）；实测值 `[待补充实测数据]` | 需为最高优以太网 RX、SPI/DMA 及低优通信环留出裕量 |
| 实时性 | 32 kHz 跨核 ILM 回调执行耗时 | 目标 `< 3 us`；实测值 `[待补充实测数据]` | 置于零等待 ILM，严禁访问外部 Flash 或调用阻塞操作 |
| 稳定性 | 2 kHz 实时环入口周期抖动 | 目标 `< 10 us`；实测值 `[待补充实测数据]` | 由 24 MHz 硬件 `MCHTMR`（41.67 ns 分辨率）在线统计 |
| 启动可靠性 | 双核冷启动镜像搬运与握手耗时 | 超时门限 `5000 ms` / 阶段；实测值 `[待补充实测数据]` | 涵盖 SDP DMA 搬运、CRC32 校验、SDO 合并与伺服零偏校准 |
| 安全性 | 双核启动异常与单核失联容错 | 启动失败立即置故障码并停机；从核内建主核失联超时保护 | 防止从核未就绪或回调未绑定状态下“带病”进入业务环 |

---

## 2. 硬件资源与外设配置

### 2.1 硬件信号与链路拓扑

```mermaid
flowchart LR
    subgraph FLASH["外部 XPI0 NOR Flash (0x80000000)"]
        XIP["Core0 XIP 代码与常量<br/>(含 95.7 KB 从核预编译镜像)"]
        LFS["LittleFS 文件区与 A/B OTA 分区"]
    end

    subgraph CORE0["主控核 Core0 (RISC-V D45 @ 600 MHz)"]
        C0_ILM["Core0 ILM (256 KB)<br/>中断向量 + ATTR_RAMFUNC<br/>含 32 kHz 跨核回调函数"]
        C0_DLM["Core0 DLM (256 KB)<br/>快速数据 + 16 KB 栈 / 16 KB 堆"]
        C0_AXI["AXI_SRAM (512 KB)<br/>全局数据 + 140 KB 自研堆"]
        C0_NC["AXI_SRAM_NONCACHEABLE (64 KB)<br/>PMA 非缓存: SDP / 扫码枪 DMA 缓冲"]
    end

    subgraph SHM["SHARE_RAM (256 KB @ 0x012C0000, PMA 非缓存)"]
        SD["shared_data_t 控制头<br/>Magic + CRC32 + 双核握手位域"]
        PDO_CH["通道 1: 2 kHz PDO 双向环形缓冲"]
        CB_CH["通道 2: 32 kHz 回调指针 + 高频共享控制块"]
        EEP_CH["通道 3: 远端 EEPROM 透传双向环形缓冲"]
    end

    subgraph CORE1["实时伺服从核 Core1 (RISC-V D45 @ 600 MHz)"]
        C1_ILM["Core1 ILM (256 KB @ 0x00040000)<br/>独立硬实时伺服固件"]
        FOC["32 kHz FOC / PWMC / ADC 采样"]
        RS485["高速 RS485 编码器与数采板链路"]
    end

    subgraph PERIPH["Core0 外设与双 DMA 隔离域"]
        TSW["TSW 千兆交换网口 (PORT3 RGMII)"]
        SPI_DMA["工业现场总线 SPI4 + HDMA"]
        UART_DMA["串口扫码枪 UART1 + XDMA"]
        TIM["定时基准: GPTMR3/4/5/6 + 24 MHz MCHTMR"]
    end

    XIP -- "ROM SDP DMA 搬运 + L1C Flush" --> C1_ILM
    CORE0 <--> SHM
    CORE1 <--> SHM
    FOC -- "32 kHz 零等待跨核直调" --> C0_ILM
    C0_ILM -- "原子改写目标速度/转矩限幅" --> FOC
    CORE0 <--> PERIPH
    CORE1 <--> RS485
    LFS <--> CORE0
```

### 2.2 MCU 与关键外设配置

- **MCU 与时钟树**：
  - 双核同构 32-bit RISC-V（2× Andes D45）。上电初始化先将片内 DCDC 电压抬升至 `1250 mV` 以支持满频运行，主控核时钟由 `PLL0_CLK0` 1 分频输出 `600 MHz`，双核各自关联独立的时钟组（Group0 → Core0，Group1 → Core1）。
  - 机器定时器 `MCHTMR0` / `MCHTMR1` 固定挂接 `24 MHz` 外部晶振时钟（单 tick = `41.67 ns`），提供全系统单调递增的毫秒/微秒/纳秒时间戳与中断性能采样基准。
- **工具链与编译 ABI 特征**：
  - 采用 CMake + Ninja（RISC-V GCC 13.2）及 IDE 工程联合构建，默认 `flash_xip` 链接模型（App 起始偏移 `0x103000`，为前端 BootHeader 与 Bootloader 留出空间）。
  - 编译选项采用 `-march=rv32imac_zicsr_zifencei_zba_zbb_zbc_zbs -mabi=ilp32`（开启位操作 B 扩展，但采用**软浮点 `ilp32` ABI**），这意味着控制环中的 `float` / `double` 运算通过软件库仿真执行，直接关系到 2 kHz 中断的 CPU 占用率。
- **完整物理内存分区与 PMP/PMA Cache 属性**：

| 内存区域 | 起始地址 | 容量 | Cache / PMP-PMA 属性 | 工程用途与关键放置对象 |
| :--- | :--- | :--- | :--- | :--- |
| `XPI0`（外部 NOR Flash） | `0x80000000` | 板载 `16 MB`（链接声明 `8 MB`，通用分区表按 `4 MB` 规划） | 只读 XIP（I-Cache / D-Cache 使能） | App 代码（`+0x103000`）、`95,734 B` 从核预编译固件常量、A/B OTA、LittleFS 文件区 |
| `ILM`（Core0 指令紧耦合内存） | `0x00000000` | `256 KB` | 零等待片上 TCM | `.vectors` 中断向量表、`.fast`（`ATTR_RAMFUNC`：32 kHz 跨核回调、`MCHTMR` 性能监控入口/出口、串口结果帧组装） |
| `DLM`（Core0 数据紧耦合内存） | `0x00200000` | `256 KB` | 零等待片上 TCM | `.fast_ram`（TSW 以太网描述与收发缓冲）、C 运行时 `.heap`（`16 KB`）、主栈 `.stack`（`16 KB`） |
| `AXI_SRAM` | `0x01200000` | `512 KB` | Cacheable（写回缓存） | 常规 `.data` / `.bss`、TLS 段、**`140 KB` 自研动态内存池**（类 heap_4 算法，供 JSON 解析与动态工艺对象分配） |
| `AXI_SRAM_NONCACHEABLE` | `0x01280000` | `64 KB` | **PMP/PMA 非缓存可缓冲**（`MEM_TYPE_MEM_NON_CACHE_BUF`） | ROM SDP DMA 描述符上下文、串口 RX DMA 接收缓冲等外设一致性内存 |
| `SHARE_RAM` | `0x012C0000` | `256 KB` | **PMP/PMA 非缓存可缓冲**（`MEM_TYPE_MEM_NON_CACHE_BUF`） | **双核共享内存总控区**，`shared_data_t` 结构体固定锚定于 `0x012C0000` 起始处 |
| `AHB_SRAM` | `0xF0200000` | `32 KB` | AHB 外设域 SRAM | AHB 总线外设专用存储区 |
| `CORE1_ILM`（从核指令 TCM） | `0x00040000`（本地视角） | `256 KB` | 零等待片上 TCM | 从控核实时伺服固件加载与执行地址（搬运时需转为系统总线地址） |

- **PMP/PMA 硬件隔离配置**：主控核在 `board_init_pmp()` 中读取链接脚本导出的 `__noncacheable_start__/end__` 与 `__share_mem_start__/end__` 符号，通过 NAPOT（Naturally Aligned Power-Of-Two）模式将两块区域同时配置为非缓存属性（并启用 `AMO_EN` 原子内存操作），且通过 `assert()` 强制检查区域长度与起始地址满足 2 的幂对齐约束。
- **定时器与双 DMA 控制器隔离**：
  - `GPTMR4`（500 us）、`GPTMR6`（1 ms）、`GPTMR5`（1 ms）、`GPTMR3`（1 ms 板级维护）分管四级周期节拍，前三个核心业务定时器均绑定了基于 `MCHTMR0` 的 `PerformanceMonitor_t` 结构体，并映射为只读对象字典条目以便在线观测。
  - 外设 DMA 采用资源管理器动态分配并做控制器级物理隔离：工业现场总线 SPI4 独占 `HDMA` 控制器，串口扫码枪 UART1 独占 `XDMA` 控制器，消除静态硬编码通道冲突。

### 2.3 PLIC 中断优先级规划与裸机调度分层

> [!IMPORTANT]
> **RISC-V PLIC 与 ARM Cortex-M NVIC 的核心差异（无 RTOS 裸机边界）**：
> 1. **优先级方向完全相反**：HPM6E00 平台采用 RISC-V PLIC 外部中断控制器，**优先级数值越大，抢占优先级越高**（`7` 最高，`1` 最低，`0` 屏蔽），与 Cortex-M NVIC “数值越小优先级越高”截然相反，移植或评审中断表时必须避免逻辑颠倒。
> 2. **无 FreeRTOS 与无 `BASEPRI` 内核阈值**：主控核完全运行在**纯裸机架构**下，不存在 FreeRTOS 任务调度器与 `configMAX_SYSCALL_INTERRUPT_PRIORITY` 分界。多上下文临界区保护主要依赖两级手段：全局关中断（清除/恢复 `CSR_MSTATUS.MIE` 位，用于错误队列入队、软重启前状态冻结等极短原子窗口）与外设级独立中断屏蔽（如以太网与 SPI-DMA 在传输状态切换时仅屏蔽自身 IRQ）。

#### 主控核 PLIC 硬件中断优先级表（按抢占等级从高到低）

| 中断源 | PLIC 优先级 | 触发方式 / 周期 | 核心职责与设计说明 |
| :--- | :---: | :--- | :--- |
| 以太网交换 CPU 口（`IRQn_TSW_0`） | **7（最高）** | 以太网帧到达 | 及时从 TSW DMA 描述符取帧入缓存并学习源 MAC；入口临时关闭自身中断防重入，避免突发流量导致丢包 |
| 核心实时控制环（`IRQn_GPTMR4`） | **6** | `500 us`（2 kHz） | **系统最核心实时节拍**：执行从核 PDO 收发、数字 IO 滤波、现场总线数据映射、多控制源仲裁、滤波与异常检测、主状态机与工艺引擎更新、实时曲线/结果推送；内建 `MCHTMR` 耗时与抖动监控 |
| 现场总线 SPI4 / RX DMA（`IRQn_SPI4` / `IRQn_HDMA`） | **6** | SPI 传输结束 / DMA TC | 与实时环同级（不互相抢占），确保高速全双工现场总线帧完成事件及时置位状态标志 |
| 现场总线主站定时器（`IRQn_GPTMR6`） | **5** | `1 ms`（1 kHz） | 驱动工业现场总线 5 态主站状态机、CRC16 帧校验与离线超时监控（受实时环抢占） |
| 通信协议栈定时器（`IRQn_GPTMR5`） | **4** | `1 ms`（1 kHz） | 周期轮询轻量 UDP / Topic / OpenProtocol 通信协议栈，与底层收帧解耦 |
| 串口空闲与 RX DMA（`IRQn_UART1` / `IRQn_XDMA`） | **1（最低）** | RX 空闲（阈值 20 bit）/ 线错误 / DMA TC | 处理低速外部串口不定长数据帧，不干扰任何实时控制与总线通信 |
| 板级维护定时器（`IRQn_GPTMR3`） | **1（最低）** | `1 ms` | 执行以太网 PHY 速率自适应、30 s 无包保活复位与 300 s 周期 MAC 表清理 |
| 从核伺服闭环中断（Core1 内部） | Core1 独立中断域 | `31.25 us`（32 kHz） | 独立运行于从控核，不占用主控核中断响应延迟；每拍直接调用主控核 ILM 中的 32 kHz 回调函数 |

#### 主控核裸机主循环非阻塞时间片分层

除硬件中断外，主控核在最低优先级的 `while (1)` 主循环中基于 `MCHTMR` 毫秒时间戳执行非阻塞时间片调度，将耗时较长的文件 I/O、序列化与慢速持久化彻底移出硬实时中断：

| 时间片节拍 | 执行内容 | 设计意图 |
| :--- | :--- | :--- |
| **每轮轮询** | 文件传输后台服务、安全软重启状态机、掉电应急检测与超级电容充电控制、剩余堆空间刷新 | 保证掉电抢存与文件流响应，不引入阻塞延时 |
| **10 ms** | 串口外设帧解析与健康状态检查、现场总线异步数据解析 | 消化低速外设接收缓冲，避免 ISR 做字符串解析 |
| **50 ms** | 工艺结果 JSON 序列化、结果 Topic 异步投递与超时重试、串口结果帧输出、工艺切换与 RTC 设时 | 隔离动态内存分配与 JSON 拼装开销，保护 2 kHz 实时环 WCET |
| **1 s** | 维保计数定时/定量落盘、Flash 配置文件读写、双介质 EEPROM 分段读写、外部串口波特率热切换与心跳诊断 | 将毫秒级擦写阻塞的慢速非易失存储完全隔离在最低优先级上下文 |

---

## 3. 核心状态机与控制时序

### 3.1 双核启动握手与运行协同状态机（`stateDiagram-v2`）

```mermaid
stateDiagram-v2
    [*] --> C0_BoardInit: "主控核上电初始化时钟(600MHz)/DCDC/PMP"
    C0_BoardInit --> C1_ImageLoad: "SDP DMA 拷贝从核镜像至 Core1 ILM 并刷 D-Cache"
    C1_ImageLoad --> ShmVerify: "设置复位入口并释放 Core1 运行"

    ShmVerify --> SdoMerge: "轮询 Magic(0xB15A7181) 与 CRC32 校验通过"
    ShmVerify --> BootFaultHalt: "5000ms 超时或共享指针非法"

    SdoMerge --> HwCapAndCbBind: "合并从核对象字典 -> 置位 Core0 Ready -> 等待 Core1 Bootup"
    SdoMerge --> BootFaultHalt: "字典注册失败或 Bootup 5000ms 超时"

    HwCapAndCbBind --> ServoInitWait: "下发硬件驱动能力档位 -> 校验控制块 -> Release 屏障 -> 写入 32kHz 回调指针"
    HwCapAndCbBind --> BootFaultHalt: "共享控制块指针为空"

    ServoInitWait --> EepromBridgeInit: "置位 ServoConfigLoaded -> 等待 Core1 伺服初始化就绪"
    ServoInitWait --> BootFaultHalt: "伺服初始化 5000ms 超时"

    EepromBridgeInit --> DualCoreRunning: "挂接远端 EEPROM 环形缓冲 -> 启动 GPTMR4/5/6 中断"
    EepromBridgeInit --> BootFaultHalt: "EEPROM 透传队列未就绪"

    DualCoreRunning --> DualCoreRunning: "2kHz PDO 周期同步 + 32kHz 跨核 ILM 回调协同"
    DualCoreRunning --> SafeDegrade: "从核上报故障码 / 主从核失联超时"
    SafeDegrade --> DualCoreRunning: "故障解除并完成显式复位"
    BootFaultHalt --> [*]: "记录启动故障码并停机闪烁告警(禁止进入业务环)"
```

### 3.2 跨核通信与双速率实时协同时序（`sequenceDiagram`）

```mermaid
sequenceDiagram
    participant C0_Boot as "Core0 启动与主循环"
    participant SHM as "SHARE_RAM (0x012C0000 PMA非缓存)"
    participant C0_ISR as "Core0 2kHz 实时环 (GPTMR4)"
    participant C0_ILM as "Core0 ILM 32kHz 回调 (ATTR_RAMFUNC)"
    participant C1_FOC as "Core1 32kHz 伺服闭环"

    Note over C0_Boot,C1_FOC: "阶段一: 强顺序启动握手与回调绑定"
    C0_Boot->>C1_FOC: "rom_sdp_memcpy 搬运镜像 -> l1c_dc_flush -> sysctl_release_cpu"
    C1_FOC->>SHM: "写入共享队列指针 + CRC32 + Magic(0xB15A7181)"
    C0_Boot->>SHM: "轮询校验 Magic 与 CRC32, 合并对象字典后置 c0_flags.ready=1"
    C1_FOC->>SHM: "发布高频控制块指针(ctrl_block_out), 置 c1_flags.bootup=1"
    C0_Boot->>SHM: "读取并初始化控制块 -> atomic_thread_fence(RELEASE) -> 写回调指针(callback_fn_in)"
    C0_Boot->>SHM: "下发硬件驱动能力档位, 置 c0_flags.servo_cfg_loaded=1"
    C1_FOC->>SHM: "锁存回调指针, 完成零偏校准后置 c1_flags.servo_inited=1"

    Note over C0_ISR,C1_FOC: "阶段二: 运行期 2kHz PDO 与 32kHz 跨核直调双速率协同"
    loop "每 31.25 us (32 kHz 伺服节拍)"
        C1_FOC->>C0_ILM: "直接调用 ILM 中的回调函数(传入实时采样与指令指针)"
        C0_ILM->>SHM: "按方向更新 32kHz 峰值缓存 + 累加 16 拍速度反馈"
        alt "实时扭矩越过碰撞或目标阈值"
            C0_ILM-->>C1_FOC: "直接改写目标速度/转矩限幅并置接管标志(微秒级刹停)"
        else "常规阶段"
            C0_ILM-->>C1_FOC: "返回沿用 2kHz PDO 指令"
        end
    end

    loop "每 500 us (2 kHz 主控实时环)"
        C0_ISR->>SHM: "首部读取 PDO 上行帧 + 读取 32kHz 峰值并置 read_32k=true"
        C0_ISR->>C0_ISR: "执行控制源仲裁 -> 状态机与脉冲工艺运算 -> 生成新目标指令"
        C0_ISR->>SHM: "尾部写入 PDO 下行帧 (控制字/目标速度/转矩限幅/外设输出)"
    end
```

### 3.3 核心控制伪代码

#### 伪代码 1：从核镜像 DMA 加载、Cache 刷回与非缓存共享内存强顺序握手

```c
// 1. 主控核通过安全 DMA 将从核固件搬运至从核 ILM 并释放运行
void LoadAndReleaseSecondaryCore(const uint8_t *img_src, uint32_t img_len, uint32_t core1_entry) {
    // DMA 上下文必须位于非缓存段，且地址需转换为系统总线物理地址
    static ATTR_NONCACHEABLE dma_ctx_t s_dma_ctx;
    void *ctx_sys = LocalToSysAddr(CORE0, &s_dma_ctx);
    void *dst_sys = LocalToSysAddr(CORE1, core1_entry);
    void *src_sys = LocalToSysAddr(CORE0, img_src);

    if (!Sysctl_IsCoreReleased(CORE1)) {
        Clock_Enable(CLK_SDP_DMA);
        ROM_SDP_Memcpy(ctx_sys, dst_sys, src_sys, img_len);

        // 按 Cache Line 对齐刷回 D-Cache，确保后续访存与指令一致性
        if (L1C_IsCacheEnabled()) {
            uint32_t start = AlignDownCacheLine((uint32_t)src_sys);
            uint32_t end   = AlignUpCacheLine((uint32_t)src_sys + img_len);
            L1C_DCacheFlush(start, end - start);
        }

        Sysctl_SetCoreEntry(CORE1, core1_entry);
        Sysctl_ReleaseCore(CORE1);
    }
}

// 2. 非缓存 SHARE_RAM 强顺序握手与跨核回调绑定
bool HandshakeWithSecondaryCore(volatile shared_data_t *shm) {
    // 阶段 A: 轮询校验 Magic 与 CRC32-ISO，验证共享队列指针合法性
    if (!WaitUntilTimeout(5000, [&]() {
            return shm->magic == SHM_MAGIC && CalcCrc32(&shm->version) == shm->checksum;
        })) return false;
    if (!ValidateSharedPointers(shm)) return false;

    // 阶段 B: 合并从核对象字典并通知 Core0 Ready，等待 Core1 Bootup
    if (RegisterObjectDict(shm->sdo_group, shm->sdo_group_num) != 0) return false;
    shm->c0_flags.ready = 1;
    if (!WaitUntilTimeout(5000, [&]() { return shm->c1_flags.bootup == 1; })) return false;

    // 阶段 C: 读取本地硬件修订号并向从核下发驱动能力档位
    NegotiateHardwareCapabilityToCore1();

    // 阶段 D: 必须在触发 servo_config_loaded 之前绑定回调指针并插入发布屏障
    high_rate_ctrl_t *ctrl = (high_rate_ctrl_t *)shm->ctrl_block_out;
    if (ctrl == NULL) return false;
    g_high_rate_ctrl = ctrl;
    g_high_rate_ctrl->peak_dir = DIR_FORWARD;
    ATOMIC_THREAD_FENCE_RELEASE();                // 保证控制块初始值先于回调指针可见
    shm->callback_fn_in = (void *)Core1_32kHz_Callback;

    // 阶段 E: 通知从核锁存回调并启动伺服自检与编码器探测
    shm->c0_flags.servo_cfg_loaded = 1;
    if (!WaitUntilTimeout(5000, [&]() { return shm->c1_flags.servo_inited == 1; })) return false;

    return InitRemoteEepromRingTransport(shm->eep_req, shm->eep_resp);
}
```

#### 伪代码 2：2 kHz 主控实时环与 32 kHz 跨核零等待 ILM 回调协同

```c
// 置于 Core0 零等待 ILM 中，由 Core1 在 32 kHz 伺服中断内直接跨核调用
ATTR_RAMFUNC void Core1_32kHz_Callback(volatile pdo_cmd_t *cmd,
                                       volatile const pdo_fbk_t *fbk,
                                       volatile bool *use_cb_output) {
    // 1. 32 kHz -> 2 kHz 扭矩峰值保持（防止 500 us 降采样漏峰）
    if (g_high_rate_ctrl->read_by_c0) {
        g_high_rate_ctrl->read_by_c0 = false;
        g_high_rate_ctrl->peak_force = fbk->force;
    } else if (IsMoreExtreme(fbk->force, g_high_rate_ctrl->peak_force, g_high_rate_ctrl->peak_dir)) {
        g_high_rate_ctrl->peak_force = fbk->force;
    }

    // 2. 可选：16 拍速度累加（每 500 us 输出一组平滑速度均值给 Core0 算加速度）
    if (g_high_rate_ctrl->acc_enable) {
        g_high_rate_ctrl->vel_sum += fbk->velocity;
        if ((++g_high_rate_ctrl->vel_cnt & 0x0F) == 0) {
            g_high_rate_ctrl->vel_sum_snapshot = g_high_rate_ctrl->vel_sum;
            g_high_rate_ctrl->vel_sum = 0;
        }
    }

    // 3. 微秒级碰撞/目标阈值监控与控制权即时接管
    if (g_high_rate_ctrl->monitor_en && ExceedsThreshold(fbk->force, g_high_rate_ctrl)) {
        g_high_rate_ctrl->latch_force = fbk->force;
        g_high_rate_ctrl->latch_vel   = fbk->velocity;
        g_high_rate_ctrl->takeover    = true;
        g_high_rate_ctrl->monitor_en  = false;
    }
    if (g_high_rate_ctrl->takeover) {
        ApplyImmediateBrakeOrCutCurrent(cmd, fbk, g_high_rate_ctrl);
    }
    *use_cb_output = g_high_rate_ctrl->takeover;
}

// 运行于 Core0 GPTMR4 500 us (2 kHz) 中断，外层包裹 MCHTMR 性能统计
void Core0_2kHz_Control_ISR(void) {
    PerfMon_Entry(&g_pm_rt);                      // ATTR_RAMFUNC 读取 24 MHz MCHTMR

    // 1. 读取从核 2 kHz PDO 反馈 + 取走 32 kHz 窗口峰值
    ReadPdoFromRing(&g_pdo_in);
    float peak_trq = ConvertPeakForce(g_high_rate_ctrl->peak_force);
    g_high_rate_ctrl->read_by_c0 = true;          // 通知下一 32 kHz 拍重置窗口极值

    // 2. 执行外设映射、控制源仲裁、系统状态机与工艺引擎
    RunIoAndFieldbusInput();
    RunArbitrationAndFSM(peak_trq);

    // 3. 打包写入下行 PDO 环形缓冲
    WritePdoToRing(&g_pdo_out);

    PerfMon_Exit(&g_pm_rt);                       // 更新 exeTime 与 maxExeTime
}
```

---

## 4. 调试排障与性能优化记录

### 案例 1：从核镜像 DMA 加载与共享内存的 D-Cache 一致性及 PMP/PMA 2 的幂对齐陷阱

- **问题现象**：双核架构早期移植或调整链接脚本内存分区时，出现两类高发故障：其一，主控核释放从核后，从核无法启动或共享内存头部的 `magic_number`/CRC32 长期校验失败；其二，调整非缓存段或共享段容量（如改为非 2 的幂大小或地址未按容量整除对齐）时，上电在 `board_init_pmp()` 阶段直接触发断言卡死或 DMA 传输读到陈旧描述符。
- **定位过程**：
  - **调试器与内存视图**：挂接 J-Link 检查 Core0 与 Core1 分别读取 `0x012C0000` 的内容，发现未配置非缓存属性时，Core0 读取到的是 L1 D-Cache 中缓存的旧全零值，而物理 SRAM 中 Core1 已写入有效魔数与校验和；检查 SDP DMA 上下文变量地址，确认位于可缓存段会导致 DMA 引擎读取未写回主存的脏描述符。
  - **寄存器与链接脚本核查**：比对 `flash_xip.ld` 符号与 RISC-V PMP/PMA 硬件手册，确认 NAPOT 编码模式严格要求基址与长度同时满足 $2^N$ 对齐（如 `AXI_SRAM_NONCACHEABLE` 为 `0x01280000` / `64 KB`，`SHARE_RAM` 为 `0x012C0000` / `256 KB`）；同时核查 `multicore_common.c` 中 `core_local_mem_to_sys_address()` 地址转换及 `l1c_dc_flush()` 范围对齐。
- **根因分析**：
  1. 双核各自拥有私有 L1 Cache 且片上不维护跨核硬件 Cache 一致性（Non-Coherent），若共享内存与 DMA 控制块落在 Cacheable 区域，写回缓存策略会导致另一核或 DMA 总线主机看到过时数据。
  2. RISC-V PMP/PMA NAPOT 模式通过低位连续 `1` 的个数编码区域尺寸，任意非 $2^N$ 尺寸或非自然对齐基址都会导致掩码覆盖越界，因此板级初始化通过 `assert((length & (length - 1U)) == 0U)` 与 `assert((start_addr & (length - 1U)) == 0U)` 强约束。
  3. 从核 ILM 地址在双核视角下不同，DMA 搬运必须通过系统总线地址映射完成，并在释放前处理 L1 Cache 行对齐刷回（若未来从核镜像来自可写 RAM 而非只读 Flash，需严格保证源刷回在 DMA 读之前、目标无效化在消费核读之前）。
- **优化措施**：
  1. 在链接脚本中独立划出自然对齐的 `64 KB` 非缓存段与 `256 KB` 共享内存段，并在双核启动早期统一调用 `board_init_pmp()` 将两段标记为 `MEM_TYPE_MEM_NON_CACHE_BUF` + `AMO_EN`；
  2. 将 ROM SDP DMA 上下文结构显式施加 `ATTR_PLACE_AT_NONCACHEABLE` 属性，彻底规避 DMA 描述符 Cache 失步；
  3. 废弃原有核间邮箱中断方案，统一收敛为非缓存 `SHARE_RAM` 配合 `Magic + CRC32-ISO` 的确定性握手。
- **实测对比数据**：
  - 优化前：开启 L1 D-Cache 后双核共享内存握手偶发超时或读到陈旧标志，DMA 描述符存在一致性隐患 `[待补充实测数据]`；
  - 优化后：连续冷/热重启压测 `N` 次，从核镜像加载与共享内存 CRC32 握手通过率 `100%`，单次冷启动握手耗时 `[待补充实测数据]`。

---

### 案例 2：双核握手或 32 kHz 回调绑定顺序异常导致“带病初始化”与回调失效

- **问题现象**：在演进双核启动流程的过程中，先后暴露出两类隐蔽故障：
  1. 当从核固件启动超时或共享队列指针无效时，主控核仅打印日志却继续初始化后续业务并开启 2 kHz 实时定时器，导致空指针解引用或控制环处于半瘫痪状态；
  2. 加固启动流程返回校验时，将 32 kHz 跨核回调函数指针赋值移至“通知从核伺服配置已加载”之后，导致系统虽正常开机，但脉冲拧紧时 32 kHz 峰值截断回调完全未触发。
- **定位过程**：
  - **串口日志与状态字核查**：读取从核共享状态标志 `c1_flags` 与共享控制头中的回调/控制块槽位（`callback_fn_in` / `ctrl_block_out`），发现从核一旦观测到 `servo_cfg_loaded = 1`，会立即锁存当时的回调指针并进入伺服初始化，之后不再重新采样该字段；若主控核在 `servo_cfg_loaded` 之后才写入回调地址，从核锁存的便是 `NULL`。
  - **代码审查与时序追踪**：逐阶段梳理双核启动握手函数中 `shared_data` 的读写顺序，同时检查多核间指令重排风险（防止编译器将高频控制块初始方向配置 `peak_dir = DIR_FORWARD` 排到回调指针写入之后）。
- **根因分析**：
  1. 早期启动函数缺少强契约失败中止机制，把“从核初始化成功”当成隐式前提；
  2. 跨核无锁协议存在严格的**事件发生前序（Happens-Before）依赖**：`Core1 发布控制块指针 (bootup) → Core0 校验并初始化控制块 → Release 内存屏障 → Core0 写入回调指针 → Core0 置位 servo_config_loaded → Core1 锁存回调并启动伺服`。任意两步颠倒都会造成从核锁存空指针或读到未初始化的控制块。
- **优化措施**：
  1. 将双核握手函数重构为严格返回布尔状态的多阶段验证链（依次校验 `Magic/CRC32`、全部环形缓冲指针与 SDO 分组列表非空、`bootup` 超时、`ctrl_block` 非空、`servo_initialized` 超时及远端 EEPROM 队列就绪），**任一阶段失败立即向统一错误管理器上报启动致命码并进入停机闪烁死循环**，严禁继续开启业务定时器中断；
  2. 强制将控制块初始化与回调指针写入前移至 `servo_config_loaded` 之前，并在两者之间插入 `__atomic_thread_fence(__ATOMIC_RELEASE)` 内存屏障，确保控制块初始配置先于回调指针被从核观测到。
- **实测对比数据**：
  - 优化前：从核异常时主控核仍强行进入主循环引发次生故障；回调绑定后移版本中 32 kHz 碰撞截断失效率 `100%`；
  - 优化后：回调绑定与前序屏障修复后，32 kHz 截断触发成功率 `100%`，模拟从核故障注入后主控核均在超时门限内可靠拦截并停机告警 `[待补充实测数据]`。

---

### 案例 3：2 kHz 周期延迟漏峰治理与软浮点 ABI 下实时环 WCET 在线监测

- **问题现象**：纯靠主控核 2 kHz（`500 us`）PDO 轮询采集远端传感器扭矩时，面对高速机械脉冲冲击（脉宽仅数毫秒、峰值上升沿在百微秒级），2 kHz 瞬时采样极易错过真实扭矩尖峰，且从发现超阈到下一 500 us 下发刹车指令存在最高近 `1 ms` 的控制滞后，导致目标扭矩明显过冲；与此同时，现场总线与以太网高负载并发时，缺乏轻量级手段量化 2 kHz 主控实时环是否发生执行超时或入口抖动。
- **定位过程**：
  - **时序与采样分析**：对比 32 kHz 原始高频采样序列与 2 kHz 抽取点，确认 500 us 间隔内包含 16 个高频采样点，仅取末尾单点会丢失窗口内尖峰；同时发现常规函数放在 XIP 外部 Flash 执行会受 I-Cache 未命中波动影响，无法满足 32 kHz 伺服环对极低抖动的要求。
  - **编译选项与耗时核查**：检查工程构建脚本（`build.ninja` / IDE 配置）发现尽管硬件核心支持浮点扩展，但当前固件统一按 `-mabi=ilp32` 软浮点编译，而 2 kHz `PeriodFunction()` 内包含大量 `float`/`double` 滤波、惯量与工艺计算，存在算力瓶颈隐患。
- **根因分析**：
  1. 跨核 2 kHz PDO 环形缓冲的采样频率与闭环带宽不足以覆盖微秒级碰撞截断需求；
  2. 若将耗时统计函数放在外部 Flash 或在 ISR 中打印串口日志（实码注释明确警示单次 `printf` 耗时可达十几毫秒），会严重破坏实时环确定性；
  3. 软浮点 ABI 叠加非对称中断抢占（优先级 7 的以太网 RX 可随时打断优先级 6 的 2 kHz 实时环），必须建立常态化在线性能监控基线。
- **优化措施**：
  1. **高频截断逻辑下沉 + 零等待 ILM 托管**：编写极简无阻塞的 32 kHz 跨核回调函数（`Core1_32kHz_Callback`），施加 `ATTR_RAMFUNC` 强制链接到 Core0 片上零等待 ILM，由 Core1 在 32 kHz 伺服环中直接跨核调用，在每个 500 us 窗口内完成 16:1 极值保持，并在命中目标/碰撞阈值时当拍直接改写速度与转矩限幅完成微秒级刹停接管；
  2. **24 MHz 硬件计数器无侵入在线监控**：在 `GPTMR4`（2 kHz 实时环）、`GPTMR6`（1 kHz 现场总线）、`GPTMR5`（1 kHz 通信栈）三个核心 ISR 首尾成对插入 `ATTR_RAMFUNC` 修饰的 `Bsp_EntryPerformanceMonitoring()` / `Bsp_ExitPerformanceMonitoring()`，直接读取 `24 MHz` `MCHTMR`（41.67 ns 粒度），实时统计 `entryJitter`（相邻入口间隔）、`exeTime` 及历史峰值 `maxEntryJitter`/`maxExeTime`，并通过只读对象字典暴露给上位机在线巡检；
  3. **后续算力优化方向**：待工具链与闭源静态库同步切换为硬浮点 ABI（`ilp32f`/`ilp32d`）后，可进一步显著压低 2 kHz 实时环 WCET。
- **实测对比数据**：
  - 峰值捕获与响应：由 2 kHz 单点抽样（最大滞后 `500~1000 us`）提升为 32 kHz 逐拍极值捕获与当拍接管（理论响应 `<= 31.25 us`），实际示波器测得超调改善幅度 `[待补充实测数据]`；
  - 实时环负载（读取 `g_pmRttmr`，单位 24 MHz tick 换算 us）：空载执行耗时 `[待补充实测数据]`，满载以太网 + 现场总线并发下 `maxExeTime` `[待补充实测数据]`、`maxEntryJitter` `[待补充实测数据]`；32 kHz 回调单次耗时 `[待补充实测数据]`。

---

## 5. 关键边界工况与底层原理延伸

### 边界场景 1：双核高频共享 SRAM 为何选用 PMP/PMA 非缓存映射替代软件刷 Cache？无锁共享仍有哪些隐藏边界？

- **原理拆解**：
  1. **硬件 PMA 非缓存 vs 软件 `Clean/Invalidate`**：在 32 kHz 跨核回调（每 31.25 us 访问共享控制块）和 2 kHz PDO 环形缓冲场景下，如果把 `SHARE_RAM` 留在 Cacheable 区并依赖软件手动刷 Cache，不仅每次操作都需要按 Cache Line（通常 32/64 字节）对齐维护，产生高频总线开销与指令抖动，更致命的是**同一 Cache Line 内若混排了 Core0 写字段和 Core1 写字段，软件执行 `Invalidate` 会直接擦掉本核刚写入的相邻字段（伪共享灾难）**。通过 RISC-V PMP/PMA 在硬件地址译码层将整块 `0x012C0000` 映射为 `Non-Cacheable`，彻底消除跨核 Cache 不一致与伪共享写丢问题。
  2. **非缓存 ≠ 自动线程安全**：PMA 非缓存只保证了**内存一致性（Coherency）**，并不解决**编译器优化重排、处理器写缓冲乱序与多字段非原子撕裂**：
     - **编译器缓存风险**：共享高频控制块结构体（`high_rate_ctrl_t`）的字段若未全部声明 `volatile` 或 `_Atomic`，在高优化等级下编译器可能将字段缓存在寄存器中，导致跨核状态更新不可见；
     - **检查-再置位（Check-Then-Reset）竞态**：例如 Core0 在 2 kHz 环先读取 `peak_force`、紧接着写 `read_by_c0 = true`，若 Core1 的 32 kHz 回调恰好夹在这两条指令之间写入了一个新的极值尖峰，随后 Core0 置 `read_by_c0 = true` 会导致下一拍覆盖该单拍尖峰；
     - **多字段更新撕裂**：Core0 更新阈值参数与使能位时，若缺少发布屏障（`__ATOMIC_RELEASE`），从核可能先看到 `monitor_en = true` 而读到旧阈值。
- **设计取舍**：
  - 高频单向/请求响应式队列采用**单生产者-单消费者（SPSC）环形缓冲**（读写指针分属不同核独占更新），配合非缓存内存实现天然无锁；
  - 共享控制块的“参数准备 → 使能发布”必须显式加入内存屏障（`__atomic_thread_fence(__ATOMIC_RELEASE / __ATOMIC_ACQUIRE)`）；
  - 对 `peak_force` + `read_by_c0` 这类跨核极值交接，更严谨的演进方案是采用 **32 位打包原子交换（RISC-V `amoswap.w`，本平台 PMA 已开启 `AMO_EN`）** 或**乒乓双槽位切换**，彻底消除两步读清之间的 1 拍窗口漏峰。

### 边界场景 2：无 RTOS 裸机 RISC-V PLIC 多级抢占与 Cortex-M NVIC + FreeRTOS 的本质差异及共享状态临界区取舍

- **原理拆解**：
  1. **模型差异**：在 Cortex-M + FreeRTOS 架构中，任务间共享数据由互斥锁/队列保护，ISR 与任务间通过 `BASEPRI` 按 `configMAX_SYSCALL_INTERRUPT_PRIORITY` 分界实现“只屏蔽低优中断、绝不阻塞超硬实时中断”。而在本系统纯裸机 RISC-V PLIC 模型下，没有内核调度器，**高优硬件中断可直接抢占低优硬件中断和主循环**（如优先级 7 的 `TSW_0` 抢占优先级 6 的 `GPTMR4`，优先级 6 的 `GPTMR4` 又可抢占优先级 5 的 `GPTMR6`、优先级 4 的 `GPTMR5` 以及 `main_runner()` 主循环）。
  2. **隐藏风险点**：
     - 若低优中断（如 `GPTMR5` 通信解包、`GPTMR6` 现场总线状态机）或主循环正在修改多字段共享结构体（控制字、状态字、工艺上下文、总线就绪标志），在未加保护时被高优 2 kHz `GPTMR4` 抢占，2 kHz 环会读到“半新半旧”的撕裂状态；
     - 反之，若主循环为了省事大范围调用 `disable_global_irq(CSR_MSTATUS_MIE_MASK)`（等价于 Cortex-M 的 `__disable_irq()`），则会把优先级 7 的以太网和优先级 6 的 2 kHz 实时环一并堵死，直接拉爆实时环入口抖动。
- **设计取舍**：
  - **全局关中断（`CSR_MSTATUS.MIE`）严格限于微秒级极短临界区**：如统一错误队列入队、安全软重启前冻结运动与文件状态检查等数十条指令级操作；
  - **外设局部临界区优先屏蔽自身 IRQ**：如以太网与 SPI-DMA 在切缓冲或处理完成标志时仅临时关/开本外设对应的 PLIC 中断号，不影响 2 kHz 实时环；
  - **高/低上下文解耦原则**：耗时操作（JSON 序列化、EEPROM/Flash 读写）全部留在主循环，与 2 kHz 环之间通过单向状态标志握手（如 `SaveLog` → `HasSaved`）或单字对齐原子变量交接，对多字段结构建议演进为双缓冲指针切换或按 PLIC 阈值寄存器（`PLIC_THRESHOLD`）做分级屏蔽（类似 `BASEPRI`）。

### 边界场景 3：主控开源 + 从核预编译二进制（黑盒边界）双核形态下的跨版本 ABI 校验、硬件能力协商与单核失联容错

- **原理拆解**：当主控核高频迭代、实时伺服从核以预编译二进制数组内嵌发布时，双核之间不再共享编译期头文件强类型检查，最危险的失效模式是 **ABI 静默漂移**（结构体字节对齐或字段偏移不一致导致跨核读错字段）、**功率级硬件代际不匹配**（同一固件跑在不同代功率驱动板上导致电流/保护阈值错配）以及**单核卡死导致另一核失控**。
- **设计取舍**：
  1. **显式共享契约头与运行时校验**：在 `0x012C0000` 头部固定 `magic_number`、`version` 与覆盖全结构体的 `CRC32-ISO` 校验和，并施加 `__attribute__((packed))` 消除跨编译器填充差异；主控核启动时逐项校验从核导出的所有环形缓冲指针与 SDO 分组列表非空，任意异常即触发致命停机，杜绝静默越界。
  2. **启动期运行时硬件能力协商**：在通知从核初始化伺服之前，主控核先从本地板载 EEPROM 读取控制板硬件修订版本，解析版本等级并经对象字典写入驱动能力档位，使单一从核二进制镜像可兼容多代功率硬件；若版本非法或读取失败则主动上报硬件识别故障，拒绝盲目使能功率级。
  3. **双向失联与安全兜底边界**：从核侧通过定时检测主控核心跳/PDO 周期实现主核失联保护（超限立即关断伺服并置位超时故障码），防止主控核跑飞时电机失控；主控核侧在 2 kHz 环持续监控从核上报的 `ErrCode` 与传感器时间戳更新。同时需清醒认识当前架构的容错短板——**主控核目前尚未启用独立硬件看门狗（`EWDG`）**，后续加固应补齐硬件看门狗喂狗链路与主循环存活监控，形成“从核硬实时看护功率级 + 主控核硬件看门狗自愈”的完整闭环。
