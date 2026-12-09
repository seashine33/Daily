# FreeRTOS 学习与实验

本目录用于系统化沉淀 **FreeRTOS 内核机制笔记、源码剖析与板级实验验证记录**，夯实嵌入式实时操作系统底层功底并支撑面试深挖。

## 核心学习主线（建议按专题逐篇沉淀）
- [ ] **任务与调度器**：TCB 结构、就绪列表、时间片轮转、PendSV 上下文切换汇编流程、Idle 任务与钩子函数
- [ ] **中断管理与 `FromISR` 边界**：ARM Cortex-M NVIC 优先级分组、`BASEPRI` 屏蔽机制、`configMAX_SYSCALL_INTERRUPT_PRIORITY` 配置原则、`portYIELD_FROM_ISR` 延迟切换
- [ ] **同步、互斥与通信**：队列（深拷贝机制）、二值/计数信号量、互斥量与优先级继承（Priority Inheritance）、事件组、轻量级任务通知（Task Notification）
- [ ] **内存管理与稳定性诊断**：`heap_1` ~ `heap_5` 选型（重点 `heap_4` 合并算法）、栈高水位线（`uxTaskGetStackHighWaterMark`）、栈溢出检测钩子、`configASSERT` 实践
- [ ] **与裸机/硬实时控制结合**：超高频控制中断放在内核管理优先级之外的工程实践与跨边界数据交互

## 单篇实验笔记推荐骨架
每篇实验建议按以下 4 步记录，确保「看得懂、讲得出、有证据」：
1. **实验目标与核心问题**（例如：验证优先级反转现象与互斥量优先级继承效果）
2. **硬件/工程配置**（MCU 平台、FreeRTOS 版本、关键 `FreeRTOSConfig.h` 宏配置）
3. **实验现象与抓包/日志验证**（串口时间戳、逻辑分析仪 GPIO 翻转波形或 Trace 截图）
4. **内核源码结论与面试一句话总结**

返回总索引：[`../README.md`](../README.md)
