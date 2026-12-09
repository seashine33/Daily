void Button_IRQHandler(void)
{
    BaseType_t higher_priority_task_woken = pdFALSE;

    clear_button_irq_flag();
    /* ① 向 B 发通知，并更新标志位 */
    vTaskNotifyGiveFromISR(task_b, &higher_priority_task_woken);
    /* ② 根据标志位请求任务切换 */
    portYIELD_FROM_ISR(higher_priority_task_woken);
}

void TaskB(void *arg)
{
    (void)arg;

    for (;;) {
        if (ulTaskNotifyTake(pdFALSE, portMAX_DELAY)) {
            process_button_event();
        }
    }
}
