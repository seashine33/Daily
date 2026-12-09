#include <stdio.h>

struct list_head
{
    struct list_head *next, *prev;
};

struct my_list_node
{
    int data;
    struct list_head list;
};

void main()
{
    struct my_list_node node_1;
    node_1.data = 1;
    node_1.list.next = node_1.list.prev = &node_1.list;

    struct my_list_node node_2;
    node_2.data = 2;
    node_2.list.prev = &node_1.list;//在1节点后新增2节点
    node_2.list.prev->next = &node_2.list;

}