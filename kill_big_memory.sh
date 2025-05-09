#!/bin/bash

# ps aux 列出所有进程，第6列是 RSS（单位 KB），筛选出 RSS>20971520 的进程，取出 PID 并杀掉
while sleep 1; do
  ps aux \
    | tail -n +2 \
    | awk '$6 > 5242880 { print $2 }' \
    | xargs -n1 kill -9
done