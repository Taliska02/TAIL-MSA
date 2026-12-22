#!/bin/bash
LOG=/root/autodl-tmp/mmsa_univ/run_univ.sh.log
FLAG=/root/autodl-tmp/mmsa_univ/watcher.flag
while true; do
  if grep -qa SEEDS_DONE_AL $LOG 2>/dev/null; then
    echo WATCHER_DONE > $FLAG
    break
  fi
  if ! pgrep -f "python univ_al[l].py" > /dev/null; then
    echo WATCHER_PROC_GONE > $FLAG
    break
  fi
  sleep 300
done
