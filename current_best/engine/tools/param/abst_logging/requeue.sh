#!/bin/bash
# After a crash or a cancelled allocation: put the tasks that were claimed but neither done nor failed back in the queue. Only run it when
# no worker is running (a claimed task with a live worker looks the same).
ROOT=${1:-/scratch/yashm.iitp/full_v/abst}
for c in "$ROOT"/claimed/*; do n=$(basename "$c"); [ -d "$c" ] && [ ! -e "$ROOT/done/$n" ] && [ ! -e "$ROOT/failed/$n" ] && rmdir "$c" && echo "requeued $n"; done
