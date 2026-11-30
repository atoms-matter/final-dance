#!/bin/bash
# Put every failed task back in the queue (after fixing what made them fail). Run it when no worker is running.
ROOT=${1:-/scratch/yashm.iitp/full_v/abst}
for c in "$ROOT"/failed/* "$ROOT"/claimed/*; do n=$(basename "$c"); [ -d "$c" ] && [ ! -e "$ROOT/done/$n" ] && rmdir "$c" && echo "requeued $n"; done
