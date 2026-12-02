#!/bin/sh
# Master profile on the Orin NX: run_set.sh with the profiling arm, under Nsight Systems when an nsys binary exists in the image, on the
# board's mounts or in /data/nsys (an optional data mount with an unpacked Jetson nsys); otherwise plain (the arm's pipe_profile timers and
# torch.profiler traces still run). Writes /out/nsys_probe.txt (what was found) and, with nsys, /out/pipe_nsys.nsys-rep.
#   sh profile_run.sh [arm] [n frames]
ARM=${1:-endterm_abst_fast_v2_pp}; N=${2:-8}
E=/code/current_best/engine
NSYS=$(command -v nsys 2>/dev/null)
[ -z "$NSYS" ] && for c in /data/nsys/bin/nsys /data/nsys/target-linux-tegra-armv8/nsys /opt/nvidia/nsight-systems*/bin/nsys /opt/nvidia/nsight-systems*/target-linux-tegra-armv8/nsys /usr/local/cuda*/bin/nsys /usr/local/cuda*/nsight-systems*/bin/nsys; do [ -x "$c" ] && NSYS=$c && break; done
{ echo "nsys: ${NSYS:-none}"; find /opt /usr/local /usr/bin /data -maxdepth 6 -name 'nsys*' 2>/dev/null | head -20; ls /usr/local/cuda*/extras/CUPTI/lib64 2>/dev/null | head -3; } > /out/nsys_probe.txt 2>&1
cat /out/nsys_probe.txt
if [ -n "$NSYS" ]; then
  "$NSYS" profile -t cuda,nvtx,osrt -s none --cpuctxsw=none -o /out/pipe_nsys --force-overwrite true sh $E/tools/orin/run_set.sh "$ARM" "$N" \
    || { echo "nsys run failed: rerunning without nsys"; sh $E/tools/orin/run_set.sh "$ARM" "$N"; }
else
  sh $E/tools/orin/run_set.sh "$ARM" "$N"
fi
