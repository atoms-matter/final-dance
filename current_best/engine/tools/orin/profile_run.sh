#!/bin/sh
# Profiled run on the Orin NX: run_set.sh under Nsight Systems when an nsys binary exists (image, board mounts, or /data/nsys = an unpacked Jetson
# nsys data mount); otherwise plain. With NSYS_RANGE=1 nsys records only between cudaProfilerStart / Stop, which nadirx/pipe_profile.py calls at the
# edges of PROFILE_FRAMES (window mode), so a full scored run can carry a short profiled window. Writes /out/nsys_probe.txt and, with nsys,
# /out/pipe_nsys.nsys-rep.
#   NSYS_RANGE=1 sh profile_run.sh ARM [n frames] [budget s]
ARM=${1:-endterm_fastest_prof}; shift
E=/code/current_best/engine
NSYS=$(command -v nsys 2>/dev/null)
[ -z "$NSYS" ] && for c in /data/nsys/bin/nsys /data/nsys/target-linux-tegra-armv8/nsys /opt/nvidia/nsight-systems*/bin/nsys /opt/nvidia/nsight-systems*/target-linux-tegra-armv8/nsys /usr/local/cuda*/bin/nsys; do [ -x "$c" ] && NSYS=$c && break; done
{ echo "nsys: ${NSYS:-none}"; [ -n "$NSYS" ] && "$NSYS" --version 2>&1 | head -2; find /opt /usr/local /usr/bin /data -maxdepth 6 -name 'nsys*' 2>/dev/null | head -10; } > /out/nsys_probe.txt 2>&1
cat /out/nsys_probe.txt
RANGE=""; [ "${NSYS_RANGE:-0}" = 1 ] && RANGE="--capture-range=cudaProfilerApi --capture-range-end=stop"
if [ -n "$NSYS" ]; then
  "$NSYS" profile -t cuda,nvtx,osrt -s none --cpuctxsw=none $RANGE -o /out/pipe_nsys --force-overwrite true sh $E/tools/orin/run_set.sh "$ARM" "$@" \
    || { echo "nsys run failed: rerunning without nsys"; sh $E/tools/orin/run_set.sh "$ARM" "$@"; }
else
  sh $E/tools/orin/run_set.sh "$ARM" "$@"
fi
