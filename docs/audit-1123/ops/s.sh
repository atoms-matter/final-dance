#!/bin/bash
# Cluster command helper. On an ssh connection failure (exit 255) retry through the user's alias `ssh yrudra`, up to 3 times.
in=$(mktemp); [ -t 0 ] || cat > "$in" 2>/dev/null || true
for i in 1 2 3 4; do
  if [ $i = 1 ]; then
    ssh -p 4422 -i ~/.ssh/id_ed25519_paramrudra -o IdentitiesOnly=yes -o ControlMaster=auto -o ControlPath=~/.ssh/cm-paramrudra-yashm -o ControlPersist=24h -o ServerAliveInterval=60 -o BatchMode=yes -o ConnectTimeout=15 yashm.iitp@paramrudra.iuac.res.in "$@" < "$in"
  else
    ssh -o BatchMode=yes -o ConnectTimeout=20 yrudra "$@" < "$in"
  fi
  rc=$?
  [ $rc != 255 ] && { rm -f "$in"; exit $rc; }
  sleep 15
done
rm -f "$in"; exit 255
