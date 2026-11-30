#!/usr/bin/env bash
set -euo pipefail
NS=eidf206ns
POD=${POD:-$(kubectl -n $NS get pods -o name | grep raghav-pod | head -1 | cut -d/ -f2)}
SRC=rex-cbm
DEST=/mnt/data

# stream the code as a tar over kubectl exec: no temp files, and it's tiny so it won't drop
tar czf - --exclude='__pycache__' --exclude='.git' --exclude='*.pyc' "$SRC" \
  | kubectl -n $NS exec -i "$POD" -- sh -c "rm -rf $DEST/$SRC && mkdir -p $DEST && tar xzf - -C $DEST"
echo "synced $SRC -> $POD:$DEST/$SRC"