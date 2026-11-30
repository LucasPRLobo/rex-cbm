#!/usr/bin/env bash
export XAI_ROOT=/mnt/data/XAI
export PYTHONPATH=/mnt/data/pylibs:${PYTHONPATH:-}
cd /mnt/data/rex-cbm
exec python -m experiment "$@"