chmod +x sync.sh rex-cbm/run.sh
./sync.sh
kubectl -n eidf206ns exec raghav-pod-g9m62 -- sh -c \
  'setsid nohup bash /mnt/data/rex-cbm/run.sh --n-inactive 0 --out-dir /mnt/data/results_active > /mnt/data/run.log 2>&1 &'
kubectl -n eidf206ns exec raghav-pod-g9m62 -- tail -5 /mnt/data/run.log