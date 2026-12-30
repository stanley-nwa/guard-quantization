# Rented containers often show the host's full CPU count. Use the share this container really has.
if [ -z "${THREADS:-}" ]; then
  if [ -r /sys/fs/cgroup/cpu.max ] && read -r q p < /sys/fs/cgroup/cpu.max && [ "$q" != max ]; then
    THREADS=$(( q / p > 0 ? q / p : 1 ))
  else
    THREADS=$(nproc 2>/dev/null || sysctl -n hw.perflevel0.physicalcpu)
  fi
fi
export THREADS
