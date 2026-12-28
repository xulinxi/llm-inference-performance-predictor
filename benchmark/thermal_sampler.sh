#!/bin/sh
# Records the thermal pressure level that macOS reports, every two seconds, for as long as
# benchmark/collect.py is running.  Start it in a second terminal next to the benchmark:
#
#     benchmark/thermal_sampler.sh data/raw/thermal_pressure.csv
#
# Levels (libkern/OSThermalNotification.h): 0 nominal, 1 moderate, 2 heavy, 3 trapping, 4 sleeping.
# The file is diagnostic only: the notebook uses it to check whether the measurements depend on the
# level; it is never a model input.
out="${1:-data/raw/thermal_pressure.csv}"
[ -e "$out" ] || echo "timestamp,thermal_pressure_level" > "$out"
while pgrep -f "benchmark/collect.py" > /dev/null; do
    printf '%s,%s\n' "$(date +%s)" "$(notifyutil -g com.apple.system.thermalpressurelevel | awk '{print $2}')" >> "$out"
    sleep 2
done
