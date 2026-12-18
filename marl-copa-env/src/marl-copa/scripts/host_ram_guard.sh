#!/usr/bin/env bash
# Host RAM guard (user, 2026-12-14): "if the RAM reaches above 50 GB kill everything, report to me".
# Runs on the HOST (not in the container), started with:  nohup setsid bash scripts/host_ram_guard.sh > /dev/null 2>&1 &
# Every 5 s: used = MemTotal - MemAvailable. Above LIMIT_GB: snapshot to the log, kill every chain and python3 process in
# the container (pkill run directly by docker exec, no shell, so the patterns cannot match the killer itself), then stop
# the container if the memory is still above the limit after 15 s. Logs "RAM GUARD TRIGGERED" and exits; nothing restarts.
# The user reboots by hand. Stop the guard: touch results/2026-12-14_ram/data/guard.stop
# Test mode: GUARD_TEST=1 LIMIT_GB=<x> logs what it would do and kills nothing.
set -u
cd "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
DIR=results/2026-12-14_ram/data   # was r_evals/ram_20261214 (results layout, user 2026-12-17)
LOG=$DIR/guard.log
STOP=$DIR/guard.stop
LIMIT_GB=${LIMIT_GB:-55}   # user 2026-12-15: 55 GiB (was 50) for 3 v4.2 trainings at once
TEST=${GUARD_TEST:-0}
C=copa_lab_rtx50
mkdir -p "$DIR"
rm -f "$STOP"
used_gb() { awk '/^MemTotal:/{t=$2} /^MemAvailable:/{a=$2} END{printf "%.1f", (t-a)/1048576}' /proc/meminfo; }
over() { awk -v u="$(used_gb)" -v l="$LIMIT_GB" 'BEGIN{exit !(u > l)}'; }
echo "guard start $(date) limit ${LIMIT_GB} GiB test=$TEST pid $$ used $(used_gb) GiB" >> "$LOG"
while true; do
  [[ -f $STOP ]] && { echo "guard stop file seen $(date)" >> "$LOG"; rm -f "$STOP"; exit 0; }
  if over; then
    u=$(used_gb)
    { echo "=== RAM above ${LIMIT_GB} GiB: used ${u} GiB $(date)"; free -g; ps -eo pid,rss,comm,args --sort=-rss | head -15 | cut -c1-160; } >> "$LOG"
    if [[ $TEST == 1 ]]; then
      echo "TEST: would run: docker exec $C pkill -KILL -f [c]hain_ ; docker exec $C pkill -KILL -x python3 ; docker stop $C" >> "$LOG"
      echo "RAM GUARD TRIGGERED (test) ${u} GiB $(date)" >> "$LOG"
      exit 0
    fi
    docker exec "$C" pkill -KILL -f "[c]hain_" 2>> "$LOG"
    docker exec "$C" pkill -KILL -f "[r]un_seeds" 2>> "$LOG"
    docker exec "$C" pkill -KILL -x python3 2>> "$LOG"
    sleep 15
    if over; then
      echo "still $(used_gb) GiB after the kill: docker stop $C" >> "$LOG"
      docker stop "$C" >> "$LOG" 2>&1
    fi
    echo "RAM GUARD TRIGGERED ${u} GiB: every training killed; now $(used_gb) GiB. Reboot the host by hand. $(date)" >> "$LOG"
    exit 0
  fi
  sleep 5
done
