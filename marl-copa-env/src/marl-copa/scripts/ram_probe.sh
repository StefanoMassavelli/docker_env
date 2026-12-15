#!/usr/bin/env bash
# RAM / speed probe of ONE training (host side; user 2026-12-14 after the RAM incident).
#   bash scripts/ram_probe.sh PKG CONFIG SECONDS NAME
# Starts PKG.train in the container (detached, its PID kept), samples the HOST used memory (MemTotal - MemAvailable)
# and the training step every 30 s, then stops the training by PID and its children. The projection to a full replay
# buffer (~400k env steps) is printed at the end: "PROBE <NAME> base <GB> slope <GB per 100k steps> full <GB>".
set -u
cd "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
PKG=$1 CFG=$2 DUR=$3 NAME=$4
C=copa_lab_rtx50
OUT=r_evals/ram_20261214/probe_$NAME
LOG=$OUT.log
used() { awk '/^MemTotal:/{t=$2} /^MemAvailable:/{a=$2} END{printf "%.2f", (t-a)/1048576}' /proc/meminfo; }
step() { grep -ao "step *[0-9]*" "$LOG" 2> /dev/null | tail -1 | grep -o "[0-9]*$"; }
docker exec "$C" rm -rf "/root/marl-copa/$OUT"
base=$(used)
docker exec -d "$C" bash -c "cd /root/marl-copa && exec python3 -B -u -m $PKG.train --config $CFG --method dycon --seed 1 --tag probe --output $OUT > $LOG 2>&1"
sleep 5
PID=$(docker exec "$C" pgrep -f -o "[m] $PKG.train --config $CFG --method dycon --seed 1 --tag probe")
echo "probe $NAME pid $PID base ${base} GB $(date)" > "$OUT.txt"
for ((t=30; t<=DUR; t+=30)); do
  sleep 30
  echo "t=${t}s used $(used) GB step $(step)" >> "$OUT.txt"
  awk -v u="$(used)" 'BEGIN{exit !(u > 45)}' && { echo "probe stop: used above 45 GB" >> "$OUT.txt"; break; }
done
docker exec "$C" kill -INT "$PID" 2> /dev/null; sleep 8
docker exec "$C" pkill -KILL -P "$PID" 2> /dev/null; docker exec "$C" kill -KILL "$PID" 2> /dev/null
sleep 3
# linear fit of used memory against steps over the samples with step > 20k (after start-up)
awk -v b="$base" -v n="$NAME" '/^t=/{u=$3; s=$6; if (s+0 > 20000) {N++; X+=s; Y+=u; XX+=s*s; XY+=s*u}}
  END{ if (N < 2) {print "PROBE " n " too few samples"; exit}
       sl=(N*XY-X*Y)/(N*XX-X*X); ic=(Y-sl*X)/N;
       printf "PROBE %s base %.1f GB start %.1f GB slope %.2f GB per 100k steps full(400k) %.1f GB per training\n",
              n, b, ic-b, sl*1e5, ic-b+sl*4e5 }' "$OUT.txt" | tee -a "$OUT.txt"
docker exec "$C" rm -rf "/root/marl-copa/$OUT"
