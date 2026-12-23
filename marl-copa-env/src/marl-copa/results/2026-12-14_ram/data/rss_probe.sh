#!/bin/bash
# Run v4.2-latent (ex v6) and v4.2 (ex v6x, K=6 at the time) trainings side by side for DUR seconds; print the summed RSS (GB) of each process tree every 30 s.
cd /root/marl-copa
DUR=${1:-600}
OUT=r_evals/ram_20261214
rm -rf $OUT/tmp_v42_latent $OUT/tmp_v42
python3 -B -u -m dycon42.train --config dycon42/config/v42_latent.yaml --method dycon --seed 1 --tag probe --output $OUT/tmp_v42_latent > $OUT/probe_v42_latent.log 2>&1 &
P6=$!
python3 -B -u -m dycon42.train --config dycon42/config/v42.yaml --method dycon --seed 1 --tag probe --output $OUT/tmp_v42 > $OUT/probe_v42.log 2>&1 &
P6X=$!
tree_rss() { local p=$1; local kids=$(pgrep -P $p); local s=$(ps -o rss= -p $p 2>/dev/null || echo 0); for k in $kids; do s=$((s + $(tree_rss $k))); done; echo $s; }
for ((t=0; t<=DUR; t+=30)); do
  s6=$(grep -ao "step *[0-9]*" $OUT/probe_v42_latent.log | tail -1 | grep -o "[0-9]*$")
  s6x=$(grep -ao "step *[0-9]*" $OUT/probe_v42.log | tail -1 | grep -o "[0-9]*$")
  awk -v t=$t -v a=$(tree_rss $P6) -v b=$(tree_rss $P6X) -v s=${s6:-0} -v x=${s6x:-0} 'BEGIN{printf "t=%4ds  v42_latent %5.1f GB (step %s)   v42 %5.1f GB (step %s)\n", t, a/1048576, s, b/1048576, x; fflush()}'
  av=$(free -g | awk "/Mem/{print \$7}"); if [ "$av" -lt 12 ]; then echo "ABORT: only ${av} GB available"; break; fi
  sleep 30
done
kill -INT $P6 $P6X; sleep 5; kill $P6 $P6X 2>/dev/null; pkill -P $P6; pkill -P $P6X
echo done
