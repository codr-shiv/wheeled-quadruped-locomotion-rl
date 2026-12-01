#!/usr/bin/env bash
# Pre-submit check for the IITJ HPC: what is free, and where a given request starts soonest. READ-ONLY
# (squeue / sinfo / scontrol / sbatch --test-only), safe on the login node; it never submits anything.
#
#   hpc_check.sh                         # overview + a 1-GPU, 8-CPU, 24 h request on every partition
#   hpc_check.sh -g 0 -c 8 -m 3G -t 2:00:00     # CPU-only job
#   hpc_check.sh -g 1 -c 8 -m 8G -t 5-00:00:00  # GPU training job
#   options: -g GPUs  -c CPUs  -m mem per CPU  -t time limit
set -uo pipefail
GPUS=1; CPUS=8; MEM=3G; TIME=24:00:00
while getopts "g:c:m:t:" o; do case $o in g) GPUS=$OPTARG;; c) CPUS=$OPTARG;; m) MEM=$OPTARG;; t) TIME=$OPTARG;; *) exit 1;; esac; done
line() { printf '%*s\n' 78 '' | tr ' ' '-'; }

echo "== our jobs ($USER)"; line
squeue -u "$USER" -o "%.10i %.12j %.9P %.2t %.10M %.12L %.4C %.12b %R"
NG=$(squeue -u "$USER" -h -t R -o "%b" | grep -oE "gpu[^,]*:[0-9]+" | awk -F: '{s+=$NF} END {print s+0}')
NC=$(squeue -u "$USER" -h -t R -o "%C" | awk '{s+=$1} END {print s+0}')
echo "running now: $NG GPU(s), $NC CPU(s)   (account limits: 2 GPUs; see QOS below)"

echo; echo "== GPU nodes: free GPUs and the CPUs to go with them"; line
for n in $(sinfo -h -p dgx -o "%n" | sort -u); do
  cfg=$(scontrol show node "$n" | grep -oE "CfgTRES=[^ ]+"); al=$(scontrol show node "$n" | grep -oE "AllocTRES=[^ ]*")
  tg=$(grep -oE "gres/gpu=[0-9]+" <<<"$cfg" | cut -d= -f2); ag=$(grep -oE "gres/gpu=[0-9]+" <<<"$al" | cut -d= -f2)
  tc=$(grep -oE "cpu=[0-9]+" <<<"$cfg" | cut -d= -f2); ac=$(grep -oE "cpu=[0-9]+" <<<"$al" | cut -d= -f2)
  st=$(sinfo -h -n "$n" -o "%t" | head -1)
  printf "%-6s state %-6s GPUs free %s/%s   CPUs free %4s/%s\n" "$n" "$st" "$(( ${tg:-0} - ${ag:-0} ))" "${tg:-0}" "$(( ${tc:-0} - ${ac:-0} ))" "${tc:-0}"
done
echo "(a GPU job needs a free GPU AND enough free CPUs on the SAME node)"

echo; echo "== CPU partitions: idle CPUs per node (drain/down/resv nodes are unusable)"; line
for p in test small medium large; do
  printf "%-7s " "$p"; sinfo -h -p "$p" -o "%n:%C:%t" | awk -F: '{split($2,c,"/"); printf "%s %s%s  ", $1, c[2], ($3 ~ /drain|down|resv|maint/ ? "("$3")" : ""); t+=($3 ~ /drain|down|resv|maint/ ? 0 : c[2])} END {printf "\n        usable idle CPUs: %d\n", t}'
done

echo; echo "== account limits"; line
sacctmgr -n show assoc user="$USER" format=Account%14,Partition%10,QOS%28 2>/dev/null | sort -u
sacctmgr -n show qos format=Name%12,MaxTRESPU%40,MaxWall%12 2>/dev/null | grep -E "dgx|fat|normal" || true

echo; echo "== where would this request start?  GPUs=$GPUS CPUs=$CPUS mem/CPU=$MEM time=$TIME"; line
if [[ "$GPUS" -gt 0 ]]; then PARTS="dgx dgx_fat"; GRES="--gres=gpu:$GPUS"; else PARTS="test small medium large"; GRES=""; fi
best=""; bestt=""
for p in $PARTS; do
  out=$(sbatch --test-only -p "$p" $GRES --cpus-per-task="$CPUS" --mem-per-cpu="$MEM" --time="$TIME" --wrap "true" 2>&1 | tail -1)
  t=$(grep -oE "start at [0-9T:-]+" <<<"$out" | cut -d' ' -f3)
  if [[ -n "$t" ]]; then
    printf "%-8s starts %s\n" "$p" "$t"
    if [[ -z "$bestt" || "$t" < "$bestt" ]]; then best=$p; bestt=$t; fi
  else
    printf "%-8s REJECTED: %s\n" "$p" "$(sed 's/sbatch: error: //' <<<"$out")"
  fi
done
now=$(date +%Y-%m-%dT%H:%M)
echo
if [[ -n "$best" ]]; then
  if [[ "$bestt" < "$(date -d '+5 min' +%Y-%m-%dT%H:%M:%S)" ]]; then
    echo ">> START NOW on '$best':  sbatch -p $best ${GRES} --cpus-per-task=$CPUS --mem-per-cpu=$MEM --time=$TIME <job.sbatch>"
  else
    echo ">> nothing starts now; earliest '$best' at $bestt (now $now). Try fewer CPUs (-c) or a shorter time (-t)."
  fi
else
  echo ">> every partition rejected this request: lower -m (medium allows 3G/CPU) or -c."
fi
[[ "$GPUS" -gt 0 && $(( NG + GPUS )) -gt 2 ]] && echo "!! this would exceed the account's 2-GPU limit ($NG already running): it will wait (QOSMaxGRESPerUser)"
exit 0
