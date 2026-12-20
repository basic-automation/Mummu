set -x
cd /tmp/claude-1000/s/517771085589/scratchpad/b35
rm -f /run/user/1000/strata-hold
systemctl --user start strata.service
t0=$(date +%s)
until curl -s -m 2 http://127.0.0.1:8080/v1/models >/dev/null 2>&1; do sleep 2; [ $(( $(date +%s)-t0 )) -gt 600 ] && break; done
echo "strata_ready_s $(( $(date +%s)-t0 ))" > s6_ready.txt
journalctl --user -u strata.service --since "-15min" --no-pager | tail -40 > s6_journal.txt
( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.5; done ) > s6.vram & V=$!
for r in 1 2 3 4 5; do timeout 900 python3 /tmp/claude-1000/s/517771085589/scratchpad/b35/strata_client.py "Session $r$RANDOM: " > s6_$r.out 2> s6_$r.err; done
kill $V
cat /sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/strata.slice/strata.service/memory.peak > s6_mem_peak.txt 2>&1 || true
systemctl --user show strata.service -p MemoryPeak >> s6_mem_peak.txt
systemctl --user stop strata.service
touch /run/user/1000/strata-hold
