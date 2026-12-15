#!/bin/bash
# Wait for the 1v1 download to finish (restart it if it stopped early), start the other modes,
# then run every analysis on the full 1v1 data.
cd "$(dirname "$0")"
want=$(.venv/bin/python -c "import json; m=json.load(open('data/manifest.json')); print(sum((v['count']+99)//100 for v in m.values() if v['gameMode']==1))")
for attempt in 1 2 3 4; do
  while pgrep -f "python3 download.py fetch --modes 1" > /dev/null; do sleep 60; done
  have=$(find data/raw/gm1 -name '*.json.gz' | wc -l)
  echo "$(date +%T) 1v1 pages on disk: $have of about $want"
  [ "$have" -ge "$want" ] && break
  echo "$(date +%T) restarting the 1v1 download (attempt $attempt)"
  setsid nohup python3 download.py fetch --modes 1 --workers 8 >> fetch_1v1.log 2>&1 < /dev/null &
  sleep 30
done
setsid nohup python3 download.py fetch --modes 2,3,4,5,6 --workers 8 > fetch_other.log 2>&1 < /dev/null &
echo "$(date +%T) other modes download started"
./run_all.sh
