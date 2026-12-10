#!/usr/bin/env bash
# Continuous deployment without opening SSH to GitHub: the server checks the deploy
# branch every 5 minutes (rpa-deploy.timer) and redeploys when the newest commit
# differs from the running one and every GitHub check on it has passed.
#
# DEPLOY_BRANCH in .env.prod picks the branch (default: main).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

branch="$(grep -E '^DEPLOY_BRANCH=' .env.prod | tail -1 | cut -d= -f2- || true)"
branch="${branch:-main}"
repo="$(git remote get-url origin | sed -E 's#(git@github.com:|https://github.com/)##; s#\.git$##')"

git fetch --quiet origin "$branch"
target="$(git rev-parse "origin/$branch")"
current="$(cat data/.deployed-commit 2>/dev/null || true)"
if [[ "$target" == "$current" ]]; then
  exit 0
fi

# Deploy only when GitHub's checks on that commit have all finished successfully.
checks="$(curl -fsS --max-time 20 -H 'Accept: application/vnd.github+json' \
  "https://api.github.com/repos/$repo/commits/$target/check-runs?per_page=100")"
verdict="$(printf '%s' "$checks" | python3 -c '
import json, sys
payload = json.load(sys.stdin)
runs = payload.get("check_runs", [])
# Fail closed if the response is truncated or our CI jobs have not all appeared.
required = {"Backend (Python 3.12)", "Backend (Python 3.14)", "Frontend", "Docker images"}
if not runs:
    print("none")
elif payload.get("total_count", len(runs)) != len(runs):
    print("incomplete")
elif not required.issubset(r["name"] for r in runs):
    print("pending")
elif any(r["status"] != "completed" for r in runs):
    print("pending")
elif any(r["conclusion"] != "success" for r in runs if r["name"] in required):
    print("red")
elif all(r["conclusion"] in ("success", "skipped", "neutral") for r in runs):
    print("green")
else:
    print("red")
')"
if [[ "$verdict" != "green" ]]; then
  echo "Not deploying ${target:0:7}: checks are $verdict."
  exit 0
fi

echo "Deploying ${target:0:7} from $branch (was ${current:0:7})."
git checkout --quiet --detach "$target"
bash deploy/deploy.sh
