#!/usr/bin/env bash
# Build and (re)start the demo from the code currently checked out.
#
#   bash deploy/deploy.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

compose=(docker compose -f compose.prod.yaml --env-file .env.prod)
profiles=()
if grep -qE '^RERANKER_ENABLED=true' .env.prod; then
  profiles=(--profile rerank)
fi

# Create data/ as this user first: if Docker creates a missing bind-mount folder it
# belongs to root, and the backend cannot write its database or the deploy marker.
mkdir -p data
"${compose[@]}" "${profiles[@]}" up -d --build --remove-orphans
docker image prune -f >/dev/null

echo "Waiting for the site to answer..."
site="$(grep -E '^SITE_ADDRESS=' .env.prod | tail -1 | cut -d= -f2-)"
for _ in $(seq 1 30); do
  if curl -fsS --max-time 5 "https://$site/api/v1/health/live" >/dev/null 2>&1; then
    # HEAD moves before the build. Record success separately so the timer retries
    # this same commit if a build or health check fails.
    mkdir -p data
    git rev-parse HEAD > data/.deployed-commit.tmp
    mv data/.deployed-commit.tmp data/.deployed-commit
    echo "Live: https://$site"
    exit 0
  fi
  sleep 5
done
echo "The site did not answer within 150 seconds. Check: ${compose[*]} logs --tail 50" >&2
exit 1
