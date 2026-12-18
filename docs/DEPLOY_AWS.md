# Deploying the public demo on AWS (Upgrade H)

The demo runs on one EC2 server with Docker Compose: Qdrant, the backend, the web app
and Caddy for HTTPS. Answers and embeddings come from Google Gemini's free tier through
its OpenAI-compatible API. Visitors can ask questions about a fixed library of openly
licensed arXiv papers; uploads are off and requests are rate-limited.

```mermaid
flowchart LR
    V[Visitor] -->|HTTPS| C[Caddy :443]
    C --> N[Nginx: web app]
    N -->|/api| B[FastAPI backend]
    B --> Q[(Qdrant)]
    B --> S[(SQLite)]
    B -->|answers, embeddings| G[Gemini API]
    D[DuckDNS name] -.-> C
```

## What it costs

For an eligible new AWS account on the **Free plan**, server usage consumes credits
without charges until six months or credit exhaustion, whichever comes first. The
account then closes unless upgraded. Paid plans can charge beyond credits; some
account changes automatically upgrade a Free plan. Confirm the selected plan and
resource eligibility before launching. See [AWS's account-plan documentation](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.html).

Only people who have never had an AWS account can use the Free plan.

Use a Gemini project on its free tier with the configured model available. Check
[Gemini's current pricing](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite)
and project quotas before deployment. The zero prices in the template apply only
when those requests are free; set the cost settings to your model's prices for a
paid project. These settings record costs and do not impose a provider spending cap.

## What you need

| Item | Where | Goes in `.env.prod` as |
| --- | --- | --- |
| AWS Free plan account | aws.amazon.com/free | (not stored) |
| Gemini API key | aistudio.google.com, "Get API key" | `OPENAI_API_KEY` |
| DuckDNS name and token | duckdns.org (sign in with GitHub) | `DUCKDNS_DOMAIN`, `DUCKDNS_TOKEN`, `SITE_ADDRESS` |
| Admin token | `openssl rand -hex 32` | `ADMIN_TOKEN` |

## 1. Launch the server

In the AWS console, region **Asia Pacific (Mumbai) ap-south-1**:

1. EC2 → Launch instance.
2. Name `research-paper-demo`; image **Ubuntu Server 24.04 LTS, 64-bit (Arm)**.
3. Instance type **t4g.medium** (2 vCPU, 4 GiB).
4. Create a key pair and keep the `.pem` file safe.
5. Network: allow **SSH from My IP** only, plus **HTTP** and **HTTPS** from anywhere.
6. Storage: **20 GiB gp3**.
7. Launch, then copy the instance's public IPv4 address.

Optional but useful: EC2 → Elastic IPs → allocate one and associate it with the
instance, so the address survives a stop and start.

## 2. Set up the server

```bash
ssh -i research-paper-demo.pem ubuntu@<public-ip>
git clone https://github.com/dinesh2212/research-paper-assistant.git
cd research-paper-assistant
git checkout main                 # or the branch you are deploying
cp deploy/env.prod.example .env.prod
nano .env.prod                    # fill in every <...> value
bash deploy/setup-server.sh
exit                              # log out and back in for the docker group
```

`setup-server.sh` installs Docker from Docker's apt repository, adds 2 GB of swap,
points the DuckDNS name at the server (and keeps it updated every 5 minutes), and
installs the automatic-deploy timer without turning it on.

## 3. Start the demo

```bash
ssh -i research-paper-demo.pem ubuntu@<public-ip>
cd research-paper-assistant
bash deploy/deploy.sh
```

The first build takes several minutes. Caddy gets the HTTPS certificate from Let's
Encrypt when it starts; `deploy.sh` waits until `https://<name>.duckdns.org` answers.

## 4. Load the demo papers

```bash
docker compose -f compose.prod.yaml --env-file .env.prod exec \
  backend python -m research_paper_assistant.demo_library
```

It checks each paper's licence on arXiv, downloads only CC BY, CC BY-SA and CC0 papers,
uploads them with the admin token (the backend container already has it from
`.env.prod`) and waits until they are indexed. The list is in
`backend/src/research_paper_assistant/demo_library.py`; pass arXiv IDs to load others.

The default list has 50 papers. Every page is embedded through Gemini, so the first load
takes a while and may reach the free tier's daily limit; papers that fail then can be
finished the next day with `--retry-failed`.

This is done once per server: the papers and their index stay on its disk across restarts
and deploys. Running the command again skips papers that are already there.

If a paper reports "indexing failed" (for example when Gemini's per-minute limit is
hit), wait a minute and run the same command with `--retry-failed`.

If it reports an invalid embedding dimension, set `EMBEDDING_DIMENSIONS=3072` and
`OPENAI_SEND_DIMENSIONS=false` in `.env.prod`, change `QDRANT_COLLECTION`, run
`bash deploy/deploy.sh` and load the papers again.

## 5. Check it

- Open `https://<name>.duckdns.org`: the badge says **Public demo**, there is no upload
  box, and the status panel shows SQLite, Qdrant and Model API as ready.
- Ask a question over a few papers and check the citations open the right pages.
- `curl -i https://<name>.duckdns.org/api/v1/metrics/requests` answers 403.
- After 20 questions in an hour, the next one answers 429 with a clear message.

## Automatic deploys

Once `main` holds the code you want live, turn on the timer:

```bash
echo "DEPLOY_BRANCH=main" >> .env.prod
sudo systemctl enable --now rpa-deploy.timer
journalctl -u rpa-deploy.service -n 20      # what the last check did
```

Every 5 minutes the server fetches the branch. When there is a new commit and every
GitHub check on it has passed, it checks that commit out and runs `deploy.sh`. GitHub
never needs SSH access to the server.

Successful deployments record their commit in `data/.deployed-commit`. A failed build
or health check leaves this marker unchanged, so the next timer tick retries the same
commit. The check gate requires both backend versions, Frontend and Docker images;
update the required names in `auto-deploy.sh` if those CI jobs are renamed. An
incomplete check response prevents deployment.

## Handover live-test results (2 Dec 2026)

The supplied Upgrade H handover reports a Docker test on a Windows PC (x86, not yet
ARM) against Gemini's free tier:

- Embeddings with `gemini-embedding-001` at 768 dimensions work. The free tier often
  answers 429 while papers are indexed; the backend waits and retries, so loading the
  9 papers takes a few minutes.
- Gemini's embedding replies leave out the index of the first item; the backend
  handles that.
- The full Flash models (`gemini-3.8-flash`, `gemini-3.7-flash`) answered 503 on the
  free tier; `gemini-3.5-flash-lite` worked, so it is the default. A cited answer took
  about 2 seconds.
- The agent worked on Flash-Lite (a three-paper comparison in 17 seconds), but the
  claim checks dropped more claims than with larger models, so answers are often
  marked partial.
- A second test on 13 Dec 2026 (Ubuntu 24.04, Docker Engine, the deploy timer and an
  ARM64 build under emulation) passed the same checks. An agent run started right
  after indexing failed on a 429: its calls burst past Gemini's per-minute limit.
  Agent calls now wait and retry on 429 and 5xx for about a minute (the server's
  suggested wait, else 2, 4 … 32 s), and a run that fails on the model service gives
  the visitor's units back. The same comparison then completed in 12 seconds with
  every claim verified.
- If answers fail with "Check the model service", run the backend log check in the
  next section; a 503 there means the model is unavailable, so try another Flash-Lite
  model in `OPENAI_GENERATION_MODEL`.

## Optional: the reranker

The cross-encoder needs about 2–3 GB of memory. With everything else running, check
`free -m`. If there is room, set `RERANKER_ENABLED=true` and run `bash deploy/deploy.sh`
(it starts the `rerank` profile). Watch `docker stats` during a few questions and turn
it off again if the server starts swapping heavily.

## Optional: the agent

`AGENT_ENABLED=true` turns on agentic comparison and literature review. An agent run
makes many model calls, so it counts as `RATE_LIMIT_AGENT_COST` (10) request units.
Try it on the server before leaving it on: Gemini must handle the agent's tool calls.

## Watching the free credits

- Billing and Cost Management → Credits: remaining credits and their expiry.
- The account closes when the credits run out or 6 months after sign-up. Before then,
  either upgrade to a paid plan or accept that the demo goes offline.
- Gemini's free limits are shown per project in AI Studio. If the demo hits them,
  answers fail with a quota error until the limit resets; lower `RATE_LIMIT_PER_DAY`.

## Updating, logs and stopping

To see why answers fail: `docker compose -f compose.prod.yaml --env-file .env.prod logs
--since 10m backend | grep -A1 "Answer request failed"`.


```bash
bash deploy/auto-deploy.sh                                        # update after CI passes
docker compose -f compose.prod.yaml --env-file .env.prod logs -f backend
docker compose -f compose.prod.yaml --env-file .env.prod down       # stop (keeps data)
```

Stopping the EC2 instance stops its compute use of the credits; its disk and any
Elastic IP still use a little.

The updater works from the detached checkout used by automatic deployments. To
apply `.env.prod` changes at the current commit, run `bash deploy/deploy.sh` directly.
