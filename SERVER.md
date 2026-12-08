# Self-hosting the AI Apocalypse Tracker

Runs the same Python code on an Ubuntu machine, with no GitHub connection:

- a **systemd timer** runs the daily snapshot each weekday, hourly from
  10:07am to 3:07pm Eastern (daylight saving handled by the timer's time zone);
- each run writes the public page into **`site/`**;
- an **nginx container** serves `site/` on `127.0.0.1:8080`;
- your **Cloudflare tunnel** publishes it as `ai.mc4f.ee`.

## What's in this folder

| Path | Purpose |
|---|---|
| `build_site.py` | Daily snapshot, charts and page. Writes the page into `site/` |
| `backfill_history.py` | Recalibrates the history from the live option data |
| `template.html`, `explain*.svg`, `favicon.ico` | Page template and images |
| `history.csv`, `history52.csv`, `skew_curve.csv` | **The data. Back these up.** |
| `last_run.json` | Today's best run; makes repeat runs skip |
| `index_base.json` | Jan 2, 2015 prices for the indexed price chart |
| `deploy/setup.sh` | Python environment, first render, systemd timers |
| `deploy/run_daily.sh`, `deploy/run_backfill.sh` | What the timers run (and what you run by hand) |
| `deploy/*.service`, `deploy/*.timer` | systemd units (setup.sh fills in the path and user) |
| `deploy/docker-compose.yml`, `deploy/nginx.conf` | Web server for `site/` |
| `github_redirect/index.html` | Forwarding page for the old GitHub Pages address |

## Setup

1. **Copy the folder to the server**, e.g. `~/ai_apocalypse`, as the user who
   should own the job (not root).

   **Data check:** this package holds the data through Friday, Nov 27, 2026. If
   GitHub has recorded later days before you switch, copy the newer
   `history.csv`, `history52.csv`, `skew_curve.csv`, `last_run.json` and
   `index_base.json` from the GitHub repo over these first.

2. **Run setup** (installs Python 3.11 with pyenv if needed, creates `.venv`,
   renders the page from the saved data, installs and starts the timers; asks
   for sudo for the systemd part):

   ```bash
   cd ~/ai_apocalypse
   bash deploy/setup.sh       # run it; do not "source" it
   ```

3. **Start the web server** (after setup, so `site/` already exists and
   belongs to you; if Docker creates it, it is owned by root):

   ```bash
   docker compose -f deploy/docker-compose.yml up -d
   curl -sI http://127.0.0.1:8080/ | head -3     # expect HTTP/1.1 200 OK
   ```

   If port 8080 is taken, change `127.0.0.1:8080` in `deploy/docker-compose.yml`.

4. **Point the tunnel at it.** In the cloudflared config (or the Zero Trust
   dashboard), add an ingress rule above the catch-all:

   ```yaml
   - hostname: ai.mc4f.ee
     service: http://localhost:8080
   ```

   If cloudflared itself runs in Docker, `localhost` is the cloudflared
   container, not the host. Either run it with `network_mode: host`, or
   attach both containers to one Docker network and use
   `http://ai-apocalypse-web:80`.

5. **Test one live run** during market hours (10am-4pm Eastern, weekdays):

   ```bash
   FORCE_RUN=1 deploy/run_daily.sh
   ```

   Expect `Quality: 12/12 tickers priced from live quotes ... complete`.

6. **Cut over GitHub** (see below).

## Day to day

```bash
systemctl list-timers 'ai-apocalypse*'                # next scheduled runs
journalctl -u ai-apocalypse --since today            # today's run logs
FORCE_RUN=1 deploy/run_daily.sh                       # manual run now
FORCE_RUN=1 OVERWRITE=1 deploy/run_daily.sh           # ...replacing today's data
deploy/run_backfill.sh                                # recalibrate history now
```

- Scheduled runs exit straight away outside 10:00-15:55 Eastern, or once the
  day has a complete run. A later run never replaces cleaner data from earlier
  the same day, unless `OVERWRITE=1`.
- The timer runs on market holidays too. It sees the previous trading day is
  already done and exits.
- `ai-apocalypse-backfill.timer` recalibrates on Dec 1 and Dec 8, 2026 at
  5:43pm Eastern. For later recalibrations, run `deploy/run_backfill.sh`.
- **Back up** `history.csv`, `history52.csv`, `skew_curve.csv` and
  `last_run.json`. Past option prices can't be re-downloaded, so these can't
  be rebuilt.
- **Changing the code:** edit `build_site.py` or `template.html` in this folder,
  then `deploy/run_daily.sh --render-only` republishes. To refresh the formula
  images after editing `explain.py`: `.venv/bin/python explain.py`.

## GitHub cutover

Do this once the new site is working, so the old address forwards to it.

1. In the repo, replace the root `index.html` with
   `github_redirect/index.html`.
2. Delete `.github/workflows/daily_update.yml` and
   `.github/workflows/backfill.yml`, so GitHub stops running and pushing.
3. **Settings → Pages → Build and deployment → Source:** change
   "GitHub Actions" to **Deploy from a branch**, branch `main`, folder `/ (root)`.
   Within a minute or two, https://prestonmcafee.github.io/AI_Apocalypse/
   forwards to https://ai.mc4f.ee/.
4. Optional: upload this folder's `build_site.py`, `backfill_history.py`,
   `template.html` and `SERVER.md` so the public code matches what the server runs.
