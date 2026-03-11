# Deploy Issue Duplicate Checker to the Internet

Three ways to make the app publicly accessible.

---

## Option 1: Quick public URL (Cloudflare Tunnel)

**Best for:** Testing or sharing quickly. Your app runs locally; Cloudflare gives you a public URL.

1. **Start the app locally** (in one terminal):
   ```bash
   cd /home/xander/Documents/dev/issue-checker
   source .venv/bin/activate
   uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

2. **Run a Cloudflare Tunnel** (in another terminal):
   - If you already have `cloudflared` in `.tunnel/`:
     ```bash
     .tunnel/cloudflared tunnel --url http://127.0.0.1:8000
     ```
   - Or install and run:
     ```bash
     # Linux (quick install)
     curl -L --output cloudflared.deb https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
     sudo dpkg -i cloudflared.deb
     cloudflared tunnel --url http://127.0.0.1:8000
     ```

3. **Use the URL** shown in the tunnel output (e.g. `https://xxxx-xx-xx.trycloudflare.com`). Share that link; anyone can open the app.

**Note:** The URL changes each time you restart the tunnel (with the default trycloudflare.com). For a fixed URL, use a Cloudflare account and a named tunnel.

---

## Option 2: Railway (Docker + Postgres)

**Best for:** Always-on hosting with a persistent URL and database.

1. **Sign up:** [railway.app](https://railway.app) (GitHub login).

2. **New project → Deploy from GitHub:**
   - Connect your GitHub and select the `issue-checker` repo (or push this repo to GitHub first).
   - Railway will detect the `Dockerfile` and build the app.

3. **Add PostgreSQL:**
   - In the project, click **+ New** → **Database** → **PostgreSQL**.
   - Open the Postgres service → **Variables** and copy `DATABASE_URL`.

4. **Configure the app service:**
   - Open your app service → **Variables** and set:
     - `DATABASE_URL` = (paste from Postgres; use the same format: `postgresql+psycopg2://...` or adjust if Railway gives `postgres://` — use `postgresql+psycopg2://user:pass@host:port/railway`).
     - `GITHUB_TOKEN` or `GITHUB_TOKENS` = your GitHub token(s).
     - Optionally: `OPENAI_API_KEY`, `GITHUB_OWNER`, `GITHUB_REPO`, `MAINTAINER_LOGINS`.

5. **Public URL:**
   - App service → **Settings** → **Networking** → **Generate domain**. Use that URL to access the app.

6. **Redeploy** after changing variables if needed.

---

## Option 3: Fly.io (Docker + Postgres)

**Best for:** Full control, global regions, CLI-driven deploy.

1. **Install Fly CLI:** [fly.io/docs/hands-on/install-flyctl](https://fly.io/docs/hands-on/install-flyctl/)

2. **Login and launch:**
   ```bash
   cd /home/xander/Documents/dev/issue-checker
   fly auth login
   fly launch
   ```
   - When prompted: don’t create a Postgres yet (we’ll add it next).
   - Pick an app name and region.

3. **Create Postgres and attach:**
   ```bash
   fly postgres create
   fly postgres attach <postgres-app-name>
   ```
   This sets `DATABASE_URL` for your app.

4. **Set secrets:**
   ```bash
   fly secrets set GITHUB_TOKEN=your_token_here
   fly secrets set GITHUB_TOKENS=token1,token2   # optional, comma-separated
   ```
   Optionally: `OPENAI_API_KEY`, `GITHUB_OWNER`, `GITHUB_REPO`, `MAINTAINER_LOGINS`.

5. **Deploy:**
   ```bash
   fly deploy
   ```

6. **Open app:**
   ```bash
   fly open
   ```
   Your app will be at `https://<your-app-name>.fly.dev`.

---

## Environment variables (all options)

| Variable | Required | Description |
|----------|----------|-------------|
| `DATABASE_URL` | Yes (Railway/Fly) | PostgreSQL URL, e.g. `postgresql+psycopg2://user:pass@host:port/dbname` |
| `GITHUB_TOKEN` or `GITHUB_TOKENS` | Yes (for sync) | GitHub token(s) for the repo |
| `GITHUB_OWNER` | No | Default: `PlatformNetwork` |
| `GITHUB_REPO` | No | Default: `bounty-challenge` |
| `MAINTAINER_LOGINS` | No | Comma-separated maintainer logins for labeling |
| `OPENAI_API_KEY` | No | Enables OpenAI embedding/judge if set |
| `ENABLE_BACKGROUND_SYNC` | No | Set to `false` to disable background sync |

---

## Summary

- **Just need a link fast?** Use **Option 1** (Cloudflare Tunnel) with the app running locally.
- **Want a permanent, always-on site?** Use **Option 2** (Railway) or **Option 3** (Fly.io) with Postgres and the variables above.
