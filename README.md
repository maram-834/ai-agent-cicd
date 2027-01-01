# AI Inventory Agent

A chat agent that answers questions about warehouse stock and updates it. You write in plain English, the model decides which Python function to call, reads the result, and repeats until it can answer.

Course project at the American University of Beirut. Built with Python, the Gemini API, Django, Docker and GitHub Actions.

## Example requests

- "How many hammers do we have?"
- "Add 20 drills at 45 each."
- "Remove 5 hammers."
- "What would 10 drills cost with 11% VAT?"

## How it works

1. The message goes to Gemini with descriptions of five tools.
2. If the model asks for a tool, the app runs it against the database and sends the result back.
3. This repeats until the model has an answer, for up to 5 rounds of tool calls.

| Tool | What it does |
|---|---|
| `check_stock` | Returns the quantity and price of one item |
| `list_items` | Lists the whole inventory |
| `add_item` | Creates an item or adds to its stock |
| `remove_stock` | Lowers the quantity, and refuses to remove more than is in stock |
| `delete_item` | Deletes an item entirely |

When a request can't be done, the tool returns a clear error that the model explains to the user. The system prompt tells the model to use a tool for every stock question instead of guessing.

The agent loop is in [`chat/agent.py`](chat/agent.py) and the tools are in [`chat/tools.py`](chat/tools.py).

## CI/CD

Every push to `main` runs [the workflow](.github/workflows/ci.yml), which:

1. installs the dependencies and runs Django's system check and the tests
2. builds the Docker image and pushes it to GitHub Container Registry
3. pulls the new image on a self-hosted runner and replaces the running container

## Run it

You need Docker and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/maram-834/ai-agent-cicd.git
cd ai-agent-cicd
docker build -t ai-agent .
docker run -p 127.0.0.1:8000:8000 -e GEMINI_API_KEY=your_key ai-agent
```

Then open http://localhost:8000. The `127.0.0.1` keeps the app reachable from your own computer only.

To manage items at http://localhost:8000/admin, create an admin user:

```bash
docker ps
docker exec -it CONTAINER_NAME python manage.py createsuperuser
```

## Settings

The app runs without any of these. Set them with `-e NAME=value` in `docker run`, or in a `.env` file when running without Docker.

| Variable | Default | What it does |
|---|---|---|
| `DJANGO_SECRET_KEY` | random at each start | Signs sessions. Set a long random value to keep admin logins and chat history across restarts |
| `DJANGO_DEBUG` | off | `true` shows detailed error pages. Never use it on a public server |
| `DJANGO_ALLOWED_HOSTS` | `localhost,127.0.0.1,[::1]` | Comma-separated host names the app answers to. Needed to open it from another address, but read the limitations below first |

If Gemini is busy, the app retries for up to about 30 seconds. If the agent still fails, the user is told what changed in the stock, if anything, and the details go to the log (`docker logs CONTAINER_NAME`).

## Limitations

- It is set up for local use: Django's development server and SQLite.
- There is no login on the chat. Anyone who can open the page can change or delete stock, so don't expose the app online or to a network you don't trust.
- Data is lost when the container is removed, because the database lives inside it.
- The automated tests cover the five tools, the agent loop, the security settings and basic page loading. They use a fake Gemini client, so the model's real answers are not tested.
