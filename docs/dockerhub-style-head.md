# design-pattern-style-head

A small helper for [design-pattern-mcp](https://hub.docker.com/r/olkowa/design-pattern-mcp), an MCP server that gives coding agents a catalog of 486 design patterns. It isn't useful on its own.

## What it does

Before design-pattern-mcp picks patterns, it decides which architecture style your request describes, for example event-driven or layered. Without this image, it asks the LLM, and the answer can change from one call to the next. With this image, a small text classifier decides, so the same text always gets the same answer.

- It knows 35 styles and can also answer "none of them".
- On 138 test descriptions kept out of its training, it was right in 83% of cases.
- When it isn't sure enough (confidence below 0.6), the server uses the LLM's answer instead.
- It needs no GPU, no internet access and no API key.

## Use it

There's nothing to set up. Follow the steps on the [design-pattern-mcp page](https://hub.docker.com/r/olkowa/design-pattern-mcp): its Compose file starts this image together with the server, and the server uses it.

To let the LLM decide instead, put this line into `docker/.env` and run the `make` command again:

```ini
DECISIONS_STYLE_ENABLED=false
```

If the container isn't running, the server also falls back to the LLM's answer and keeps working.

To see it run by itself:

```bash
docker run -d --rm --name style-head -p 127.0.0.1:8800:8800 olkowa/design-pattern-style-head
curl http://127.0.0.1:8800/health
docker stop style-head
```

The answer is `{"status": "ok", "classes": 36, "model": "holdout"}`: 35 styles plus "none".

The service has no login. Publish its port on `127.0.0.1` only, as shown here.

## Details

| What | Value |
|---|---|
| Model | TF-IDF text features and a calibrated linear classifier (scikit-learn), trained while the image is built |
| Port | 8800 |
| `GET /health` | Status and number of classes |
| `POST /v1/systemone` | The question design-pattern-mcp sends: a text in, a style with its confidence out |
| Download size | 0.2 GB, linux/amd64 |
| Tags | `latest` and one tag per release, the same as design-pattern-mcp |

How the model was chosen and tested: [linear-style-head.md](https://github.com/olk/design-pattern-mcp/blob/main/docs/linear-style-head.md).

## More

- [Source code, documentation and issues](https://github.com/olk/design-pattern-mcp)
- License: [MIT](https://github.com/olk/design-pattern-mcp/blob/main/LICENSE)
