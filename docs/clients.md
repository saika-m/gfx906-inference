# Clients, conversation cache and six conversations

## Endpoint

Maya serves OpenAI Chat Completions (`/v1/chat/completions`), Responses (`/v1/responses`) and Anthropic Messages
(`/v1/messages`) on `127.0.0.1:8080`. Model id: `deepseek-v4.1-flash-1214`. Coding agents work best on Chat
Completions with streaming on. Put an authenticating reverse proxy (HAProxy, Caddy, LiteLLM) in front of it before
exposing it to a network; Maya itself has no API keys.

## Six conversations, each up to 1M tokens

`--parallel 6 --max-context 1048576` gives six slots. Each slot reserves its full 1M-token window at load, about
0.49 GB of VRAM per GPU per slot, 19.4 GB in total for slots two to six. With UD-Q4_K_XL that memory comes out of
the room for VRAM experts, which is why a single-user Q4 box would run `--parallel 1` or `2`. Maya-M fits with all six.

The size is fixed per slot, not dynamic, and it does not need to be: any slot can hold any conversation up to 1M
tokens. A coding agent at 900K and five sub-agents at 100–250K each fit at the same time.

When a new conversation takes a slot, `MAYA_DS4_SLOT_KEEP=1` keeps the old one instead of dropping it: up to
`MAYA_DS4_SLOT_CAP=6` stay in RAM, and past that the least recently used goes to `MAYA_DS4_SLOT_DIR` on disk. The
same folder survives restarts: an orderly stop writes the open conversations there and the next start picks them up,
so a restart does not throw away a 500K-token agent session. Saved conversations belong to one model: starting the
other quant removes them.

## Keeping the cache hit rate high

Maya reuses the longest prefix a new request shares with a cached conversation and reads only the rest. A client
that rewrites earlier history (drops old tool output, summarizes, reorders) forces a re-read from the first changed
token. A 300K re-read takes about six minutes on Maya-M (about ten on Q4), so this matters more than any engine
setting.

- Restore points: `MAYA_DS4_RESTORE_POINTS=12` keeps checkpoints inside a conversation, so an edit near the end
  resumes from the nearest one instead of from the start. `MAYA_DS4_HISTORY_MARKS=1`
  (`patches/maya-v1.2.23-local.patch`) adds points 4K, 8K, 16K… tokens before the last user or tool turn, which
  covers the usual agent edit of "replace the last tool result".
- `MAYA_DS4_PREFIX_KEEP=8` keeps up to eight system-prompt starts, so sub-agents that begin with the same system
  prompt and tool definitions skip re-reading them.
- `MAYA_REUSE_CHECK=1` with `MAYA_DS4_REUSE_CHECK=1` logs, for each request, how many tokens were reused and which
  message the prompt first differed in. That line answers "why was this turn slow" in seconds.

### oh-my-pi (omp)

These three history clean-ups rewrite earlier messages. Turn them off for a local model with a prefix cache:

```yaml
# ~/.omp/agent/config.yml
compaction:
  supersedeReads: false
  dropUseless: false
  idleEnabled: false
```

Other agents have similar switches (tool-output pruning, automatic summarization). Keep compaction for when the
context is actually close to full.
