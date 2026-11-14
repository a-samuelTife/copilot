# Interview copilot

Listens to the interviewer's audio, transcribes it live (Deepgram), and streams suggested answers (any LLM) based on your resume and the job description.

```
Browser ──audio chunks──► server.js ──► Deepgram (streaming STT)
   ▲                          │             │ pause detected = question finished
   └──── streamed answer ◄────┴──── LLM (resume + JD as context)
```

## Run locally

1. Get keys: a **Deepgram** key (use the Speech-to-Text API; free credit on signup) and a key for one LLM provider. Groq (console.groq.com) has a free tier and is the default.
2. Set up:
   ```bash
   npm install
   cp .env.example .env     # then fill in both keys
   npm start
   ```
3. Open http://localhost:3000 in Chrome or Edge.
4. Upload your CV (PDF, Word or text) or paste it, add the job description, pick **Browser tab**, click **Start listening**, choose the call's tab and tick **Share tab audio**.

Use the "Or type a question to test" box to try answers without any audio.

## Choosing the LLM

Set `LLM_PROVIDER` in `.env`:

| Provider | Notes |
|---|---|
| `groq` (default) | Free tier, very fast. Best fit for real time. |
| `gemini` | Free tier, fast. |
| `openrouter` | Some `:free` models, tighter daily caps. |
| `deepseek` | Pay-as-you-go, very cheap, a bit slower. |
| `perplexity` | Works, but it searches the web on each call, so it adds latency. Not ideal here. |
| `anthropic` | Claude, paid. |
| `custom` | Any OpenAI-compatible API via `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`. |

Free tiers have rate limits and change over time, so check each provider's current terms.

## How it behaves

- **Question detection:** Deepgram's endpointing fires after about 700 ms of silence. Fragments under 4 words ("okay", "right") are ignored. If the interviewer keeps talking right after an answer starts, the answer restarts with the merged question. **Answer now** forces it manually.
- **CV upload:** PDF, .docx and .txt are read into plain text. Scanned or image-only PDFs have no text to read, so paste those instead. Always skim the result for garbled sections.
- **Follow-ups:** the last 4 exchanges are kept as context.
- **Accuracy rule:** the prompt tells the model to use only facts from your resume and never invent experience.

## Deploy

The server needs long-lived WebSockets, so use a host that supports them (Render, Railway, Fly.io). Vercel functions alone won't work.

- Set `ANTHROPIC_API_KEY`, `DEEPGRAM_API_KEY` and `ACCESS_CODE` as environment variables.
- **Always set `ACCESS_CODE` on a public URL** (and type the same code into the page). Otherwise anyone can spend your API credits.
- Screen/tab capture needs HTTPS. Render, Railway and Fly provide it automatically.

## Limits worth knowing

- Tab audio capture works in Chrome/Edge on desktop only. Desktop apps (the native Zoom client) can't be captured by a browser; join the call in the browser instead.
- With **Microphone** as the source, your own voice is also transcribed and can trigger answers. Prefer tab audio.
- Deepgram is billed per minute of audio (free credit covers a lot of testing). LLM cost depends on the provider; Groq's free tier costs nothing.
- Many employers prohibit AI help during interviews. Check the rules before using this in a real one. It works well as a mock-interview practice tool.

## Files

- `server.js`: WebSocket relay, Deepgram streaming, question detection, LLM streaming
- `public/index.html`: the whole UI
- `.env.example`: settings
