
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


## Limits worth knowing
- Many employers prohibit AI help during interviews. Check the rules before using this in a real one. It works well as a mock-interview practice tool.