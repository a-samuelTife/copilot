import 'dotenv/config';
import express from 'express';
import http from 'http';
import path from 'path';
import { randomUUID } from 'crypto';
import { fileURLToPath } from 'url';
import { WebSocketServer, WebSocket } from 'ws';
import OpenAI from 'openai';
import { extractText, getDocumentProxy } from 'unpdf';
import mammoth from 'mammoth';
import Anthropic from '@anthropic-ai/sdk';
import { createClient } from '@supabase/supabase-js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const PORT = process.env.PORT || 3000;
const DEEPGRAM_API_KEY = process.env.DEEPGRAM_API_KEY;
const DG_LANGUAGE = process.env.DEEPGRAM_LANGUAGE || 'en';
const ENDPOINT_MS = process.env.ENDPOINT_MS || '500'; // pause that marks "interviewer finished"
const MAX_CONTEXT_CHARS = 12000;

/* ---------- Supabase: database + logins ---------- */

const SUPABASE_URL = process.env.SUPABASE_URL;
const PUBLISHABLE_KEY = process.env.SUPABASE_PUBLISHABLE_KEY; // safe to be public; used only for sign-in requests

const db =
  SUPABASE_URL && process.env.SUPABASE_SECRET_KEY
    ? createClient(SUPABASE_URL, process.env.SUPABASE_SECRET_KEY, { auth: { persistSession: false } })
    : null;
if (!db) console.warn('⚠  Supabase is not configured. Logins and saving will not work.');
if (!PUBLISHABLE_KEY) console.warn('⚠  SUPABASE_PUBLISHABLE_KEY is not set. Sign-in will not work.');

async function saveQA(row) {
  if (!db) return;
  let { error } = await db.from('qa_log').insert(row);
  if (error && row.source === 'photo') {
    // The table may only allow the older source values. Keep the record rather than lose it.
    ({ error } = await db.from('qa_log').insert({ ...row, source: 'typed' }));
  }
  if (error) console.error('Supabase insert failed:', error.message);
}

// Sign in or refresh through Supabase Auth's REST API.
async function supaToken(grant, body) {
  const r = await fetch(`${SUPABASE_URL}/auth/v1/token?grant_type=${grant}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', apikey: PUBLISHABLE_KEY },
    body: JSON.stringify(body)
  });
  const j = await r.json().catch(() => ({}));
  return { ok: r.ok, j };
}

async function userFromToken(token) {
  if (!db || !token) return null;
  const { data, error } = await db.auth.getUser(token);
  return error ? null : data.user;
}

async function requireUser(req, res, next) {
  const token = (req.get('authorization') || '').replace(/^Bearer /i, '');
  const user = await userFromToken(token);
  if (!user) return res.status(401).json({ error: 'Please sign in.' });
  req.user = user;
  next();
}

/* ---------- LLM provider (swap with LLM_PROVIDER in .env) ---------- */

const PRESETS = {
  groq:       { baseURL: 'https://api.groq.com/openai/v1', keyEnv: 'GROQ_API_KEY', model: 'llama-3.3-70b-versatile' },
  deepseek:   { baseURL: 'https://api.deepseek.com', keyEnv: 'DEEPSEEK_API_KEY', model: 'deepseek-chat' },
  gemini:     { baseURL: 'https://generativelanguage.googleapis.com/v1beta/openai/', keyEnv: 'GEMINI_API_KEY', model: 'gemini-2.5-flash' },
  openrouter: { baseURL: 'https://openrouter.ai/api/v1', keyEnv: 'OPENROUTER_API_KEY', model: 'meta-llama/llama-3.3-70b-instruct:free' },
  perplexity: { baseURL: 'https://api.perplexity.ai', keyEnv: 'PERPLEXITY_API_KEY', model: 'sonar' },
  anthropic:  { keyEnv: 'ANTHROPIC_API_KEY', model: 'claude-haiku-5-5' },
  custom:     { keyEnv: 'LLM_API_KEY' } // any OpenAI-compatible endpoint: set LLM_BASE_URL + LLM_MODEL
};

const PROVIDER = (process.env.LLM_PROVIDER || 'groq').toLowerCase();
const preset = PRESETS[PROVIDER];
if (!preset) {
  console.error(`Unknown LLM_PROVIDER "${PROVIDER}". Use one of: ${Object.keys(PRESETS).join(', ')}`);
  process.exit(1);
}
const LLM_KEY = process.env.LLM_API_KEY || process.env[preset.keyEnv];
const MODEL = process.env.LLM_MODEL || preset.model;
const BASE_URL = process.env.LLM_BASE_URL || preset.baseURL;

if (!DEEPGRAM_API_KEY) console.warn('⚠  DEEPGRAM_API_KEY is not set. Speech-to-text will not work.');
if (!LLM_KEY) console.warn(`⚠  No API key for LLM provider "${PROVIDER}" (expected ${preset.keyEnv}). Answers will not work.`);
if (!MODEL) { console.error('LLM_MODEL must be set for this provider.'); process.exit(1); }
if (PROVIDER !== 'anthropic' && !BASE_URL) { console.error('LLM_BASE_URL must be set for the custom provider.'); process.exit(1); }

const llm = PROVIDER === 'anthropic'
  ? new Anthropic({ apiKey: LLM_KEY })
  : new OpenAI({ apiKey: LLM_KEY || 'missing', baseURL: BASE_URL, maxRetries: 0 });

// Preferred models per provider, best first. Used when the default is not available to your key.
const FALLBACKS = {
  groq: ['llama-3.3-70b-versatile', 'meta-llama/llama-4-scout-17b-16e-instruct', 'openai/gpt-oss-120b', 'openai/gpt-oss-20b', 'llama-3.1-8b-instant'],
  deepseek: ['deepseek-chat'],
  gemini: ['gemini-2.5-flash', 'gemini-2.0-flash', 'gemini-flash-latest'],
  openrouter: ['meta-llama/llama-3.3-70b-instruct:free', 'google/gemini-2.0-flash-exp:free'],
  perplexity: ['sonar']
};
const modelLocked = Boolean(process.env.LLM_MODEL); // user chose a model explicitly: never swap it
let activeModel = MODEL;
let availableModels = [];
const cooldown = new Map(); // model -> time until which it is rate limited
let modelInfo = []; // raw model list from the provider (Groq includes input_modalities)

// Asks the provider which models this key can use and picks a working one.
async function resolveModel() {
  if (PROVIDER === 'anthropic' || !LLM_KEY) return false;
  try {
    const page = await llm.models.list();
    modelInfo = page.data || [];
    availableModels = modelInfo.map((m) => m.id);
  } catch (err) {
    console.warn(`Could not list models from ${PROVIDER}: ${err?.message || err}`);
    return false;
  }
  if (!availableModels.length || availableModels.includes(activeModel)) return false;
  if (modelLocked) return false;
  const next = (FALLBACKS[PROVIDER] || []).find((m) => availableModels.includes(m));
  if (!next) return false;
  console.warn(`Model "${activeModel}" is not available on ${PROVIDER}. Using "${next}" instead.`);
  activeModel = next;
  return true;
}

// Some models put their reasoning inside <think>...</think> in the answer text. Drop it as it streams.
function makeThinkFilter(onText) {
  const OPEN = '<think>';
  const CLOSE = '</think>';
  let buf = '';
  let inThink = false;
  return {
    push(t) {
      buf += t;
      for (;;) {
        if (inThink) {
          const i = buf.indexOf(CLOSE);
          if (i === -1) {
            buf = buf.slice(-(CLOSE.length - 1)); // keep a tail in case the tag is split across chunks
            return;
          }
          buf = buf.slice(i + CLOSE.length).replace(/^\s+/, '');
          inThink = false;
        } else {
          const i = buf.indexOf(OPEN);
          if (i === -1) {
            let keep = 0; // hold back a possible partial "<think" at the end
            for (let k = Math.min(OPEN.length - 1, buf.length); k > 0; k--) {
              if (OPEN.startsWith(buf.slice(-k))) { keep = k; break; }
            }
            const out = buf.slice(0, buf.length - keep);
            if (out) onText(out);
            buf = buf.slice(buf.length - keep);
            return;
          }
          if (i > 0) onText(buf.slice(0, i));
          buf = buf.slice(i + OPEN.length);
          inThink = true;
        }
      }
    },
    end() {
      if (!inThink && buf) onText(buf);
      buf = '';
    }
  };
}

// Streams text deltas to onText. Throws on abort/error.
async function streamLLM({ system, messages, signal, onText }) {
  if (PROVIDER === 'anthropic') {
    const stream = llm.messages.stream({ model: activeModel, max_tokens: 700, system, messages }, { signal });
    stream.on('text', onText);
    await stream.finalMessage();
    return;
  }
  const systemText = system.map((b) => b.text).join('\n\n');
  const run = async () => {
    // gpt-oss models think before answering. Keep that short so the first words appear fast.
    const extra = activeModel.startsWith('openai/gpt-oss') ? { reasoning_effort: 'low' } : {};
    const stream = await llm.chat.completions.create(
      { model: activeModel, max_tokens: 1500, stream: true, messages: [{ role: 'system', content: systemText }, ...messages], ...extra },
      { signal }
    );
    const filter = makeThinkFilter((t) => {
      started = true;
      onText(t);
    });
    for await (const chunk of stream) {
      const t = chunk.choices?.[0]?.delta?.content;
      if (t) filter.push(t);
    }
    filter.end();
  };

  let started = false;
  try {
    await run();
  } catch (err) {
    if (signal?.aborted) throw err;

    if (err?.status === 429 && !started) {
      // Rate limited. Groq limits each model separately, so switch to another one right now instead of waiting.
      const wait = Number(err.headers?.['retry-after'] ?? err.headers?.get?.('retry-after')) || 30;
      cooldown.set(activeModel, Date.now() + wait * 1000);
      const next = modelLocked
        ? null
        : (FALLBACKS[PROVIDER] || []).find((m) => m !== activeModel && availableModels.includes(m) && (cooldown.get(m) || 0) < Date.now());
      if (next) {
        console.warn(`Rate limit on "${activeModel}". Switching to "${next}".`);
        activeModel = next;
        return run();
      }
      throw new Error(`${PROVIDER} rate limit reached. Try again in about ${wait} seconds.`);
    }

    if (err?.status !== 404) throw err;
    // Model missing: look up what this key can use and retry once if we find a replacement.
    if (!started && (await resolveModel())) return run();
    const list = availableModels.length ? ` Models your key can use: ${availableModels.slice(0, 15).join(', ')}.` : '';
    throw new Error(`Model "${activeModel}" is not available on ${PROVIDER}.${list} Set LLM_MODEL in .env to one of them.`);
  }
}


/* ---------- photo questions (vision) ---------- */

// By default photos go to the same provider as text. To use another one (for example a free Gemini key
// when your text provider has no vision model), set VISION_PROVIDER in .env.
const VISION_PROVIDER = (process.env.VISION_PROVIDER || PROVIDER).toLowerCase();
let visionCache = null;

function pickVisionFromList() {
  const can = modelInfo.filter(
    (m) =>
      (m.input_modalities || []).includes('image') &&
      (m.output_modalities || ['text']).includes('text') &&
      !/guard|safeguard|whisper|orpheus/i.test(m.id)
  );
  const preferred = ['meta-llama/llama-4-scout-17b-16e-instruct', 'meta-llama/llama-4-maverick-17b-128e-instruct'];
  return preferred.find((id) => can.some((m) => m.id === id)) || can[0]?.id || null;
}

async function visionTarget() {
  if (visionCache) return visionCache;

  if (VISION_PROVIDER === PROVIDER) {
    let model = process.env.VISION_MODEL;
    if (!model) {
      if (PROVIDER === 'anthropic' || PROVIDER === 'gemini') model = activeModel; // these read images natively
      else {
        if (!modelInfo.length) await resolveModel();
        model = pickVisionFromList();
      }
    }
    if (!model) {
      throw new Error(
        `Your ${PROVIDER} account has no model that can read images. Add VISION_PROVIDER=gemini and GEMINI_API_KEY to .env (Gemini has a free tier), then restart.`
      );
    }
    return (visionCache = { provider: PROVIDER, client: llm, model });
  }

  const p = PRESETS[VISION_PROVIDER];
  if (!p) throw new Error(`Unknown VISION_PROVIDER "${VISION_PROVIDER}".`);
  const key = process.env.VISION_API_KEY || process.env[p.keyEnv];
  if (!key) throw new Error(`Set ${p.keyEnv} in .env to read photos with ${VISION_PROVIDER}, then restart.`);
  const baseURL = process.env.VISION_BASE_URL || p.baseURL;
  const client = VISION_PROVIDER === 'anthropic' ? new Anthropic({ apiKey: key }) : new OpenAI({ apiKey: key, baseURL, maxRetries: 0 });
  return (visionCache = { provider: VISION_PROVIDER, client, model: process.env.VISION_MODEL || p.model });
}

// Streams an answer about a photo. Returns "provider/model" for the log.
async function streamVision({ system, dataUrl, note, signal, onText }) {
  const v = await visionTarget();
  const userText = note
    ? `This is a photo of a question. Read it and answer it. The user adds: ${note}`
    : 'This is a photo of a question. Read it and answer it.';

  if (v.provider === 'anthropic') {
    const m = dataUrl.match(/^data:(image\/[\w.+-]+);base64,(.+)$/);
    const stream = v.client.messages.stream(
      {
        model: v.model,
        max_tokens: 1500,
        system,
        messages: [{ role: 'user', content: [{ type: 'image', source: { type: 'base64', media_type: m[1], data: m[2] } }, { type: 'text', text: userText }] }]
      },
      { signal }
    );
    stream.on('text', onText);
    await stream.finalMessage();
    return `${v.provider}/${v.model}`;
  }

  const systemText = system.map((b) => b.text).join('\n\n');
  const stream = await v.client.chat.completions.create(
    {
      model: v.model,
      max_tokens: 3000, // room for the model's own thinking before it answers
      stream: true,
      messages: [
        { role: 'system', content: systemText },
        { role: 'user', content: [{ type: 'text', text: userText }, { type: 'image_url', image_url: { url: dataUrl } }] }
      ]
    },
    { signal }
  );
  const filter = makeThinkFilter(onText);
  for await (const chunk of stream) {
    const t = chunk.choices?.[0]?.delta?.content;
    if (t) filter.push(t);
  }
  filter.end();
  return `${v.provider}/${v.model}`;
}

/* ---------- prompts ---------- */

const BASE_PROMPT = `You are a real-time interview copilot. The user is a candidate in a live interview and is reading your output while the interviewer is still waiting.

You receive speech-to-text of what the interviewer just said. It may contain transcription errors, trailing fragments, or small talk rather than a question. Infer the intended question.

Rules:
- Write what the candidate should say, in first person, ready to speak.
- Lead with the direct answer in the first line. No preamble, no restating the question.
- Use only facts from the candidate's resume. Never invent employers, titles, numbers, credentials or projects. If the resume has no direct experience, suggest an honest bridge from adjacent experience, or an honest "I haven't done X, but here's how I'd approach it".
- Tailor to the job description when relevant.
- If it's small talk or not a question, give one short natural reply.
- Be fast to read: short lines, no filler.`;

const STYLES = {
  auto: `Pick the format by question type:
- Behavioral ("tell me about a time..."): STAR in four short labelled lines (Situation, Task, Action, Result), with a concrete number in Result if the resume supports one.
- Technical or conceptual: direct answer first, then 3-4 bullets of key points, then one example.
- Coding or system design: approach in 2-3 bullets, then a concise code block or component list, then complexity or trade-offs.
- Everything else: 3-5 bullets, max 15 words each.
Keep non-coding answers under about 120 words.`,
  bullets: `Format: 3-5 talking-point bullets, max 15 words each. The first bullet is the direct answer. Under about 90 words.`,
  star: `Format: STAR in four short labelled lines (Situation, Task, Action, Result). Include a concrete number in Result if the resume supports one. Under about 140 words.`,
  script: `Format: a natural spoken answer of 4-6 sentences (about 30-45 seconds), first person, no bullets, no headings.`
};

function buildSystem(cfg) {
  const style = STYLES[cfg.style] ? cfg.style : 'auto';
  const context = [
    cfg.role ? `TARGET ROLE: ${cfg.role}` : '',
    `CANDIDATE RESUME:\n${cfg.resume || '(not provided)'}`,
    `JOB DESCRIPTION:\n${cfg.jd || '(not provided)'}`
  ]
    .filter(Boolean)
    .join('\n\n');

  return [
    { type: 'text', text: `${BASE_PROMPT}\n\n${STYLES[style]}` },
    // Resume + JD repeat on every call, so mark them cacheable.
    { type: 'text', text: context, cache_control: { type: 'ephemeral' } }
  ];
}


const VISION_PROMPT = `The user has photographed a question (an interview question, a written test, a coding problem, multiple choice, and so on) and needs the answer quickly.

1. Read the image carefully. Start your reply with one line in this form: "Question: <the question as you read it, shortened if it is long>".
2. Then answer it. Give the final answer first, then brief reasoning or steps. For multiple choice, name the option and give a one-line reason. For code, give a concise correct solution in a code block with a one-line note on complexity.
3. If the image is blurry, cut off, or has no question in it, say exactly what you could not read and ask for a clearer photo. Never guess missing parts.
4. Use the candidate's resume and job description only if the question is about their own background. Never invent experience.
5. Be concise. No preamble.`;

function buildVisionSystem(cfg) {
  const context = [
    cfg.role ? `TARGET ROLE: ${cfg.role}` : '',
    `CANDIDATE RESUME:\n${cfg.resume || '(not provided)'}`,
    `JOB DESCRIPTION:\n${cfg.jd || '(not provided)'}`
  ]
    .filter(Boolean)
    .join('\n\n');
  return [
    { type: 'text', text: VISION_PROMPT },
    { type: 'text', text: context, cache_control: { type: 'ephemeral' } }
  ];
}

function cleanConfig(c = {}) {
  const trim = (v) => String(v ?? '').slice(0, MAX_CONTEXT_CHARS);
  return {
    resume: trim(c.resume),
    jd: trim(c.jd),
    role: String(c.role ?? '').slice(0, 200),
    style: STYLES[c.style] ? c.style : 'auto'
  };
}

/* ---------- http ---------- */

const app = express();
app.use(express.static(path.join(__dirname, 'public')));
app.get('/health', (_req, res) => res.send('ok'));

/* --- sign in --- */

app.post('/api/login', express.json({ limit: '10kb' }), async (req, res) => {
  if (!db || !PUBLISHABLE_KEY) return res.status(503).json({ error: 'Login is not configured on the server.' });
  const email = String(req.body?.email || '').trim();
  const password = String(req.body?.password || '');
  if (!email || !password) return res.status(400).json({ error: 'Enter your email and password.' });
  const { ok, j } = await supaToken('password', { email, password });
  if (!ok) return res.status(401).json({ error: 'Wrong email or password.' });
  res.json({ access_token: j.access_token, refresh_token: j.refresh_token, expires_in: j.expires_in, email: j.user?.email });
});

app.post('/api/refresh', express.json({ limit: '10kb' }), async (req, res) => {
  if (!db || !PUBLISHABLE_KEY) return res.status(503).json({ error: 'Login is not configured on the server.' });
  const refresh_token = String(req.body?.refresh_token || '');
  if (!refresh_token) return res.status(400).json({ error: 'Missing refresh token.' });
  const { ok, j } = await supaToken('refresh_token', { refresh_token });
  if (!ok) return res.status(401).json({ error: 'Session expired. Please sign in again.' });
  res.json({ access_token: j.access_token, refresh_token: j.refresh_token, expires_in: j.expires_in });
});

/* --- each account's own resume, job description, role and style --- */

app.get('/api/profile', requireUser, async (req, res) => {
  const { data, error } = await db
    .from('profiles')
    .select('role,style,resume,jd')
    .eq('user_id', req.user.id)
    .maybeSingle();
  if (error) return res.status(500).json({ error: error.message });
  res.json({ email: req.user.email, profile: data || { role: '', style: 'auto', resume: '', jd: '' } });
});

app.put('/api/profile', requireUser, express.json({ limit: '200kb' }), async (req, res) => {
  const c = cleanConfig(req.body);
  const { error } = await db
    .from('profiles')
    .upsert({ user_id: req.user.id, role: c.role, style: c.style, resume: c.resume, jd: c.jd, updated_at: new Date().toISOString() });
  if (error) return res.status(500).json({ error: error.message });
  res.json({ ok: true });
});

/* --- saved questions: each account sees only its own --- */

app.get('/api/history', requireUser, async (req, res) => {
  const { data, error } = await db
    .from('qa_log')
    .select('*')
    .eq('user_id', req.user.id)
    .order('created_at', { ascending: false })
    .limit(300);
  if (error) return res.status(500).json({ error: error.message });
  res.json(data);
});

/* ---------- CV upload: PDF / Word / text -> plain text ---------- */

const tidy = (t) =>
  String(t || '')
    .replace(/\r/g, '')
    .replace(/[ \t]+/g, ' ')
    .replace(/ ?\n ?/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();

app.post('/api/parse-cv', requireUser, express.raw({ type: () => true, limit: '8mb' }), async (req, res) => {
  const buf = req.body;
  if (!Buffer.isBuffer(buf) || !buf.length) return res.status(400).json({ error: 'No file received.' });

  const name = decodeURIComponent(req.get('x-filename') || '').toLowerCase();
  const head = buf.subarray(0, 4).toString('latin1');

  try {
    let text = '';
    if (head.startsWith('%PDF')) {
      const pdf = await getDocumentProxy(new Uint8Array(buf));
      ({ text } = await extractText(pdf, { mergePages: true }));
    } else if (head.startsWith('PK') && name.endsWith('.docx')) {
      text = (await mammoth.extractRawText({ buffer: buf })).value;
    } else if (name.endsWith('.txt')) {
      text = buf.toString('utf8');
    } else {
      return res.status(415).json({ error: 'Unsupported file. Use a PDF, .docx or .txt file.' });
    }

    text = tidy(text);
    if (text.length < 40) {
      return res.status(422).json({ error: 'No readable text found. If this PDF is a scan or an image, paste the text instead.' });
    }
    res.json({ text: text.slice(0, MAX_CONTEXT_CHARS), truncated: text.length > MAX_CONTEXT_CHARS });
  } catch (err) {
    console.error('CV parse error:', err?.message || err);
    res.status(422).json({ error: 'Could not read that file. Try another export or paste the text.' });
  }
});


const server = http.createServer(app);
const wss = new WebSocketServer({ server, path: '/ws', maxPayload: 8 * 1024 * 1024 });

/* ---------- one session per browser connection ---------- */

wss.on('connection', (client) => {
  const s = {
    sessionId: randomUUID(),
    user: null,
    authed: false,
    config: cleanConfig(),
    speakers: 'interviewer', // 'interviewer' = interviewer speaks first, 'me' = I speak first, 'off' = no filtering
    interviewer: null, // Deepgram speaker number of the interviewer, learned automatically
    me: null,
    dg: null,
    dgReady: false,
    queue: [],
    finals: [],
    interim: '',
    history: [],
    abort: null,
    answerId: 0,
    lastFire: 0,
    lastQuestion: '',
    keepAlive: null,
    lastInterimAt: 0,
    chain: Promise.resolve()
  };

  const send = (obj) => {
    if (client.readyState === WebSocket.OPEN) client.send(JSON.stringify(obj));
  };

  /* --- Deepgram --- */

  function startDeepgram() {
    stopDeepgram();
    if (!DEEPGRAM_API_KEY) return send({ type: 'error', message: 'Server is missing DEEPGRAM_API_KEY.' });

    const params = new URLSearchParams({
      model: 'nova-3',
      language: DG_LANGUAGE,
      smart_format: 'true',
      interim_results: 'true',
      endpointing: ENDPOINT_MS,
      utterance_end_ms: '1000',
      vad_events: 'true'
    });
    if (s.speakers !== 'off') params.set('diarize_model', 'latest'); // labels each word with a speaker number

    const dg = new WebSocket(`wss://api.deepgram.com/v1/listen?${params}`, {
      headers: { Authorization: `Token ${DEEPGRAM_API_KEY}` }
    });
    s.dg = dg;

    dg.on('open', () => {
      s.dgReady = true;
      for (const chunk of s.queue) dg.send(chunk);
      s.queue = [];
      s.keepAlive = setInterval(() => {
        if (dg.readyState === WebSocket.OPEN) dg.send(JSON.stringify({ type: 'KeepAlive' }));
      }, 8000);
      send({ type: 'status', state: 'listening' });
    });

    dg.on('message', (raw) => {
      let m;
      try {
        m = JSON.parse(raw.toString());
      } catch {
        return;
      }

      if (m.type === 'Results') {
        const text = interviewerText(m.channel?.alternatives?.[0], m.is_final);
        if (text && !m.is_final) s.lastInterimAt = Date.now();
        if (m.is_final) {
          if (text) s.finals.push(text);
          s.interim = '';
        } else {
          s.interim = text;
        }
        send({ type: 'transcript', final: s.finals.join(' '), interim: s.interim });
        if (m.speech_final && s.finals.length) fireQuestion(false);
      } else if (m.type === 'UtteranceEnd') {
        if (s.finals.length) fireQuestion(false);
      }
    });

    dg.on('error', (err) => {
      send({ type: 'error', message: `Speech-to-text error: ${err.message}` });
    });

    dg.on('close', () => {
      s.dgReady = false;
      clearInterval(s.keepAlive);
      send({ type: 'status', state: 'idle' });
    });
  }

  function stopDeepgram() {
    clearInterval(s.keepAlive);
    s.dgReady = false;
    s.queue = [];
    if (s.dg) {
      try {
        if (s.dg.readyState === WebSocket.OPEN) s.dg.send(JSON.stringify({ type: 'CloseStream' }));
        s.dg.close();
      } catch {}
      s.dg = null;
    }
  }

  function forwardAudio(chunk) {
    if (s.dg && s.dgReady && s.dg.readyState === WebSocket.OPEN) s.dg.send(chunk);
    else if (s.dg && s.queue.length < 100) s.queue.push(chunk);
  }

  /* --- keep only the interviewer's words --- */

  // The interviewer is learned automatically: either the first voice heard,
  // or (if the candidate speaks first) the first voice that is not the candidate's.
  function interviewerText(alt, isFinal) {
    const full = (alt?.transcript || '').trim();
    const words = alt?.words;
    if (s.speakers === 'off' || !words?.length || words[0].speaker === undefined) return full;

    // Live speaker labels can flip for a word or two inside one sentence, so judge the
    // whole result by whichever voice has the most words, instead of dropping single words.
    const counts = new Map();
    for (const w of words) counts.set(w.speaker, (counts.get(w.speaker) || 0) + 1);
    const top = [...counts.entries()].sort((a, b) => b[1] - a[1])[0][0];

    if (isFinal && s.interviewer === null) {
      if (s.speakers === 'interviewer') s.interviewer = top;
      else if (s.me === null) s.me = top;
      else if (top !== s.me) s.interviewer = top;
      if (s.interviewer !== null) console.log(`Interviewer voice learned: speaker ${s.interviewer}`);
    }
    if (s.interviewer === null) return s.speakers === 'interviewer' ? full : '';
    return (counts.get(s.interviewer) || 0) * 2 >= words.length ? full : '';
  }

  /* --- question detection --- */

  function fireQuestion(force) {
    let q = s.finals.join(' ').trim();
    if (!q && force) q = s.interim.trim();
    if (!q) return false;
    // Ignore tiny fragments ("okay", "right") unless the user forced it.
    if (!force && q.split(/\s+/).length < 3) return false;

    s.finals = [];
    s.interim = '';
    send({ type: 'transcript', final: '', interim: '' });

    // If the interviewer kept talking right after we started answering, merge and restart.
    const now = Date.now();
    if (s.abort && now - s.lastFire < 2500 && s.lastQuestion) q = `${s.lastQuestion} ${q}`;
    s.lastFire = now;
    s.lastQuestion = q;

    answer(q);
    return true;
  }

  /* --- LLM answer --- */

  async function answer(question, source = 'audio', image = null, note = '') {
    if (s.abort) s.abort.abort();
    const ac = new AbortController();
    s.abort = ac;
    const id = ++s.answerId;
    const t0 = Date.now();

    send({ type: 'answer_start', id, question, image: Boolean(image) });
    let full = '';
    let tFirst = 0;
    // How long we waited, after the last live word, to be sure the question had ended.
    const pauseMs = source === 'audio' && s.lastInterimAt ? t0 - s.lastInterimAt : 0;
    const onText = (t) => {
      if (!tFirst) tFirst = Date.now();
      full += t;
      send({ type: 'answer_delta', id, text: t });
    };

    try {
      let modelLabel = `${PROVIDER}/${activeModel}`;
      if (image) {
        modelLabel = await streamVision({ system: buildVisionSystem(s.config), dataUrl: image, note, signal: ac.signal, onText });
      } else {
        await streamLLM({
          system: buildSystem(s.config),
          messages: [...s.history, { role: 'user', content: question }],
          signal: ac.signal,
          onText
        });
        modelLabel = `${PROVIDER}/${activeModel}`; // may have changed if a rate limit made us switch
      }

      // For a photo, the model starts with "Question: ..." (what it read). Save that as the question.
      let savedQuestion = question;
      if (image) {
        const m = full.match(/^\s*\**Question:?\**\s*(.+)$/im);
        savedQuestion = (m ? m[1].trim() : 'Photo question').slice(0, 500);
      }

      s.history.push(
        { role: 'user', content: image ? `[Photo of a question] ${savedQuestion}` : question },
        { role: 'assistant', content: full }
      );
      s.history = s.history.slice(-8); // keep the last 4 exchanges for follow-ups
      const timing = { pause_ms: pauseMs, first_ms: tFirst ? tFirst - t0 : null, total_ms: Date.now() - t0 };
      console.log(`[answer] ${source}: waited ${pauseMs}ms for the question to end, first words after ${timing.first_ms}ms, done in ${timing.total_ms}ms (${modelLabel})`);
      send({ type: 'answer_end', id, timing });

      // Not awaited, so a slow database never delays the answer.
      saveQA({
        user_id: s.user?.id || null,
        session_id: s.sessionId,
        role: s.config.role || null,
        source,
        question: savedQuestion,
        answer: full,
        model: modelLabel,
        latency_ms: Date.now() - t0
      });
    } catch (err) {
      if (ac.signal.aborted) return; // replaced or stopped on purpose
      console.error('LLM error:', err?.message || err);
      let msg = err?.message || 'unknown error';
      if (err?.status === 429 && !/rate limit reached/i.test(msg)) msg = 'Rate limit reached. Wait a few seconds and try again.';
      if (image && /image|vision|multimodal|modalit/i.test(msg) && !/VISION_PROVIDER/.test(msg)) {
        msg += ' This model may not read images. Set VISION_PROVIDER=gemini in .env, or VISION_MODEL to a model that accepts images.';
      }
      send({ type: 'error', message: `Answer failed: ${msg}` });
      send({ type: 'answer_end', id });
    } finally {
      if (s.abort === ac) s.abort = null;
    }
  }

  /* --- client messages (handled one at a time, in order) --- */

  async function handle(data, isBinary) {
    if (isBinary) {
      if (s.authed) forwardAudio(data);
      return;
    }

    let msg;
    try {
      msg = JSON.parse(data.toString());
    } catch {
      return;
    }

    if (msg.type === 'start') {
      const user = await userFromToken(msg.token);
      if (!user) {
        send({ type: 'error', message: 'Please sign in again.', fatal: true, signin: true });
        return;
      }
      s.user = user;
      s.authed = true;
      s.config = cleanConfig(msg.config);
      s.speakers = ['interviewer', 'me', 'off'].includes(msg.speakers) ? msg.speakers : 'interviewer';
      s.interviewer = null;
      s.me = null;
      s.history = [];
      if (msg.audio !== false) {
        send({ type: 'status', state: 'connecting' });
        startDeepgram();
      } else {
        send({ type: 'status', state: 'text-only' });
      }
      return;
    }

    if (!s.authed) return;

    switch (msg.type) {
      case 'config':
        s.config = cleanConfig(msg.config);
        break;
      case 'answer_now':
        if (!fireQuestion(true)) send({ type: 'error', message: 'Nothing heard yet to answer.' });
        break;
      case 'ask': {
        const text = String(msg.text || '').trim().slice(0, 2000);
        if (text) {
          s.lastFire = 0;
          s.lastQuestion = text;
          answer(text, 'typed');
        }
        break;
      }
      case 'ask_image': {
        const img = String(msg.image || '');
        if (!/^data:image\/(jpeg|png|webp);base64,/.test(img) || img.length > 7_000_000) {
          send({ type: 'error', message: 'That image could not be used. Try a clearer or smaller photo.' });
          break;
        }
        s.lastFire = 0;
        s.lastQuestion = '';
        answer('Photo question', 'photo', img, String(msg.note || '').trim().slice(0, 300));
        break;
      }
      case 'stop_answer':
        if (s.abort) {
          s.abort.abort();
          s.abort = null;
          send({ type: 'answer_end', id: s.answerId });
        }
        break;
      case 'stop':
        stopDeepgram();
        if (s.abort) s.abort.abort();
        s.abort = null;
        s.finals = [];
        s.interim = '';
        s.interviewer = null;
        s.me = null;
        send({ type: 'status', state: 'idle' });
        break;
    }
  }

  client.on('message', (data, isBinary) => {
    s.chain = s.chain
      .then(() => handle(data, isBinary))
      .catch((err) => console.error('Message error:', err?.message || err));
  });

  client.on('close', () => {
    stopDeepgram();
    if (s.abort) s.abort.abort();
  });
});

server.listen(PORT, async () => {
  console.log(`Interview copilot running on http://localhost:${PORT}`);
  await resolveModel();
  console.log(`LLM: ${PROVIDER} / ${activeModel}`);
});