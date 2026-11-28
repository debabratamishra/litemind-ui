import type { ChatMessage, Model, RagFile, RagStatusResponse, MemoryRecord } from '@/lib/types';

/**
 * Frontend API client for the FastAPI backend.
 *
 * Client-side fetch calls use relative paths so requests always stay
 * same-origin and are routed correctly by the Next.js layer:
 *   - Rewrites (next.config.ts) proxy non-streaming /api/* calls to the backend
 *   - App Router route handlers (src/app/api/**) proxy streaming calls with
 *     chunk-by-chunk forwarding via backend-proxy.ts
 *
 * The NEXT_PUBLIC_API_URL env var is used server-side only
 * (next.config.ts rewrites, backend-proxy.ts) — it must NOT be embedded
 * in client-side fetch URLs, because in Docker mode it resolves to an
 * internal container hostname (e.g. http://backend:8000) that the browser
 * cannot reach.
 */

const API_BASE = ''

// ─── Request shapes ──────────────────────────────────────────────────────────

export interface ChatStreamRequest {
  message: string;
  model?: string;
  backend?: string;
  api_key?: string | null;
  api_base?: string | null;
  temperature?: number;
  max_tokens?: number;
  top_p?: number;
  frequency_penalty?: number;
  repetition_penalty?: number;
  top_k?: number;
  min_p?: number;
  seed?: number | null;
  stop?: string[] | null;
  session_id?: string;
  conversation_history?: ChatMessage[] | null;
  use_web_search?: boolean;
  serp_api_key?: string | null;
  is_voice_mode?: boolean;
  enable_generative_ui?: boolean;
  stream?: boolean;
}

export interface RAGQueryRequest {
  query: string;
  model?: string;
  session_id?: string;
  temperature?: number;
  max_tokens?: number;
  top_p?: number;
  frequency_penalty?: number;
  repetition_penalty?: number;
  min_p?: number;
  seed?: number | null;
  stop?: string[] | null;
  /** Number of results to retrieve; mapped to the backend's `n_results`. */
  top_k?: number;
  /** When true, the backend uses hybrid BM25 + semantic retrieval. */
  use_hybrid_search?: boolean;
  /** When true, routes the query through the multi-agent (CrewAI) RAG skill. */
  use_multi_agent?: boolean;
}

// ─── Low-level streaming helpers ───────────────────────────────────────────────

async function* streamSSE(response: Response): AsyncGenerator<string> {
  const reader = response.body?.getReader();
  if (!reader) throw new Error('Response body is not readable');
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sep: number;
    while ((sep = buffer.indexOf('\n\n')) !== -1) {
      const event = buffer.slice(0, sep);
      buffer = buffer.slice(sep + 2);

      const dataLine = event
        .split('\n')
        .find((line) => line.startsWith('data:'));
      if (!dataLine) continue;

      const payload = dataLine.slice(5).trim();
      if (!payload) continue;

      let obj: { chunk?: string; error?: string };
      try {
        obj = JSON.parse(payload);
      } catch {
        // Ignore keep-alive / malformed frames.
        continue;
      }
      if (obj.error) throw new Error(obj.error);
      if (obj.chunk !== undefined) yield obj.chunk;
    }
  }
}

async function* streamText(response: Response): AsyncGenerator<string> {
  const reader = response.body?.getReader();
  if (!reader) throw new Error('Response body is not readable');
  const decoder = new TextDecoder();
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    yield decoder.decode(value, { stream: true });
  }
}

async function postJSON(path: string, body: unknown, signal?: AbortSignal): Promise<Response> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
    credentials: 'include',
    cache: 'no-store',
  });
  return res;
}

// ─── Streaming chat / web search / RAG ──────────────────────────────────────────

/** Stream a chat completion. The backend returns SSE frames; yields text chunks. */
export async function* streamChat(
  request: ChatStreamRequest,
  signal?: AbortSignal,
): AsyncGenerator<string> {
  const res = await postJSON('/api/chat/stream', request, signal);
  if (!res.ok) throw new Error(await errorText(res));
  yield* streamSSE(res);
}

/** Stream a web-search chat completion. The backend returns plain text. */
export async function* streamWebSearch(
  request: ChatStreamRequest,
  signal?: AbortSignal,
): AsyncGenerator<string> {
  const res = await postJSON('/api/chat/web-search', request, signal);
  if (!res.ok) throw new Error(await errorText(res));
  yield* streamText(res);
}

/** Stream a RAG query. The backend returns plain text (with a citation frame). */
export async function* streamRagQuery(
  request: RAGQueryRequest,
  signal?: AbortSignal,
): AsyncGenerator<string> {
  const body = {
    query: request.query,
    model: request.model,
    session_id: request.session_id,
    temperature: request.temperature,
    max_tokens: request.max_tokens,
    top_p: request.top_p,
    frequency_penalty: request.frequency_penalty,
    repetition_penalty: request.repetition_penalty,
    min_p: request.min_p,
    seed: request.seed,
    stop: request.stop,
    n_results: request.top_k,
    use_hybrid_search: request.use_hybrid_search,
    use_multi_agent: request.use_multi_agent,
  };
  const res = await postJSON('/api/rag/query', body, signal);
  if (!res.ok) throw new Error(await errorText(res));
  yield* streamText(res);
}

// ─── REST endpoints ─────────────────────────────────────────────────────────────

export async function getRagFiles(): Promise<{ files: RagFile[] }> {
  const res = await fetch(`${API_BASE}/api/rag/files`, { credentials: 'include', cache: 'no-store' });
  if (!res.ok) throw new Error(await errorText(res));
  return (await res.json()) as { files: RagFile[] };
}

export async function getRagStatus(): Promise<RagStatusResponse> {
  const res = await fetch(`${API_BASE}/api/rag/status`, { credentials: 'include', cache: 'no-store' });
  if (!res.ok) throw new Error(await errorText(res));
  return (await res.json()) as RagStatusResponse;
}

export async function deleteRagFile(filename: string): Promise<void> {
  const res = await fetch(
    `${API_BASE}/api/rag/files/${encodeURIComponent(filename)}`,
    { method: 'DELETE', credentials: 'include', cache: 'no-store' },
  );
  if (!res.ok) throw new Error(await errorText(res));
}

export async function resetRag(): Promise<{ status: string; message: string; files_removed: number }> {
  const res = await fetch(`${API_BASE}/api/rag/reset`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    credentials: 'include',
    cache: 'no-store',
  });
  if (!res.ok) throw new Error(await errorText(res));
  return (await res.json()) as { status: string; message: string; files_removed: number };
}

export async function getEnhancedModels(): Promise<{
  local_models: Model[];
  cloud_models: Model[];
}> {
  const res = await fetch(`${API_BASE}/models/enhanced`, { credentials: 'include', cache: 'no-store' });
  if (!res.ok) throw new Error(await errorText(res));
  return (await res.json()) as { local_models: Model[]; cloud_models: Model[] };
}

export async function checkSerpStatus(apiKey: string | null): Promise<{ status: string; message: string }> {
  const res = await postJSON('/api/chat/serp-status', { serp_api_key: apiKey ?? null });
  if (!res.ok) throw new Error(await errorText(res));
  return (await res.json()) as { status: string; message: string };
}

export async function checkRagDuplicate(body: { filename: string }): Promise<{ is_duplicate: boolean; reason?: string }> {
  const res = await postJSON('/api/rag/check-duplicates', body);
  if (!res.ok) throw new Error(await errorText(res));
  return (await res.json()) as { is_duplicate: boolean; reason?: string };
}

export async function uploadRagFile(file: File): Promise<unknown> {
  const form = new FormData();
  form.append('files', file);
  // Chunk size comes from the saved RAG config (Settings → RAG); fall back to
  // the backend default when the config cannot be read.
  let chunkSize = 500;
  try {
    chunkSize = (await getRagConfig()).chunk_size || 500;
  } catch {
    /* use default */
  }
  form.append('chunk_size', String(chunkSize));

  const res = await fetch(`${API_BASE}/api/rag/upload`, {
    method: 'POST',
    body: form,
    credentials: 'include',
    cache: 'no-store',
  });
  if (!res.ok) throw new Error(await errorText(res));
  return (await res.json()) as unknown;
}

// ─── User memory (personalization) ───────────────────────────────────────

export async function getMemories(): Promise<MemoryRecord[]> {
  const res = await fetch(`${API_BASE}/api/memory`, { credentials: 'include', cache: 'no-store' });
  if (!res.ok) throw new Error(`Failed to load memories: ${res.status}`);
  return res.json();
}

export async function addMemory(content: string): Promise<MemoryRecord> {
  const res = await fetch(`${API_BASE}/api/memory`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    credentials: 'include',
    body: JSON.stringify({ content }),
  });
  if (!res.ok) throw new Error(`Failed to add memory: ${res.status}`);
  return res.json();
}

export async function updateMemory(id: string, content: string): Promise<void> {
  const res = await fetch(`${API_BASE}/api/memory/${id}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    credentials: 'include',
    body: JSON.stringify({ content }),
  });
  if (!res.ok) throw new Error(`Failed to update memory: ${res.status}`);
}

export async function deleteMemory(id: string): Promise<void> {
  const res = await fetch(`${API_BASE}/api/memory/${id}`, {
    method: 'DELETE',
    credentials: 'include',
  });
  if (!res.ok) throw new Error(`Failed to delete memory: ${res.status}`);
}

export async function clearMemories(): Promise<{ deleted: number }> {
  const res = await fetch(`${API_BASE}/api/memory/clear`, {
    method: 'POST',
    credentials: 'include',
  });
  if (!res.ok) throw new Error(`Failed to clear memories: ${res.status}`);
  return res.json();
}

// ─── Provider API keys (encrypted vault) ─────────────────────────────────────

export interface ApiKeyRecord {
  id: string;
  kind: string;
  provider: string;
  label: string;
  updated_at: string;
  configured: boolean;
}

export interface ProviderTestResult {
  ok: boolean;
  latency_ms?: number;
  error?: string;
}

export async function getApiKeys(): Promise<ApiKeyRecord[]> {
  const res = await fetch(`${API_BASE}/api/keys`, { credentials: 'include', cache: 'no-store' });
  if (!res.ok) throw new Error(`Failed to load API keys: ${res.status}`);
  return res.json();
}

async function putJSON(path: string, body: unknown, signal?: AbortSignal): Promise<Response> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
    credentials: 'include',
    cache: 'no-store',
  });
  return res;
}

export async function saveApiKey(input: {
  kind: string;
  provider: string;
  label: string;
  value: string;
}): Promise<ApiKeyRecord> {
  const res = await putJSON('/api/keys', input);
  if (!res.ok) throw new Error(await errorText(res));
  return res.json();
}

export async function deleteApiKey(id: string): Promise<void> {
  const res = await fetch(`${API_BASE}/api/keys/${encodeURIComponent(id)}`, {
    method: 'DELETE',
    credentials: 'include',
    cache: 'no-store',
  });
  if (!res.ok) throw new Error(`Failed to delete API key: ${res.status}`);
}

export async function testProvider(capability: string): Promise<ProviderTestResult> {
  const res = await postJSON('/api/kernel/providers/test', { capability });
  if (!res.ok) throw new Error(await errorText(res));
  return res.json();
}

export type VoiceProvider = 'elevenlabs' | 'sarvam';

export interface RagConfig {
  provider: string;
  embedding_model: string;
  chunk_size: number;
}

/** GET /api/rag/config — current embedding configuration. */
export async function getRagConfig(): Promise<RagConfig> {
  const res = await fetch(`${API_BASE}/api/rag/config`, { cache: 'no-store' });
  if (!res.ok) throw new Error(`Failed to load RAG config: ${res.status}`);
  return res.json();
}

/** POST /api/rag/save_config — persist embedding provider/model/chunk size. */
export async function saveRagConfig(config: RagConfig): Promise<void> {
  const res = await postJSON('/api/rag/save_config', config);
  if (!res.ok) throw new Error(await errorText(res));
}

export interface ProviderStatus {
  provider: string;
  configured: boolean;
  model: string;
}

/** GET /api/kernel/providers — per-capability provider the backend resolved. */
export async function getProviderStatus(): Promise<Record<string, ProviderStatus>> {
  const res = await fetch(`${API_BASE}/api/kernel/providers`, { cache: 'no-store' });
  if (!res.ok) throw new Error(`Failed to load provider status: ${res.status}`);
  return res.json();
}

/**
 * Which realtime voice provider to use.
 *
 * An explicit user choice always wins. When the user has not chosen (null /
 * undefined) the backend's resolution decides, because only the backend can see
 * which providers actually have credentials in the vault — defaulting to
 * ElevenLabs here fails the first voice attempt after saving only Sarvam keys.
 */
export function resolveVoiceProvider(
  setting: VoiceProvider | null | undefined,
  status: Record<string, ProviderStatus> | undefined,
): VoiceProvider {
  if (setting === 'elevenlabs' || setting === 'sarvam') return setting;
  const resolved = status?.voice;
  if (resolved?.configured && (resolved.provider === 'sarvam' || resolved.provider === 'elevenlabs')) {
    return resolved.provider;
  }
  return 'elevenlabs';
}

export interface VoiceSessionResponse {
  signed_url: string;
  agent_id: string;
}

export async function getVoiceSession(agentId?: string, apiKey?: string): Promise<VoiceSessionResponse> {
  const body: Record<string, string> = {};
  if (agentId) body.agent_id = agentId;
  if (apiKey) body.api_key = apiKey;
  const res = await postJSON('/api/voice/session', body);
  if (!res.ok) throw new Error(await errorText(res));
  return res.json();
}

export interface SarvamSessionResponse {
  api_key: string;
  org_id: string;
  workspace_id: string;
  app_id: string;
}

export async function getSarvamSession(overrides?: {
  apiKey?: string;
  orgId?: string;
  workspaceId?: string;
  appId?: string;
}): Promise<SarvamSessionResponse> {
  const body: Record<string, string> = {};
  if (overrides?.apiKey) body.api_key = overrides.apiKey;
  if (overrides?.orgId) body.org_id = overrides.orgId;
  if (overrides?.workspaceId) body.workspace_id = overrides.workspaceId;
  if (overrides?.appId) body.app_id = overrides.appId;
  const res = await postJSON('/api/voice/sarvam-session', body);
  if (!res.ok) throw new Error(await errorText(res));
  return res.json();
}

// ─── Error extraction ───────────────────────────────────────────────────────────

async function errorText(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === 'string') return data.detail;
    if (typeof data?.error === 'string') return data.error;
    if (typeof data?.message === 'string') return data.message;
  } catch {
    /* fall through to status text */
  }
  return `${res.status} ${res.statusText}`;
}
