'use client';

import * as React from 'react';
import Link from 'next/link';
import { X, RotateCcw, CheckCircle2, XCircle, Loader2, ShieldCheck, Shuffle } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Slider } from '@/components/ui/slider';
import { Separator } from '@/components/ui/separator';
import { Switch } from '@/components/ui/switch';
import { ScrollArea } from '@/components/ui/scroll-area';
import {
  Dialog,
  DialogContent,
  DialogTitle,
} from '@/components/ui/dialog';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { KnowledgeBaseSection } from '@/components/knowledge-base';
import { useAppStore } from '@/lib/store';
import {
  getEnhancedModels,
  checkSerpStatus,
  getMemories,
  addMemory,
  updateMemory,
  deleteMemory,
  clearMemories,
  getApiKeys,
  getRagConfig,
  saveRagConfig,
} from '@/lib/api';
import { cn } from '@/lib/utils';
import type { Model, BackendType, MemoryRecord } from '@/lib/types';

function Section({
  title,
  action,
  children,
}: {
  title: string;
  action?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <section className="space-y-3">
      <div className="flex items-center justify-between">
        <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
          {title}
        </h3>
        {action}
      </div>
      {children}
    </section>
  );
}

function SliderField({
  id,
  label,
  value,
  display,
  min,
  max,
  step,
  onChange,
  hint,
}: {
  id: string;
  label: string;
  value: number;
  display: string;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  hint?: string;
}) {
  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <Label htmlFor={id} className="text-xs">
          {label}
        </Label>
        <span className="text-xs font-mono text-muted-foreground">{display}</span>
      </div>
      <Slider
        id={id}
        min={min}
        max={max}
        step={step}
        value={[value]}
        onValueChange={(v) => onChange(Array.isArray(v) ? (v[0] as number) : (v as number))}
        aria-label={label}
      />
      {hint && <p className="text-[11px] leading-snug text-muted-foreground">{hint}</p>}
    </div>
  );
}

const GENERATION_DEFAULTS = {
  temperature: 0.7,
  maxTokens: 2048,
  topP: 0.9,
  topK: 40,
  minP: 0.0,
  frequencyPenalty: 0,
  repetitionPenalty: 1.0,
  seed: null,
  stopSequences: '',
} as const;

const EMBEDDING_PROVIDERS = ['ollama', 'openrouter', 'nvidia_nim'] as const;

export function RagSettings({ onClose }: { onClose: () => void }) {
  const [provider, setProvider] = React.useState<string>('ollama');
  const [model, setModel] = React.useState('');
  const [chunkSize, setChunkSize] = React.useState('500');
  const [status, setStatus] = React.useState<string | null>(null);
  const [saving, setSaving] = React.useState(false);

  React.useEffect(() => {
    let cancelled = false;
    getRagConfig()
      .then((cfg) => {
        if (cancelled) return;
        setProvider(cfg.provider);
        setModel(cfg.embedding_model);
        setChunkSize(String(cfg.chunk_size));
      })
      .catch(() => { /* keep defaults — saving still works */ });
    return () => { cancelled = true; };
  }, []);

  const save = async () => {
    setSaving(true);
    setStatus(null);
    try {
      await saveRagConfig({
        provider,
        embedding_model: model.trim(),
        chunk_size: Number(chunkSize) || 500,
      });
      setStatus('Saved');
    } catch (e) {
      setStatus(e instanceof Error ? e.message : 'Save failed');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-3">
      <p className="text-[11px] leading-snug text-muted-foreground">
        Embeddings index your knowledge base. Ollama runs locally; the cloud providers need a key in{' '}
        <Link href="/settings/providers" className="text-primary hover:underline" onClick={onClose}>
          Providers
        </Link>
        .
      </p>
      <div className="space-y-1.5">
        <Label className="text-xs">Embedding provider</Label>
        <Select value={provider} onValueChange={(v) => v && setProvider(v)}>
          <SelectTrigger className="h-8 text-xs"><SelectValue /></SelectTrigger>
          <SelectContent>
            {EMBEDDING_PROVIDERS.map((p) => (
              <SelectItem key={p} value={p} className="text-xs">{p}</SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
      <div className="space-y-1.5">
        <Label className="text-xs">Model</Label>
        <Input
          value={model}
          onChange={(e) => setModel(e.target.value)}
          placeholder="snowflake-arctic-embed2:latest"
          className="h-8 text-xs"
        />
      </div>
      <div className="space-y-1.5">
        <Label className="text-xs">Chunk size</Label>
        <Input
          type="number"
          min={100}
          value={chunkSize}
          onChange={(e) => setChunkSize(e.target.value)}
          className="h-8 text-xs"
        />
      </div>
      <div className="flex items-center gap-2">
        <Button size="sm" variant="outline" className="h-7 text-xs" onClick={save} disabled={saving}>
          {saving && <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
          Save
        </Button>
        {status && <span className="text-[11px] text-muted-foreground">{status}</span>}
      </div>
    </div>
  );
}

export function MemorySettings() {
  const [memories, setMemories] = React.useState<MemoryRecord[]>([]);
  const [draft, setDraft] = React.useState('');
  const [error, setError] = React.useState<string | null>(null);

  React.useEffect(() => {
    let cancelled = false;
    getMemories()
      .then((ms) => { if (!cancelled) setMemories(ms); })
      .catch(() => { if (!cancelled) setError('Could not load memories'); });
    return () => { cancelled = true; };
  }, []);

  const onAdd = async () => {
    const content = draft.trim();
    if (!content) return;
    try {
      const created = await addMemory(content);
      setMemories((ms) => [created, ...ms]);
      setDraft('');
      setError(null);
    } catch {
      setError('Could not add memory');
    }
  };

  const onDelete = async (id: string) => {
    try {
      await deleteMemory(id);
      setMemories((ms) => ms.filter((m) => m.id !== id));
      setError(null);
    } catch {
      setError('Could not delete memory');
    }
  };

  const onClearAll = async () => {
    if (!confirm('Delete all saved memories?')) return;
    try {
      await clearMemories();
      setMemories([]);
      setError(null);
    } catch {
      setError('Could not clear memories');
    }
  };

  const onEdit = async (id: string, content: string) => {
    const next = prompt('Edit memory', content);
    if (next === null || !next.trim() || next === content) return;
    try {
      await updateMemory(id, next.trim());
      setMemories((ms) => ms.map((m) => (m.id === id ? { ...m, content: next.trim() } : m)));
      setError(null);
    } catch {
      setError('Could not update memory');
    }
  };

  return (
    <div className="space-y-2">
      {error && <p className="text-xs text-destructive">{error}</p>}
      {memories.length === 0 ? (
        <p className="text-xs text-muted-foreground">
          Nothing remembered yet. Facts you share in chat are saved here automatically.
        </p>
      ) : (
        <ul className="space-y-1">
          {memories.map((m) => (
            <li
              key={m.id}
              className="flex items-start justify-between gap-2 rounded border px-2 py-1.5 text-sm"
            >
              <span>{m.content}</span>
              <span className="flex shrink-0 gap-1">
                <Button variant="ghost" size="sm" onClick={() => onEdit(m.id, m.content)}>Edit</Button>
                <Button variant="ghost" size="sm" onClick={() => onDelete(m.id)}>Delete</Button>
              </span>
            </li>
          ))}
        </ul>
      )}
      <div className="flex gap-2">
        <Input
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          placeholder="Add a memory…"
          aria-label="Add a memory"
          onKeyDown={(e) => { if (e.key === 'Enter') void onAdd(); }}
        />
        <Button size="sm" onClick={() => void onAdd()}>Add</Button>
      </div>
      {memories.length > 0 && (
        <Button variant="outline" size="sm" onClick={() => void onClearAll()}>Clear all</Button>
      )}
    </div>
  );
}

export function SettingsPanel({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  const { settings, setSettings } = useAppStore();
  const [localModels, setLocalModels] = React.useState<Model[]>([]);
  const [cloudModels, setCloudModels] = React.useState<Model[]>([]);
  const [serpStatus, setSerpStatus] = React.useState<{ status: string; message: string } | null>(null);
  const [checking, setChecking] = React.useState(false);
  // Which voice providers have credentials saved in the vault.
  const [configuredVoiceProviders, setConfiguredVoiceProviders] = React.useState<Set<string>>(new Set());

  React.useEffect(() => {
    getEnhancedModels()
      .then((r) => {
        setLocalModels(r.local_models ?? []);
        setCloudModels(r.cloud_models ?? []);
      })
      .catch(() => {
        setLocalModels([]);
        setCloudModels([]);
      });
  }, []);

  // Detect which voice providers have credentials when the panel opens.
  React.useEffect(() => {
    if (!open) return;
    getApiKeys()
      .then((rows) => {
        const voiceProviders = new Set(
          rows
            .filter((r) => r.kind === 'voice' && (r.provider === 'elevenlabs' || r.provider === 'sarvam'))
            .map((r) => r.provider),
        );
        // ElevenLabs also stores its key under stt/tts kinds — count those too.
        rows
          .filter((r) => (r.kind === 'stt' || r.kind === 'tts') && r.provider === 'elevenlabs')
          .forEach(() => voiceProviders.add('elevenlabs'));
        setConfiguredVoiceProviders(voiceProviders);
        // Auto-select the only configured provider if it differs from current setting.
        if (voiceProviders.size === 1) {
          const only = [...voiceProviders][0] as 'elevenlabs' | 'sarvam';
          setSettings({ voiceProvider: only });
        }
      })
      .catch(() => { /* non-fatal — selector just won't appear */ });
  }, [open, setSettings]);

  const resetGeneration = () => setSettings({ ...GENERATION_DEFAULTS });

  const checkStatus = async () => {
    setChecking(true);
    try {
      const res = await checkSerpStatus(settings.serpApiKey);
      setSerpStatus(res);
    } catch (e) {
      setSerpStatus({ status: 'error', message: e instanceof Error ? e.message : 'Check failed' });
    } finally {
      setChecking(false);
    }
  };

  const serpStatusColor =
    serpStatus?.status === 'valid'
      ? 'text-emerald-600 dark:text-emerald-400'
      : 'text-destructive';
  const SerpStatusIcon =
    serpStatus?.status === 'valid' ? CheckCircle2 : serpStatus ? XCircle : ShieldCheck;

  const isOllama = settings.backend === 'ollama';
  const needsApiKey = settings.backend === 'openrouter' || settings.backend === 'nvidia_nim';
  const allOllama = [
    ...localModels.map((m) => ({ ...m, is_local: true as const })),
    ...cloudModels.map((m) => ({ ...m, is_local: false as const })),
  ];

  return (
    <Dialog open={open} onOpenChange={(o) => !o && onClose()}>
      <DialogContent
        showCloseButton={false}
        className="left-0 top-0 translate-x-0 translate-y-0 h-full max-w-sm w-full rounded-none border-r border-border p-0 gap-0 flex flex-col data-[state=closed]:slide-out-to-left data-[state=open]:slide-in-from-left"
      >
        <div className="flex items-center justify-between border-b border-border px-4 py-3 shrink-0">
          <DialogTitle className="text-sm font-semibold">Settings</DialogTitle>
          <Button
            variant="ghost"
            size="icon"
            onClick={onClose}
            aria-label="Close settings"
            className="h-7 w-7"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </Button>
        </div>

        <ScrollArea className="flex-1 min-h-0">
          <div className="space-y-6 p-4">

            {/* ── Models ──────────────────────────────────────────────────── */}
            <Section title="Models">
              <div className="space-y-2">
                <Label htmlFor="set-backend" className="text-xs">Backend</Label>
                <Select
                  value={settings.backend}
                  onValueChange={(v) => v && setSettings({ backend: v as BackendType, model: '' })}
                >
                  <SelectTrigger id="set-backend" className="h-8 text-sm">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="ollama">🖥️ Ollama (local)</SelectItem>
                    <SelectItem value="openrouter">☁️ OpenRouter</SelectItem>
                    <SelectItem value="nvidia_nim">⚡ Nvidia NIM</SelectItem>
                  </SelectContent>
                </Select>
              </div>

              {/* Ollama URL — only relevant when Ollama is selected */}
              {isOllama && (
                <div className="space-y-2">
                  <Label htmlFor="set-ollama" className="text-xs">Ollama URL</Label>
                  <Input
                    id="set-ollama"
                    placeholder="http://localhost:11434"
                    value={settings.ollamaUrl ?? ''}
                    onChange={(e) => setSettings({ ollamaUrl: e.target.value })}
                    className="h-8 text-sm"
                  />
                </div>
              )}

              {/* API key — only for cloud backends; persistent key belongs in Providers */}
              {needsApiKey && (
                <div className="space-y-2">
                  <Label htmlFor="set-key" className="text-xs">
                    {settings.backend === 'openrouter' ? 'OpenRouter API key' : 'Nvidia NIM API key'}
                  </Label>
                  <Input
                    id="set-key"
                    type="password"
                    placeholder={settings.backend === 'openrouter' ? 'sk-or-…' : 'nvapi-…'}
                    value={settings.apiKey ?? ''}
                    onChange={(e) => setSettings({ apiKey: e.target.value })}
                    className="h-8 text-sm"
                  />
                </div>
              )}

              <div className="space-y-2">
                <Label htmlFor={isOllama ? 'set-model-sel' : 'set-model-in'} className="text-xs">
                  Model
                </Label>
                {isOllama ? (
                  <Select value={settings.model} onValueChange={(v) => v && setSettings({ model: v })}>
                    <SelectTrigger id="set-model-sel" className="h-8 text-sm">
                      <SelectValue placeholder={allOllama.length ? 'Select model…' : 'No models'} />
                    </SelectTrigger>
                    <SelectContent>
                      {allOllama.length === 0 ? (
                        <SelectItem value="__none__" disabled>Ollama unreachable</SelectItem>
                      ) : (
                        allOllama.map((m) => (
                          <SelectItem key={m.name} value={m.name} className="text-sm">
                            {m.is_local ? '🟢 ' : '☁️ '}{m.name}
                          </SelectItem>
                        ))
                      )}
                    </SelectContent>
                  </Select>
                ) : (
                  <Input
                    id="set-model-in"
                    type="text"
                    placeholder={
                      settings.backend === 'openrouter' ? 'e.g. openai/gpt-4o' : 'e.g. meta/llama3-70b'
                    }
                    value={settings.model}
                    onChange={(e) => setSettings({ model: e.target.value })}
                    className="h-8 text-sm font-mono"
                  />
                )}
              </div>
            </Section>

            <Separator />

            {/* ── Generation ──────────────────────────────────────────────── */}
            <Section
              title="Generation"
              action={
                <Button
                  variant="ghost"
                  size="sm"
                  className="h-6 gap-1 px-2 text-[11px] text-muted-foreground hover:text-foreground"
                  onClick={resetGeneration}
                  aria-label="Reset generation settings to defaults"
                >
                  <RotateCcw className="h-3 w-3" aria-hidden="true" />
                  Reset
                </Button>
              }
            >
              <SliderField
                id="set-temp"
                label="Temperature"
                value={settings.temperature}
                display={settings.temperature.toFixed(1)}
                min={0} max={2} step={0.1}
                onChange={(v) => setSettings({ temperature: v })}
                hint="Higher values make output more random; lower values more focused."
              />
              <div className="space-y-2">
                <Label htmlFor="set-maxtok" className="text-xs">Max tokens</Label>
                <Input
                  id="set-maxtok"
                  type="number"
                  min={128} max={32768} step={128}
                  value={settings.maxTokens}
                  onChange={(e) => setSettings({ maxTokens: parseInt(e.target.value) || 2048 })}
                  className="h-8 text-sm"
                />
              </div>
              <SliderField
                id="set-topp"
                label="Top-P"
                value={settings.topP}
                display={settings.topP.toFixed(2)}
                min={0} max={1} step={0.05}
                onChange={(v) => setSettings({ topP: v })}
                hint="Nucleus sampling — only tokens within the top probability mass are considered."
              />
              <SliderField
                id="set-topk"
                label="Top-K"
                value={settings.topK}
                display={String(settings.topK)}
                min={0} max={100} step={1}
                onChange={(v) => setSettings({ topK: v })}
                hint="Limits sampling to the K most likely next tokens. 0 disables the cutoff."
              />
              <SliderField
                id="set-minp"
                label="Min-P"
                value={settings.minP}
                display={settings.minP.toFixed(2)}
                min={0} max={1} step={0.01}
                onChange={(v) => setSettings({ minP: v })}
                hint="Minimum probability a token needs relative to the most likely one."
              />
              <SliderField
                id="set-freq"
                label="Frequency penalty"
                value={settings.frequencyPenalty}
                display={settings.frequencyPenalty.toFixed(1)}
                min={-2} max={2} step={0.1}
                onChange={(v) => setSettings({ frequencyPenalty: v })}
                hint="Penalises tokens by how often they have already appeared."
              />
              <SliderField
                id="set-rep"
                label="Repetition penalty"
                value={settings.repetitionPenalty}
                display={settings.repetitionPenalty.toFixed(2)}
                min={0} max={2} step={0.05}
                onChange={(v) => setSettings({ repetitionPenalty: v })}
                hint="Penalises repeated tokens (Ollama repeat_penalty). 1.0 turns it off."
              />
              <div className="space-y-2">
                <Label htmlFor="set-seed" className="text-xs">Seed</Label>
                <div className="flex items-center gap-2">
                  <Input
                    id="set-seed"
                    type="number"
                    placeholder="random"
                    value={settings.seed ?? ''}
                    onChange={(e) => {
                      const raw = e.target.value.trim();
                      setSettings({ seed: raw === '' ? null : parseInt(raw, 10) || null });
                    }}
                    className="h-8 text-sm font-mono"
                  />
                  <Button
                    variant="outline"
                    size="icon"
                    className="h-8 w-8 shrink-0"
                    onClick={() => setSettings({ seed: null })}
                    aria-label="Use a random seed"
                  >
                    <Shuffle className="h-4 w-4" aria-hidden="true" />
                  </Button>
                </div>
                <p className="text-[11px] leading-snug text-muted-foreground">
                  Fix for reproducible outputs. Empty means a new random seed each run.
                </p>
              </div>
              <div className="space-y-2">
                <Label htmlFor="set-stop" className="text-xs">Stop sequences</Label>
                <Input
                  id="set-stop"
                  type="text"
                  placeholder='e.g. "\n\nHuman:", "###"'
                  value={settings.stopSequences}
                  onChange={(e) => setSettings({ stopSequences: e.target.value })}
                  className="h-8 text-sm font-mono"
                />
                <p className="text-[11px] leading-snug text-muted-foreground">
                  Comma-separated. Generation halts when any of these strings appears.
                </p>
              </div>
            </Section>

            <Separator />

            {/* ── Voice agent ──────────────────────────────────────────────── */}
            <Section title="Voice agent">
              {configuredVoiceProviders.size >= 2 ? (
                // Both providers configured — show the selector.
                <div className="space-y-2">
                  <Label htmlFor="set-voice-provider" className="text-xs">Active provider</Label>
                  <Select
                    value={settings.voiceProvider ?? 'elevenlabs'}
                    onValueChange={(v) => v && setSettings({ voiceProvider: v as 'elevenlabs' | 'sarvam' })}
                  >
                    <SelectTrigger id="set-voice-provider" className="h-8 text-sm">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="elevenlabs">ElevenLabs Conversational AI</SelectItem>
                      <SelectItem value="sarvam">Sarvam (Indian-language voice)</SelectItem>
                    </SelectContent>
                  </Select>
                  <p className="text-[11px] leading-snug text-muted-foreground">
                    Manage credentials in{' '}
                    <Link href="/settings/providers" className="text-primary hover:underline" onClick={onClose}>
                      Providers
                    </Link>
                    .
                  </p>
                </div>
              ) : configuredVoiceProviders.has('sarvam') ? (
                // Only Sarvam configured.
                <p className="text-[11px] leading-snug text-muted-foreground">
                  Using <span className="font-medium text-foreground">Sarvam</span> for voice.
                  {' '}Manage credentials or add ElevenLabs in{' '}
                  <Link href="/settings/providers" className="text-primary hover:underline" onClick={onClose}>
                    Providers
                  </Link>
                  .
                </p>
              ) : configuredVoiceProviders.has('elevenlabs') ? (
                // Only ElevenLabs configured.
                <p className="text-[11px] leading-snug text-muted-foreground">
                  Using <span className="font-medium text-foreground">ElevenLabs</span> for voice.
                  {' '}Manage credentials or add Sarvam in{' '}
                  <Link href="/settings/providers" className="text-primary hover:underline" onClick={onClose}>
                    Providers
                  </Link>
                  .
                </p>
              ) : (
                // Nothing configured yet.
                <p className="text-[11px] leading-snug text-muted-foreground">
                  No voice provider configured. Add ElevenLabs or Sarvam credentials in{' '}
                  <Link href="/settings/providers" className="text-primary hover:underline" onClick={onClose}>
                    Providers
                  </Link>
                  .
                </p>
              )}
            </Section>

            <Separator />

            {/* ── Generative UI ───────────────────────────────────────────── */}
            <Section title="Generative UI">
              <div className="flex items-start justify-between gap-4">
                <div className="space-y-1">
                  <Label htmlFor="set-genui" className="text-xs">Enable Generative UI</Label>
                  <p className="text-[11px] leading-snug text-muted-foreground">
                    When enabled, the assistant can respond with rich UI components (charts, tables,
                    metrics). When disabled, responses use plain markdown.
                  </p>
                </div>
                <Switch
                  id="set-genui"
                  checked={settings.enableGenerativeUI}
                  onCheckedChange={(v) => setSettings({ enableGenerativeUI: v })}
                  aria-label="Enable Generative UI"
                  className="mt-0.5"
                />
              </div>
            </Section>

            <Separator />

            {/* ── Web search ──────────────────────────────────────────────── */}
            <Section title="Web search">
              <p className="text-[11px] leading-snug text-muted-foreground">
                SerpAPI key is managed in{' '}
                <Link href="/settings/providers" className="text-primary hover:underline" onClick={onClose}>
                  Providers
                </Link>
                . Use the button below to verify the saved key is reachable.
              </p>
              <div className="flex items-center gap-2">
                <Button
                  variant="outline"
                  size="sm"
                  className="h-7 gap-1.5 text-xs"
                  onClick={checkStatus}
                  disabled={checking}
                >
                  {checking ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  ) : (
                    <SerpStatusIcon className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  Check status
                </Button>
                {serpStatus && (
                  <span className={cn('flex items-center gap-1 text-[11px]', serpStatusColor)}>
                    <SerpStatusIcon className="h-3.5 w-3.5" aria-hidden="true" />
                    {serpStatus.message}
                  </span>
                )}
              </div>
            </Section>

            <Separator />

            {/* ── Providers ───────────────────────────────────────────────── */}
            <Section title="Providers">
              <p className="text-[11px] leading-snug text-muted-foreground">
                Manage encrypted API keys for LLM, voice agent, web search, and other providers.
              </p>
              <Link
                href="/settings/providers"
                onClick={onClose}
                className="inline-flex items-center text-xs text-primary hover:underline"
              >
                Manage provider keys →
              </Link>
            </Section>

            <Separator />

            {/* ── RAG ─────────────────────────────────────────────────────── */}
            <Section title="RAG">
              <RagSettings onClose={onClose} />
            </Section>

            <Separator />

            {/* ── Knowledge Base ──────────────────────────────────────────── */}
            <Section title="Knowledge Base">
              <KnowledgeBaseSection />
            </Section>

            <Separator />

            {/* ── Memory ──────────────────────────────────────────────────── */}
            <Section title="Memory">
              <MemorySettings />
            </Section>

          </div>
        </ScrollArea>
      </DialogContent>
    </Dialog>
  );
}
