// Voice input: the panel records with MediaRecorder, the clip becomes 16 kHz mono WAV, and the voice model the user
// chose in Settings → Providers turns it into text. Nothing is recorded until the user presses the microphone, and no
// audio is kept.
import { transcribeAudio, voiceModelsFor } from '@src/llm/transcribe';
import type { TranscribeOptions, TranscriptionSpec } from '@src/llm/transcribe';
import { findProvider } from '@src/store/settings';
import type { ProviderConfig, Settings } from '@src/store/settings';
import { isOfflineVoiceModel, OFFLINE_VOICE_PROVIDER_ID, transcribeOffline } from './voice-offline';

export { OFFLINE_VOICE_MODEL, OFFLINE_VOICE_MODELS, OFFLINE_VOICE_PROVIDER_ID } from './voice-offline';

/** A recording stops by itself after two minutes, and is then transcribed. */
export const MAX_RECORDING_MS = 120_000;
/** Speech models work at 16 kHz; a two-minute clip is then under 4 MB. */
export const SAMPLE_RATE = 16_000;

export type VoiceSetup = TranscriptionSpec | { kind: 'local'; modelName: string };

/** The voice model chosen in Settings, with its provider's key; null when none is chosen or it can no longer be used. */
export function voiceSetup(
  settings: Pick<Settings, 'voiceModel'>,
  providers: ProviderConfig[],
  keys: Record<string, string>,
): VoiceSetup | null {
  const ref = settings.voiceModel;
  if (!ref) return null;
  if (ref.providerId === OFFLINE_VOICE_PROVIDER_ID && isOfflineVoiceModel(ref.model)) {
    return { kind: 'local', modelName: ref.model };
  }
  const provider = findProvider(providers, ref.providerId);
  const apiKey = provider ? keys[provider.id]?.trim() : '';
  if (!provider || !apiKey || !voiceModelsFor(provider.kind).some(m => m.id === ref.model)) return null;
  return { kind: provider.kind, modelName: ref.model, apiKey, baseUrl: provider.baseUrl };
}

/** Dispatches a WAV recording to either the local offline Whisper model or the chosen cloud provider. */
export function runVoiceTranscription(
  setup: VoiceSetup,
  audio: Uint8Array,
  options: Omit<TranscribeOptions, 'fetch'> = {},
): Promise<string> {
  if (setup.kind === 'local') return transcribeOffline(audio, { ...options, modelName: setup.modelName });
  return transcribeAudio(setup, audio, options);
}

/** The language hint sent with a recording: none for 'auto', so the model detects it. */
export function voiceLanguage(setting: string): string | undefined {
  return setting && setting !== 'auto' ? setting : undefined;
}

/** 16-bit PCM WAV of mono samples in [-1, 1]. */
export function encodeWav(samples: Float32Array, sampleRate: number): Uint8Array {
  const bytes = new Uint8Array(44 + samples.length * 2);
  const view = new DataView(bytes.buffer);
  const ascii = (offset: number, text: string) =>
    [...text].forEach((c, i) => view.setUint8(offset + i, c.charCodeAt(0)));
  ascii(0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  ascii(8, 'WAVE');
  ascii(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  ascii(36, 'data');
  view.setUint32(40, samples.length * 2, true);
  samples.forEach((s, i) => {
    const clamped = Math.max(-1, Math.min(1, s));
    view.setInt16(44 + i * 2, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
  });
  return bytes;
}

/** The channels of a decoded clip, averaged into one. */
export function downmix(channels: Float32Array[]): Float32Array {
  if (channels.length === 1) return channels[0];
  const mono = new Float32Array(channels[0]?.length ?? 0);
  for (const channel of channels) channel.forEach((s, i) => (mono[i] += s / channels.length));
  return mono;
}

/** A recorded clip (WebM with Opus, as Chrome records it, or WAV from PCM fallback) as 16 kHz mono WAV. */
export async function toWav(clip: Blob): Promise<Uint8Array> {
  if (clip.type === 'audio/wav') return new Uint8Array(await clip.arrayBuffer());
  const context = new OfflineAudioContext(1, 1, SAMPLE_RATE);
  const decoded = await context.decodeAudioData(await clip.arrayBuffer());
  const channels = Array.from({ length: decoded.numberOfChannels }, (_, i) => decoded.getChannelData(i));
  return encodeWav(downsample(downmix(channels), decoded.sampleRate || SAMPLE_RATE, SAMPLE_RATE), SAMPLE_RATE);
}

function downsample(samples: Float32Array, fromRate: number, toRate: number): Float32Array {
  if (fromRate === toRate || !samples.length) return samples;
  const ratio = fromRate / toRate;
  const length = Math.max(1, Math.floor(samples.length / ratio));
  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = samples[idx] ?? 0;
    const b = samples[Math.min(idx + 1, samples.length - 1)] ?? a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

function mergeSamples(chunks: Float32Array[]): Float32Array {
  const total = chunks.reduce((sum, c) => sum + c.length, 0);
  const out = new Float32Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.length;
  }
  return out;
}

/** Why a recording could not start: the microphone is not allowed, missing, or unsupported in this context. */
export type RecordError = 'not-allowed' | 'no-microphone' | 'not-supported' | 'error';

function createMediaRecorder(stream: MediaStream): MediaRecorder {
  try {
    return new MediaRecorder(stream);
  } catch (firstError) {
    if (typeof MediaRecorder.isTypeSupported === 'function') {
      for (const mimeType of ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg']) {
        if (MediaRecorder.isTypeSupported(mimeType)) {
          return new MediaRecorder(stream, { mimeType });
        }
      }
    }
    throw firstError;
  }
}

/**
 * One recording from the microphone, until stop(). `onEnd` is called when it ends by itself: at the time limit, or when
 * Chrome stops it (the microphone was unplugged, for example), so the panel can stop and send what it has.
 */
export class Recorder {
  static lastError: string | null = null;
  #stream: MediaStream;
  #recorder: MediaRecorder | null = null;
  #chunks: Blob[] = [];
  #pcm: {
    ctx: AudioContext;
    source: MediaStreamAudioSourceNode;
    proc: ScriptProcessorNode;
    chunks: Float32Array[];
  } | null = null;
  #stopped: Promise<Blob>;
  #resolveStopped!: (clip: Blob) => void;
  #timer: ReturnType<typeof setTimeout>;
  /** stop() or cancel() was called. */
  #ending = false;

  private constructor(stream: MediaStream, onEnd: () => void) {
    this.#stream = stream;
    this.#stopped = new Promise(resolve => {
      this.#resolveStopped = resolve;
    });
    try {
      const rec = createMediaRecorder(stream);
      rec.ondataavailable = event => {
        if (event.data.size) this.#chunks.push(event.data);
      };
      rec.onstop = () => {
        this.#release();
        this.#resolveStopped(new Blob(this.#chunks, { type: rec.mimeType }));
        if (!this.#ending) onEnd();
      };
      rec.start();
      this.#recorder = rec;
    } catch {
      // Fallback for browsers where MediaRecorder throws NotSupportedError (e.g. mobile / custom WebViews).
      const AudioCtx =
        typeof AudioContext !== 'undefined'
          ? AudioContext
          : (globalThis as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) throw new Error('Neither MediaRecorder nor AudioContext is available');
      const ctx = new AudioCtx();
      if (ctx.state === 'suspended') void ctx.resume();
      const source = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(4096, 1, 1);
      const chunks: Float32Array[] = [];
      proc.onaudioprocess = event => {
        chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
      };
      source.connect(proc);
      proc.connect(ctx.destination);
      this.#pcm = { ctx, source, proc, chunks };
    }
    this.#timer = setTimeout(onEnd, MAX_RECORDING_MS);
  }

  /** Starts recording, or says why it cannot. */
  static async start(onEnd: () => void): Promise<Recorder | RecordError> {
    Recorder.lastError = null;
    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
      Recorder.lastError = 'Microphone capture (getUserMedia) is unavailable in this context';
      return 'not-supported';
    }
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (error) {
      const err = error as Error;
      const name = err?.name || 'Error';
      if (name === 'NotAllowedError' || name === 'SecurityError') return 'not-allowed';
      if (name === 'NotFoundError' || name === 'OverconstrainedError') return 'no-microphone';
      if (name === 'NotSupportedError') {
        Recorder.lastError = `getUserMedia: ${err?.message ? `${name}: ${err.message}` : name}`;
        return 'not-supported';
      }
      Recorder.lastError = `getUserMedia: ${err?.message ? `${name}: ${err.message}` : name}`;
      return 'error';
    }
    try {
      return new Recorder(stream, onEnd);
    } catch (error) {
      // Recorder could not start: the microphone is released.
      stream.getTracks().forEach(track => track.stop());
      const err = error as Error;
      Recorder.lastError = err?.message ? `${err.name || 'Recorder'}: ${err.message}` : String(error);
      return 'error';
    }
  }

  /** Stops and returns the clip. */
  stop(): Promise<Blob> {
    this.#ending = true;
    if (this.#recorder) {
      if (this.#recorder.state !== 'inactive') this.#recorder.stop();
    } else if (this.#pcm) {
      const { ctx, chunks } = this.#pcm;
      const wav = encodeWav(downsample(mergeSamples(chunks), ctx.sampleRate, SAMPLE_RATE), SAMPLE_RATE);
      this.#release();
      this.#resolveStopped(new Blob([wav.buffer as ArrayBuffer], { type: 'audio/wav' }));
    }
    return this.#stopped;
  }

  /** Stops and drops the clip. */
  cancel(): void {
    this.#ending = true;
    this.#chunks = [];
    if (this.#recorder) {
      if (this.#recorder.state !== 'inactive') this.#recorder.stop();
      else this.#release();
    } else {
      if (this.#pcm) this.#pcm.chunks = [];
      this.#release();
    }
  }

  #release(): void {
    clearTimeout(this.#timer);
    if (this.#pcm) {
      this.#pcm.proc.disconnect();
      this.#pcm.source.disconnect();
      void this.#pcm.ctx.close();
      this.#pcm = null;
    }
    this.#stream.getTracks().forEach(track => track.stop());
  }
}
