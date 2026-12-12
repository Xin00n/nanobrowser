// Offline speech-to-text in the browser using @huggingface/transformers (Whisper Tiny or Base).
// Uses WebGPU when available and falls back to single-threaded WASM. Models are cached in the browser Cache API.
export const OFFLINE_VOICE_PROVIDER_ID = 'local';
export const OFFLINE_VOICE_MODEL = 'onnx-community/whisper-tiny';
export const OFFLINE_VOICE_MODELS = ['onnx-community/whisper-tiny', 'onnx-community/whisper-base'] as const;
export type OfflineVoiceModel = (typeof OFFLINE_VOICE_MODELS)[number];

export function isOfflineVoiceModel(model: string): model is OfflineVoiceModel {
  return (OFFLINE_VOICE_MODELS as readonly string[]).includes(model);
}

type Recognizer = (
  audio: Float32Array,
  options?: { language?: string },
) => Promise<{ text: string } | Array<{ text: string }>>;

const recognizers = new Map<string, Promise<Recognizer>>();

/** Extracts 16-bit PCM mono samples in [-1, 1] from a 44-byte-header WAV buffer. */
export function decodeWavPcm16(wav: Uint8Array): Float32Array {
  const headerBytes = 44;
  if (wav.byteLength <= headerBytes) return new Float32Array(0);
  const sampleCount = Math.floor((wav.byteLength - headerBytes) / 2);
  const view = new DataView(wav.buffer, wav.byteOffset + headerBytes, sampleCount * 2);
  const samples = new Float32Array(sampleCount);
  for (let i = 0; i < sampleCount; i++) {
    samples[i] = view.getInt16(i * 2, true) / 0x8000;
  }
  return samples;
}

/** Maps a BCP 47 language tag (e.g. 'en-US', 'id-ID', 'zh-TW') to the base ISO 639-1 code Whisper expects. */
export function whisperLanguage(language?: string): string | undefined {
  const code = language?.trim().split('-')[0]?.toLowerCase();
  return code || undefined;
}

async function hasWebGpu(): Promise<boolean> {
  try {
    const gpu = (navigator as unknown as { gpu?: { requestAdapter?: () => Promise<unknown> } }).gpu;
    return !!(await gpu?.requestAdapter?.());
  } catch {
    return false;
  }
}

async function getRecognizer(modelName: string): Promise<Recognizer> {
  const existing = recognizers.get(modelName);
  if (existing) return existing;
  const promise = (async () => {
    const { env, pipeline } = await import('@huggingface/transformers');
    env.allowLocalModels = false;
    env.useBrowserCache = true;
    if (typeof chrome !== 'undefined' && chrome.runtime?.getURL && env.backends?.onnx?.wasm) {
      const base = chrome.runtime.getURL('ort/');
      env.backends.onnx.wasm.wasmPaths = {
        mjs: `${base}ort-wasm-simd-threaded.jsep.mjs`,
        wasm: `${base}ort-wasm-simd-threaded.jsep.wasm`,
      };
      // Extension pages lack COOP/COEP headers for SharedArrayBuffer; single-threaded WASM avoids worker failures.
      env.backends.onnx.wasm.numThreads = 1;
    }
    if (await hasWebGpu()) {
      try {
        const gpuAsr = await pipeline('automatic-speech-recognition', modelName, {
          dtype: 'q8',
          device: 'webgpu',
        });
        return gpuAsr as unknown as Recognizer;
      } catch {
        // Fall back to WASM when WebGPU shaders/adapters fail on this device.
      }
    }
    const asr = await pipeline('automatic-speech-recognition', modelName, {
      dtype: 'q8',
      device: 'wasm',
    });
    return asr as unknown as Recognizer;
  })().catch(error => {
    recognizers.delete(modelName);
    throw error;
  });
  recognizers.set(modelName, promise);
  return promise;
}

/** Transcribes 16 kHz mono PCM WAV bytes offline using the chosen Whisper WASM/WebGPU model. */
export async function transcribeOffline(
  audio: Uint8Array,
  options: { modelName?: string; language?: string; abortSignal?: AbortSignal } = {},
): Promise<string> {
  options.abortSignal?.throwIfAborted();
  const samples = decodeWavPcm16(audio);
  if (!samples.length) return '';
  const recognize = await getRecognizer(options.modelName || OFFLINE_VOICE_MODEL);
  options.abortSignal?.throwIfAborted();
  const lang = whisperLanguage(options.language);
  const result = await recognize(samples, lang ? { language: lang } : undefined);
  const text = Array.isArray(result) ? (result[0]?.text ?? '') : result.text;
  return text.trim();
}
