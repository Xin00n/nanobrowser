// Offline speech-to-text in the browser using @huggingface/transformers (Whisper Tiny quantized WASM).
// The model is downloaded once on first use and cached in the browser Cache API for subsequent offline use.
export const OFFLINE_VOICE_PROVIDER_ID = 'local';
export const OFFLINE_VOICE_MODEL = 'onnx-community/whisper-tiny';

type Recognizer = (
  audio: Float32Array,
  options?: { language?: string },
) => Promise<{ text: string } | Array<{ text: string }>>;

let recognizerPromise: Promise<Recognizer> | null = null;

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

/** Maps a BCP 47 language tag (e.g. 'en-US', 'zh-TW') to the base ISO 639-1 code Whisper expects. */
export function whisperLanguage(language?: string): string | undefined {
  const code = language?.trim().split('-')[0]?.toLowerCase();
  return code || undefined;
}

async function getRecognizer(): Promise<Recognizer> {
  if (recognizerPromise) return recognizerPromise;
  recognizerPromise = (async () => {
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
    const asr = await pipeline('automatic-speech-recognition', OFFLINE_VOICE_MODEL, {
      dtype: 'q8',
      device: 'wasm',
    });
    return asr as unknown as Recognizer;
  })().catch(error => {
    recognizerPromise = null;
    throw error;
  });
  return recognizerPromise;
}

/** Transcribes 16 kHz mono PCM WAV bytes offline using Whisper Tiny WASM. */
export async function transcribeOffline(
  audio: Uint8Array,
  options: { language?: string; abortSignal?: AbortSignal } = {},
): Promise<string> {
  options.abortSignal?.throwIfAborted();
  const samples = decodeWavPcm16(audio);
  if (!samples.length) return '';
  const recognize = await getRecognizer();
  options.abortSignal?.throwIfAborted();
  const lang = whisperLanguage(options.language);
  const result = await recognize(samples, lang ? { language: lang } : undefined);
  const text = Array.isArray(result) ? (result[0]?.text ?? '') : result.text;
  return text.trim();
}
