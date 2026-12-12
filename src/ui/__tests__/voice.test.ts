import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  downmix,
  encodeWav,
  OFFLINE_VOICE_MODEL,
  OFFLINE_VOICE_PROVIDER_ID,
  Recorder,
  toWav,
  voiceLanguage,
  voiceSetup,
} from '../voice';
import { decodeWavPcm16, whisperLanguage } from '../voice-offline';
import type { ProviderConfig } from '@src/store/settings';

const providers: ProviderConfig[] = [
  { id: 'o', kind: 'openai', name: 'OpenAI', models: [] },
  { id: 'g', kind: 'gemini', name: 'Gemini', models: [] },
  { id: 'a', kind: 'anthropic', name: 'Anthropic', models: [] },
];
const keys = { o: 'sk-test', g: 'gm-test', a: 'ak-test' };

describe('voice input', () => {
  it('uses the chosen voice model with its provider’s key', () => {
    expect(voiceSetup({ voiceModel: { providerId: 'o', model: 'gpt-transcribe' } }, providers, keys)).toEqual({
      kind: 'openai',
      modelName: 'gpt-transcribe',
      apiKey: 'sk-test',
      baseUrl: undefined,
    });
    expect(voiceSetup({ voiceModel: { providerId: 'g', model: 'gemini-3.5-transcribe' } }, providers, keys)?.kind).toBe(
      'gemini',
    );
  });

  it('has no voice model when none is chosen, the provider or key is gone, or the kind has none', () => {
    expect(voiceSetup({ voiceModel: null }, providers, keys)).toBeNull();
    expect(voiceSetup({ voiceModel: { providerId: 'x', model: 'gpt-transcribe' } }, providers, keys)).toBeNull();
    expect(voiceSetup({ voiceModel: { providerId: 'o', model: 'gpt-transcribe' } }, providers, { o: ' ' })).toBeNull();
    expect(voiceSetup({ voiceModel: { providerId: 'a', model: 'gpt-transcribe' } }, providers, keys)).toBeNull();
  });

  it('lets the model detect the language unless one is chosen', () => {
    expect(voiceLanguage('auto')).toBeUndefined();
    expect(voiceLanguage('zh-TW')).toBe('zh-TW');
  });

  it('encodes 16-bit mono WAV', () => {
    const wav = encodeWav(new Float32Array([0, 1, -1, 2]), 16000);
    const view = new DataView(wav.buffer);
    expect(String.fromCharCode(...wav.slice(0, 4))).toBe('RIFF');
    expect(String.fromCharCode(...wav.slice(8, 16))).toBe('WAVEfmt ');
    expect(view.getUint32(4, true)).toBe(36 + 8);
    expect(view.getUint16(22, true)).toBe(1);
    expect(view.getUint32(24, true)).toBe(16000);
    expect(view.getUint32(40, true)).toBe(8);
    expect([0, 1, 2, 3].map(i => view.getInt16(44 + i * 2, true))).toEqual([0, 32767, -32768, 32767]);
  });

  it('uses the offline Whisper models without needing an API key', () => {
    expect(
      voiceSetup({ voiceModel: { providerId: OFFLINE_VOICE_PROVIDER_ID, model: OFFLINE_VOICE_MODEL } }, [], {}),
    ).toEqual({
      kind: 'local',
      modelName: OFFLINE_VOICE_MODEL,
    });
    expect(
      voiceSetup(
        { voiceModel: { providerId: OFFLINE_VOICE_PROVIDER_ID, model: 'onnx-community/whisper-base' } },
        [],
        {},
      ),
    ).toEqual({
      kind: 'local',
      modelName: 'onnx-community/whisper-base',
    });
  });

  it('decodes 16-bit mono WAV back to normalized samples and maps Whisper language codes', () => {
    const wav = encodeWav(new Float32Array([0, 0.5, -1]), 16000);
    const decoded = decodeWavPcm16(wav);
    expect(decoded.length).toBe(3);
    expect(decoded[0]).toBe(0);
    expect(decoded[1]).toBeCloseTo(0.5, 3);
    expect(decoded[2]).toBe(-1);
    expect(decodeWavPcm16(new Uint8Array(44)).length).toBe(0);

    expect(whisperLanguage(undefined)).toBeUndefined();
    expect(whisperLanguage('en-US')).toBe('en');
    expect(whisperLanguage('id-ID')).toBe('id');
    expect(whisperLanguage('zh-TW')).toBe('zh');
  });

  it('averages channels into one', () => {
    expect([...downmix([new Float32Array([1, 0]), new Float32Array([0, 1])])]).toEqual([0.5, 0.5]);
  });
});

/** A fake MediaRecorder, so a test can end a recording the way Chrome does when the microphone goes away. */
class FakeRecorder {
  static last: FakeRecorder;
  state = 'inactive';
  mimeType = 'audio/webm';
  ondataavailable: ((event: { data: Blob }) => void) | null = null;
  onstop: (() => void) | null = null;
  constructor() {
    FakeRecorder.last = this;
  }
  start() {
    this.state = 'recording';
  }
  stop() {
    this.state = 'inactive';
    this.ondataavailable?.({ data: new Blob(['a']) });
    this.onstop?.();
  }
}

describe('Recorder', () => {
  const track = { stop: vi.fn() };
  const useFakes = () => {
    vi.stubGlobal('MediaRecorder', FakeRecorder);
    vi.stubGlobal('navigator', { mediaDevices: { getUserMedia: async () => ({ getTracks: () => [track] }) } });
  };
  afterEach(() => {
    vi.unstubAllGlobals();
    track.stop.mockClear();
  });

  it('says when Chrome ends the recording, and keeps what was recorded', async () => {
    useFakes();
    const onEnd = vi.fn();
    const recorder = (await Recorder.start(onEnd)) as Recorder;
    FakeRecorder.last.stop(); // the microphone was unplugged
    expect(onEnd).toHaveBeenCalledOnce();
    expect(track.stop).toHaveBeenCalled();
    expect((await recorder.stop()).size).toBe(1);
  });

  it('does not call back when it is stopped or cancelled', async () => {
    useFakes();
    const onEnd = vi.fn();
    await ((await Recorder.start(onEnd)) as Recorder).stop();
    ((await Recorder.start(onEnd)) as Recorder).cancel();
    expect(onEnd).not.toHaveBeenCalled();
  });

  it('falls back to AudioContext PCM WAV when MediaRecorder throws NotSupportedError', async () => {
    class UnsupportedRecorder {
      constructor() {
        const err = new Error('Not supported');
        err.name = 'NotSupportedError';
        throw err;
      }
    }
    const close = vi.fn(async () => {});
    const disconnect = vi.fn();
    const handlers: Array<(e: { inputBuffer: { getChannelData: (c: number) => Float32Array } }) => void> = [];
    class FakeAudioContext {
      sampleRate = 48000;
      state = 'running';
      destination = {};
      createMediaStreamSource = () => ({ connect: vi.fn(), disconnect });
      createScriptProcessor = () => ({
        connect: vi.fn(),
        disconnect,
        set onaudioprocess(fn: (e: { inputBuffer: { getChannelData: (c: number) => Float32Array } }) => void) {
          handlers.push(fn);
        },
      });
      close = close;
    }
    vi.stubGlobal('MediaRecorder', UnsupportedRecorder);
    vi.stubGlobal('AudioContext', FakeAudioContext);
    vi.stubGlobal('navigator', { mediaDevices: { getUserMedia: async () => ({ getTracks: () => [track] }) } });

    const recorder = await Recorder.start(vi.fn());
    expect(recorder).toBeInstanceOf(Recorder);
    handlers.forEach(fn => fn({ inputBuffer: { getChannelData: () => new Float32Array(480) } }));
    const clip = await (recorder as Recorder).stop();
    expect(clip.type).toBe('audio/wav');
    const wav = await toWav(clip);
    expect(String.fromCharCode(...wav.slice(0, 4))).toBe('RIFF');
    expect(track.stop).toHaveBeenCalled();
    expect(close).toHaveBeenCalled();
  });

  it('returns not-supported when getUserMedia is unavailable or throws NotSupportedError', async () => {
    vi.stubGlobal('navigator', {});
    expect(await Recorder.start(vi.fn())).toBe('not-supported');

    vi.stubGlobal('navigator', {
      mediaDevices: {
        getUserMedia: async () => {
          const err = new Error('Not supported');
          err.name = 'NotSupportedError';
          throw err;
        },
      },
    });
    expect(await Recorder.start(vi.fn())).toBe('not-supported');
  });
});
