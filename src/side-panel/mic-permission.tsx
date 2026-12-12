// The microphone page: a side panel cannot show the microphone prompt (and on some browsers cannot call
// getUserMedia at all), so this page either asks for access or—when opened with `?record=1`—records in a tab and
// sends the WAV clip back to the side panel.
import { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import '@src/ui/index.css';
import { DEFAULT_SETTINGS, settingsStorage } from '@src/store/settings';
import { setLanguage, t, useLanguage } from '@src/ui/i18n';
import { applyTheme, watchSystemTheme } from '@src/ui/theme';
import { LogoMark, MicIcon } from '@src/ui/icons';
import { Recorder, toWav } from '@src/ui/voice';

function toBase64(bytes: Uint8Array): string {
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function MicPermission() {
  useLanguage();
  const recordMode = new URLSearchParams(window.location.search).get('record') === '1';
  const [status, setStatus] = useState<'idle' | 'asking' | 'granted' | 'denied' | 'missing' | 'recording' | 'sending'>(
    'idle',
  );
  const [errorText, setErrorText] = useState<string | null>(null);
  const [seconds, setSeconds] = useState(0);
  const recorderRef = useRef<Recorder | null>(null);

  useEffect(() => {
    void settingsStorage.get().then(s => {
      void setLanguage((s ?? DEFAULT_SETTINGS).uiLanguage);
      applyTheme((s ?? DEFAULT_SETTINGS).theme);
    });
    if (!recordMode) {
      void navigator.permissions
        .query({ name: 'microphone' as PermissionName })
        .then(p => p.state === 'granted' && setStatus('granted'))
        .catch(() => undefined);
    }
  }, [recordMode]);

  useEffect(() => {
    if (status !== 'recording') return;
    setSeconds(0);
    const timer = setInterval(() => setSeconds(s => s + 1), 1000);
    return () => clearInterval(timer);
  }, [status]);

  useEffect(() => {
    return () => {
      recorderRef.current?.cancel();
      recorderRef.current = null;
    };
  }, []);

  const stopTabRecording = async () => {
    const rec = recorderRef.current;
    if (!rec) return;
    recorderRef.current = null;
    setStatus('sending');
    try {
      const wav = await toWav(await rec.stop());
      await chrome.runtime.sendMessage({ type: 'nb-voice-clip', audio: toBase64(wav) });
      window.close();
    } catch (error) {
      const msg = (error as Error).message || String(error);
      setErrorText(msg);
      void chrome.runtime.sendMessage({ type: 'nb-voice-error', error: msg });
      setStatus('idle');
    }
  };

  const startTabRecording = async () => {
    setErrorText(null);
    setStatus('asking');
    const result = await Recorder.start(() => void stopTabRecording());
    if (result instanceof Recorder) {
      recorderRef.current = result;
      setStatus('recording');
      return;
    }
    if (result === 'not-allowed') setStatus('denied');
    else if (result === 'no-microphone') setStatus('missing');
    else {
      const msg = Recorder.lastError || t('composer.voiceCannotRecord');
      setErrorText(msg);
      void chrome.runtime.sendMessage({ type: 'nb-voice-error', error: msg });
      setStatus('idle');
    }
  };

  useEffect(() => {
    if (!recordMode) return;
    void startTabRecording();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [recordMode]);

  const ask = async () => {
    setStatus('asking');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      stream.getTracks().forEach(track => track.stop());
      setStatus('granted');
      setTimeout(() => window.close(), 1500);
    } catch (error) {
      setStatus((error as Error).name === 'NotFoundError' ? 'missing' : 'denied');
    }
  };

  if (recordMode) {
    return (
      <div className="nb-wave min-h-full px-4 pt-16">
        <main className="mx-auto flex max-w-sm flex-col items-center gap-4 rounded-2xl border border-nb-border bg-nb-bg p-8 text-center shadow-pop">
          <div className="flex items-center gap-2">
            <LogoMark size={40} />
            <span
              className={`flex size-10 items-center justify-center rounded-full ${status === 'recording' ? 'animate-pulse bg-red-100 text-red-600 dark:bg-red-950 dark:text-red-300' : 'bg-nb-surface text-nb-link'}`}>
              <MicIcon size={22} />
            </span>
          </div>
          <h1 className="text-lg font-semibold">
            {status === 'recording'
              ? `${t('composer.voice')} (${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')})`
              : status === 'sending'
                ? t('composer.voiceTranscribing')
                : t('mic.title')}
          </h1>
          {status === 'recording' ? (
            <button
              type="button"
              className="rounded-lg bg-red-600 px-5 py-2.5 text-sm font-medium text-white shadow-sm transition-colors hover:bg-red-700"
              onClick={() => void stopTabRecording()}>
              {t('composer.voiceStop')}
            </button>
          ) : (
            <button
              type="button"
              disabled={status === 'asking' || status === 'sending'}
              className="rounded-lg bg-nb-accent px-4 py-2 text-sm font-medium text-white shadow-sm transition-colors hover:bg-nb-accent-strong disabled:opacity-50"
              onClick={() => void startTabRecording()}>
              {t('composer.voice')}
            </button>
          )}
          <p role="status" className="text-sm text-nb-muted">
            {errorText ?? (status === 'denied' ? t('mic.denied') : status === 'missing' ? t('mic.missing') : '')}
          </p>
        </main>
      </div>
    );
  }

  return (
    <div className="nb-wave min-h-full px-4 pt-16">
      <main className="mx-auto flex max-w-sm flex-col items-center gap-4 rounded-2xl border border-nb-border bg-nb-bg p-8 text-center shadow-pop">
        <div className="flex items-center gap-2">
          <LogoMark size={40} />
          <span className="flex size-10 items-center justify-center rounded-full bg-nb-surface text-nb-link">
            <MicIcon size={22} />
          </span>
        </div>
        <h1 className="text-lg font-semibold">{t('mic.title')}</h1>
        <p className="text-sm text-nb-muted">{t('mic.why')}</p>
        <button
          type="button"
          disabled={status === 'asking' || status === 'granted'}
          className="rounded-lg bg-nb-accent px-4 py-2 text-sm font-medium text-white shadow-sm transition-colors hover:bg-nb-accent-strong disabled:opacity-50"
          onClick={() => void ask()}>
          {status === 'granted' ? t('mic.granted') : t('mic.allow')}
        </button>
        <p role="status" className="text-sm">
          {status === 'granted'
            ? t('mic.closing')
            : status === 'denied'
              ? t('mic.denied')
              : status === 'missing'
                ? t('mic.missing')
                : ''}
        </p>
      </main>
    </div>
  );
}

const container = document.querySelector('#app-container');
if (container) {
  watchSystemTheme();
  createRoot(container).render(<MicPermission />);
}
