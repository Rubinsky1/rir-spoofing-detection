import { useEffect, useRef, useState } from 'react';
import { encodeWav } from './wav.js';
import styles from './Recorder.module.css';

export default function Recorder({ onFile }) {
  const [status, setStatus] = useState('idle');
  const [error, setError] = useState('');
  const mounted = useRef(false);
  const recordingRef = useRef(null);

  const release = async (recording) => {
    recording.processor?.disconnect();
    recording.source?.disconnect();
    recording.stream.getTracks().forEach((track) => track.stop());
    if (recording.context && recording.context.state !== 'closed') await recording.context.close();
  };

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      const recording = recordingRef.current;
      recordingRef.current = null;
      if (recording) {
        release(recording).catch((err) => console.error('Microfoon afsluiten mislukt:', err));
      }
    };
  }, []);

  const start = async () => {
    setError('');
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioContext) {
      setError('Opnemen is niet beschikbaar. Gebruik een ondersteunde browser op localhost of HTTPS.');
      return;
    }

    setStatus('requesting');
    let recording;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      recording = { stream, chunks: [], length: 0 };
      if (!mounted.current) {
        await release(recording);
        return;
      }
      recordingRef.current = recording;
      recording.context = new AudioContext();
      recording.source = recording.context.createMediaStreamSource(stream);
      // Capture PCM directly because browser recordings may use a format decodeAudioData cannot read.
      recording.processor = recording.context.createScriptProcessor(4096, 1, 1);
      recording.processor.onaudioprocess = (event) => {
        const samples = new Float32Array(event.inputBuffer.getChannelData(0));
        recording.chunks.push(samples);
        recording.length += samples.length;
      };
      recording.source.connect(recording.processor);
      recording.processor.connect(recording.context.destination);
      stream.getAudioTracks()[0].addEventListener('ended', () => {
        if (recordingRef.current !== recording) return;
        recordingRef.current = null;
        release(recording).catch((err) => console.error('Microfoon afsluiten mislukt:', err));
        if (mounted.current) {
          setError('De microfoonverbinding is onverwacht verbroken.');
          setStatus('idle');
        }
      });
      await recording.context.resume();
      if (mounted.current && recordingRef.current === recording) setStatus('recording');
    } catch (err) {
      recordingRef.current = null;
      if (recording) {
        try {
          await release(recording);
        } catch (releaseError) {
          console.error('Microfoon afsluiten mislukt:', releaseError);
        }
      }
      if (mounted.current) {
        setError(`Microfoon starten mislukt: ${err.message}`);
        setStatus('idle');
      }
    }
  };

  const stop = async () => {
    const recording = recordingRef.current;
    if (!recording) return;
    recordingRef.current = null;
    setStatus('processing');
    try {
      await release(recording);
      if (!recording.length) throw new Error('De opname bevat geen audio.');
      if (44 + recording.length * 2 > 100 * 1024 * 1024) throw new Error('De opname is groter dan 100 MB.');
      const samples = new Float32Array(recording.length);
      let offset = 0;
      for (const chunk of recording.chunks) {
        samples.set(chunk, offset);
        offset += chunk.length;
      }
      const wav = encodeWav({
        length: samples.length,
        numberOfChannels: 1,
        sampleRate: recording.context.sampleRate,
        getChannelData: () => samples,
      });
      if (mounted.current) {
        onFile(new File([wav], `opname-${Date.now()}.wav`, { type: 'audio/wav' }));
      }
    } catch (err) {
      if (mounted.current) setError(`Opname verwerken mislukt: ${err.message}`);
    } finally {
      if (mounted.current) setStatus('idle');
    }
  };

  return (
    <div className={styles.recorder}>
      <button
        type="button"
        className={status === 'recording' ? styles.stop : styles.record}
        onClick={status === 'recording' ? stop : start}
        disabled={status === 'requesting' || status === 'processing'}
      >
        {status === 'recording' ? 'Opname stoppen' : status === 'requesting' ? 'Microfoon openen…' : status === 'processing' ? 'Opname verwerken…' : 'Opname starten'}
      </button>
      <span className={styles.status} role="status">{status === 'recording' ? 'Opname bezig' : ''}</span>
      {error && <span className={styles.error} role="alert">{error}</span>}
    </div>
  );
}
