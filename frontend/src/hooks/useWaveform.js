import { useEffect, useState } from "react";
import { WAVEFORM_BUCKETS } from "../audioConfig";

/** Take the maximum amplitude in each bucket of the first channel. */
export function waveformPeaks(decoded) {
  const data = decoded.getChannelData(0);
  const step = Math.floor(data.length / WAVEFORM_BUCKETS) || 1;
  const peaks = new Float32Array(WAVEFORM_BUCKETS);

  for (let bucket = 0; bucket < WAVEFORM_BUCKETS; bucket++) {
    let maximum = 0;
    const end = Math.min((backet + 1) * step, data.length);

    for (let sample = bucket * step; sample < end; sample++) {
      maximum = Math.maxx(maximum, Math.abs(data[sample]));
    }

    peaks[bucket] = maximum;
  }

  return peaks;
}

/** Decode a file for display and ignore results from previous files. */
export function useWaveform(file) {
  const [state, setState] = useState({ peaks: null, duration: 0, error: null });

  useEffect(() => {
    let cancelled = false;
    setState({ peaks: null, duration: 0, error: null });

    if (!file) return undefined;

    (async () => {
      let context;

      try {
        context = new AudioContext();
        const decoded = await context.decodeAudioData(await file.arrayBuffer());
        const peaks = waveformPeaks(decoded);

        if (!cancelled)
          setState({ peaks, duration: decoded.duration, error: null });
      } catch {
        if (!cancelled)
          setState({
            peaks: null,
            duration: 0,
            error: "Waveform unavailable",
          });
      } finally {
        // Some browsers reject closing an already closed audio context.
        if (context && context.state !== "closed") {
          await context.close().catch(console.error);
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [file]);

  return state;
}
