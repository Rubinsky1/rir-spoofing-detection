import { useEffect, useState } from "react";
import { waveformPeaks } from "../audio/waveform.js";
import { MAX_UPLOAD_BYTES } from "../../../shared/audioApi.mjs";

/** Decode a file for display and ignore results from previous files. */
export function useWaveform(file) {
  const [state, setState] = useState({ peaks: null, duration: 0, error: null });

  useEffect(() => {
    let cancelled = false;
    setState({ peaks: null, duration: 0, error: null });

    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setState({
        peaks: null,
        duration: 0,
        error: "The audio exceeds 100 MB.",
      });
      return;
    }

    (async () => {
      let context;

      try {
        context = new AudioContext();
        const decoded = await context.decodeAudioData(await file.arrayBuffer());
        if (cancelled) return;
        const peaks = waveformPeaks(decoded.getChannelData(0));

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
