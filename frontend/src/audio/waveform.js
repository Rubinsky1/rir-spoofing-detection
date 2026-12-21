export const WAVEFORM_BUCKETS = 900;

/**
 * Find the loudest sample in each canvas column of the first channel.
 * @param {Float32Array} samples
 */
export function waveformPeaks(samples) {
  const peaks = new Float32Array(WAVEFORM_BUCKETS);
  if (!samples.length) return peaks;

  for (let column = 0; column < peaks.length; column++) {
    // Scale each boundary separately so the last column reaches the end.
    const start = Math.floor((column * samples.length) / peaks.length);
    const end = Math.floor(((column + 1) * samples.length) / peaks.length);

    // Very short clips can have fewer samples than columns.
    let peak = Math.abs(samples[start]);
    for (let i = start + 1; i < end; i++) {
      peak = Math.max(peak, Math.abs(samples[i]));
    }
    peaks[column] = peak;
  }

  return peaks;
}
