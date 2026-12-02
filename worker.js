// worker.js - Long-Term Average Spectrum (LTAS), 31-Band EQ Difference & 24-Bit WAV Encoder

const ISO_BANDS = [
  20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160,
  200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600,
  2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000, 20000
];

// Precompute Hann Window untuk FFT 4096
const FFT_SIZE = 4096;
const HANN_WINDOW = new Float32Array(FFT_SIZE);
for (let i = 0; i < FFT_SIZE; i++) {
  HANN_WINDOW[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (FFT_SIZE - 1)));
}

function fftRadix2(real, imag) {
  const n = real.length;
  let j = 0;
  for (let i = 0; i < n; i++) {
    if (i < j) {
      [real[i], real[j]] = [real[j], real[i]];
      [imag[i], imag[j]] = [imag[j], imag[i]];
    }
    let m = n >> 1;
    while (m >= 1 && j >= m) {
      j -= m;
      m >>= 1;
    }
    j += m;
  }

  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const step = (2 * Math.PI) / size;
    for (let i = 0; i < n; i += size) {
      for (let k = 0; k < half; k++) {
        const angle = -k * step;
        const wr = Math.cos(angle);
        const wi = Math.sin(angle);
        const idx1 = i + k;
        const idx2 = idx1 + half;
        const tr = wr * real[idx2] - wi * imag[idx2];
        const ti = wr * imag[idx2] + wi * real[idx2];
        real[idx2] = real[idx1] - tr;
        imag[idx2] = imag[idx1] - ti;
        real[idx1] += tr;
        imag[idx1] += ti;
      }
    }
  }
}

function computeAverageSpectrum(samples, sampleRate) {
  const halfBins = FFT_SIZE / 2;
  const powerAccum = new Float64Array(halfBins);
  const real = new Float32Array(FFT_SIZE);
  const imag = new Float32Array(FFT_SIZE);

  // Hop size 2048 (50% overlap), skip bagian hening (RMS sangat kecil)
  const hop = FFT_SIZE / 2;
  let validFrames = 0;

  for (let start = 0; start + FFT_SIZE <= samples.length; start += hop) {
    let rms = 0;
    for (let i = 0; i < FFT_SIZE; i++) {
      const s = samples[start + i];
      rms += s * s;
    }
    rms = Math.sqrt(rms / FFT_SIZE);

    // Abaikan frame yang terlalu pelan (-55 dBFS) agar intro/outro hening tidak merusak rata-rata
    if (rms < 0.0018) continue;

    for (let i = 0; i < FFT_SIZE; i++) {
      real[i] = samples[start + i] * HANN_WINDOW[i];
      imag[i] = 0;
    }

    fftRadix2(real, imag);

    for (let b = 1; b < halfBins; b++) {
      const magSq = real[b] * real[b] + imag[b] * imag[b];
      powerAccum[b] += magSq;
    }
    validFrames++;
  }

  if (validFrames === 0) validFrames = 1;

  const binHz = sampleRate / FFT_SIZE;
  const dbSpectrum = new Float32Array(halfBins);
  for (let b = 1; b < halfBins; b++) {
    const avgPower = powerAccum[b] / validFrames;
    dbSpectrum[b] = 10 * Math.log10(avgPower + 1e-20);
  }

  return { dbSpectrum, binHz };
}

// Hitung energi rata-rata pada tiap frekuensi ISO menggunakan rentang oktaf
function sampleBands(dbSpectrum, binHz, octaveFraction) {
  return ISO_BANDS.map(centerFreq => {
    const lowFreq = centerFreq / Math.pow(2, octaveFraction);
    const highFreq = centerFreq * Math.pow(2, octaveFraction);

    let sumDb = 0;
    let count = 0;

    const startBin = Math.max(1, Math.floor(lowFreq / binHz));
    const endBin = Math.min(dbSpectrum.length - 1, Math.ceil(highFreq / binHz));

    for (let b = startBin; b <= endBin; b++) {
      sumDb += dbSpectrum[b];
      count++;
    }

    return count > 0 ? sumDb / count : -100;
  });
}

// Encoder 24-bit PCM WAV (3 bytes/sample little-endian) dengan TPDF dither 1 LSB
function encodeWav24Bit(channelBuffers, sampleRate) {
  const numChannels = Array.isArray(channelBuffers) ? channelBuffers.length : 0;
  const numSamples = numChannels > 0 && channelBuffers[0] ? channelBuffers[0].length : 0;
  const bytesPerSample = 3;
  const blockAlign = numChannels * bytesPerSample;
  const byteRate = sampleRate * blockAlign;
  const dataSize = numSamples * blockAlign;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  const writeString = (offset, str) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  // RIFF chunk descriptor
  writeString(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeString(8, 'WAVE');

  // fmt sub-chunk
  writeString(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);           // 1 = PCM
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, 24, true);          // 24-bit

  // data sub-chunk
  writeString(36, 'data');
  view.setUint32(40, dataSize, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    for (let ch = 0; ch < numChannels; ch++) {
      const chData = channelBuffers[ch];
      const raw = chData && i < chData.length ? chData[i] : 0;
      const sample = Math.max(-1, Math.min(1, raw));

      // Triangular PDF (TPDF) dither 1 LSB sebelum pembulatan ke 24-bit
      const tpdf = Math.random() - Math.random();
      const scaled = sample < 0
        ? (sample * 8388608) + tpdf
        : (sample * 8388607) + tpdf;

      let intVal = Math.round(scaled);
      if (intVal > 8388607) intVal = 8388607;
      if (intVal < -8388608) intVal = -8388608;

      view.setUint8(offset, intVal & 0xff);
      view.setUint8(offset + 1, (intVal >> 8) & 0xff);
      view.setUint8(offset + 2, (intVal >> 16) & 0xff);
      offset += 3;
    }
  }

  return new Blob([buffer], { type: 'audio/wav' });
}

self.onmessage = (e) => {
  const { type } = e.data;

  if (type === 'ANALYZE') {
    const {
      refSamples,
      refSampleRate,
      tgtSamples,
      tgtSampleRate,
      octaveFraction
    } = e.data;

    const specRef = computeAverageSpectrum(refSamples, refSampleRate);
    const specTgt = computeAverageSpectrum(tgtSamples, tgtSampleRate);

    const refBands = sampleBands(specRef.dbSpectrum, specRef.binHz, octaveFraction);
    const tgtBands = sampleBands(specTgt.dbSpectrum, specTgt.binHz, octaveFraction);

    const rawDiffs = ISO_BANDS.map((_, i) => refBands[i] - tgtBands[i]);

    // Rata-rata offset di area mid (200 Hz - 5 kHz, index 10 s/d 24)
    let midSum = 0;
    let midCount = 0;
    for (let i = 10; i <= 24; i++) {
      midSum += rawDiffs[i];
      midCount++;
    }
    const midOffset = midSum / midCount;

    const bands = ISO_BANDS.map((freq, i) => ({
      freq,
      refDb: refBands[i],
      tgtDb: tgtBands[i],
      rawDiff: rawDiffs[i] - midOffset
    }));

    self.postMessage({ type: 'RESULT', bands });
  }

  if (type === 'ENCODE_WAV_24') {
    const { channelBuffers, sampleRate } = e.data;
    const blob = encodeWav24Bit(channelBuffers, sampleRate);
    self.postMessage({ type: 'WAV_24_READY', blob });
  }
};
