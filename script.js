const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.27.0/dist/';
const TILE = 144, PAD = 8, CORE = TILE - 2 * PAD;
const $ = id => document.getElementById(id);
const video = $('video'), after = $('after'), before = $('before');
const canvas = () => document.createElement('canvas');
const src = canvas(), tile = canvas();
tile.width = tile.height = TILE * 4;
let file, session, ort, mb, conversion, busy = false, cpu = false;

const say = text => $('status').textContent = text;
const scale = () => +document.querySelector('[name=s]:checked').value;
const even = n => Math.round(n / 2) * 2;

function size() {
  const s = scale();
  return [even(video.videoWidth * s), even(video.videoHeight * s)];
}

function refresh() {
  document.querySelectorAll('[name=s]').forEach(r => {
    const w = video.videoWidth * r.value, h = video.videoHeight * r.value;
    r.disabled = busy || Math.max(w, h) > 3840 || Math.min(w, h) > 2160;
  });
  const checked = document.querySelector('[name=s]:checked');
  if (file && checked.disabled && !busy) {
    const ok = [...document.querySelectorAll('[name=s]:not(:disabled)')].pop();
    if (ok) ok.checked = true;
  }
  const ready = file && !busy && !document.querySelector('[name=s]:checked').disabled;
  $('preview').disabled = !ready;
  $('run').disabled = !ready || cpu;
  $('file').disabled = busy;
}

async function load() {
  if (session) return;
  say('Loading the AI model…');
  ort = await import(ORT + 'ort.webgpu.min.mjs');
  ort.env.wasm.wasmPaths = ORT;
  session = await ort.InferenceSession.create('model.onnx', { executionProviders: [cpu ? 'wasm' : 'webgpu'] });
}

// Upscale the frame in `src` into `out`, one tile at a time.
async function enhance(out) {
  const W = src.width, H = src.height, [OW, OH] = size();
  out.width = OW; out.height = OH;
  const px = src.getContext('2d').getImageData(0, 0, W, H).data;
  const o = out.getContext('2d'), t = tile.getContext('2d');
  const input = new Float32Array(3 * TILE * TILE), area = TILE * TILE;
  for (let y = 0; y < H; y += CORE) for (let x = 0; x < W; x += CORE) {
    for (let j = 0; j < TILE; j++) for (let i = 0; i < TILE; i++) {
      const sx = Math.min(W - 1, Math.max(0, x + i - PAD));
      const sy = Math.min(H - 1, Math.max(0, y + j - PAD));
      for (let c = 0; c < 3; c++) input[c * area + j * TILE + i] = px[(sy * W + sx) * 4 + c] / 255;
    }
    if (cpu) {
      say(`Enhancing on the processor: part ${Math.floor(y / CORE) * Math.ceil(W / CORE) + x / CORE + 1} of ${Math.ceil(W / CORE) * Math.ceil(H / CORE)}…`);
      await new Promise(r => setTimeout(r));
    }
    const result = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, TILE, TILE]) });
    const data = result[session.outputNames[0]].data;
    const img = t.createImageData(TILE * 4, TILE * 4), n = img.width * img.height;
    for (let p = 0; p < n; p++) {
      for (let c = 0; c < 3; c++) img.data[p * 4 + c] = data[c * n + p] * 255;
      img.data[p * 4 + 3] = 255;
    }
    t.putImageData(img, 0, 0);
    const x0 = Math.round(x * OW / W), x1 = Math.round((x + CORE) * OW / W);
    const y0 = Math.round(y * OH / H), y1 = Math.round((y + CORE) * OH / H);
    o.drawImage(tile, PAD * 4, PAD * 4, CORE * 4, CORE * 4, x0, y0, x1 - x0, y1 - y0);
  }
}

async function task(fn) {
  busy = true; refresh();
  try { await fn(); }
  catch (e) { console.error(e); say(e.message || 'Processing failed. Try a shorter or smaller video.'); }
  busy = false; conversion = null;
  $('cancel').hidden = $('bar').hidden = true;
  refresh();
}

$('file').onchange = e => {
  const f = e.target.files[0];
  file = null; $('compare').hidden = $('save').hidden = video.hidden = true;
  if (!f) return refresh();
  if (f.size > 100e6) { say('That file is over 100 MB. Choose a smaller one.'); return refresh(); }
  URL.revokeObjectURL(video.src);
  video.onloadeddata = () => {
    if (video.duration > 60) say('That video is over 60 seconds. Trim it first.');
    else { file = f; video.hidden = false; $('status').after(video); say('Ready. Preview one frame first.'); }
    refresh();
  };
  video.onerror = () => say('This browser cannot open that video. Try an MP4.');
  video.src = URL.createObjectURL(f);
};

document.querySelector('fieldset').onchange = () => { $('compare').hidden = $('save').hidden = true; refresh(); };
$('wipe').oninput = e => before.style.clipPath = `inset(0 ${100 - e.target.value}% 0 0)`;

$('preview').onclick = () => task(async () => {
  await load();
  src.width = video.videoWidth; src.height = video.videoHeight;
  src.getContext('2d', { willReadFrequently: true }).drawImage(video, 0, 0);
  say('Enhancing one frame…');
  const start = performance.now();
  await enhance(after);
  const secs = (performance.now() - start) / 1000;
  [before.width, before.height] = size();
  before.getContext('2d').drawImage(src, 0, 0, before.width, before.height);
  $('compare').hidden = false;
  say(cpu ? 'Original on the left, AI on the right. Full video upscaling is not available on this device.' : `Original on the left, AI on the right. At 30 frames a second, the whole video needs about ${Math.ceil(secs * video.duration * 30 / 60)} minutes.`);
});

$('run').onclick = () => task(async () => {
  await load();
  mb ||= await import('https://cdn.jsdelivr.net/npm/mediabunny@1.65.0/dist/bundles/mediabunny.min.mjs');
  const input = new mb.Input({ source: new mb.BlobSource(file), formats: mb.ALL_FORMATS });
  const output = new mb.Output({ format: new mb.Mp4OutputFormat(), target: new mb.BufferTarget() });
  const out = canvas(), [w, h] = size();
  conversion = await mb.Conversion.init({ input, output, video: {
    processedWidth: w, processedHeight: h, forceTranscode: true, allowRotationMetadata: false,
    process: async sample => {
      src.width = sample.displayWidth; src.height = sample.displayHeight;
      sample.draw(src.getContext('2d', { willReadFrequently: true }), 0, 0);
      await enhance(out);
      return out;
    }
  }});
  if (!conversion.isValid || conversion.discardedTracks.length) throw new Error('This device cannot save that video at this size. Try a lower scale or an MP4.');
  conversion.onProgress = p => { $('bar').value = p; say(`Upscaling: ${Math.floor(p * 100)}%. Keep this tab open.`); };
  $('cancel').hidden = $('bar').hidden = false; $('bar').value = 0;
  await conversion.execute();
  const link = $('save');
  URL.revokeObjectURL(link.href);
  link.href = URL.createObjectURL(new Blob([output.target.buffer], { type: 'video/mp4' }));
  link.download = 'clearclip.mp4'; link.hidden = false;
  say('Done. Your video is ready.');
});

// Some browsers expose WebGPU but give no graphics adapter, so ask for one.
async function detect() {
  const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
  cpu = !adapter;
  if (cpu || !window.VideoEncoder) {
    cpu = true;
    $('notice').hidden = false;
  }
  refresh();
}
detect();

$('cancel').onclick = () => conversion?.cancel();
