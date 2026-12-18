"use strict";

// Loaded on the first request, including when the demo is opened via file://.
let loadingLoss = false;
function requestLandscapes() {
  if (loadingLoss || typeof lossGrids !== "undefined") return;
  loadingLoss = true;
  const script = document.createElement("script");
  script.src = "./data/landscapes.js?rev=" + experiment.landscapes.revision;
  script.onload = () => {
    loadingLoss = false;
    updateLossControls();
    draw();
  };
  script.onerror = () => {
    loadingLoss = false;
    $("loss").checked = false;
    updateLossControls();
    $("lossNote").hidden = !dist;
    $("lossNote").textContent = "Could not load landscapes. Toggle to retry.";
    script.remove();
  };
  document.head.append(script);
}

function updateLossControls() {
  $("lossLabel").hidden = !dist || !experiment.landscapes;
  $("lossDetailLabel").hidden = !dist || !experiment.landscapes ||
    !enlarged || !experiment.methods.includes(enlarged.method.key);
  $("lossDetail").checked = $("loss").checked;
  $("lossNote").hidden = !dist || !$("loss").checked;
  $("lossNote").textContent = loadingLoss ? "Loading landscapes…" :
    "Darker blue shows lower initial loss within each plot. Contours stay fixed during playback.";
}

// Interpolate the scalar field before assigning contour bands. Row zero is
// y_min, so the plot's usual upward-pointing y transform also applies here.
function contourImage(encoded, size) {
  const n = experiment.landscapes.side;
  const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
  const raw = new DataView(bytes.buffer);
  const loss = Float32Array.from({length:n*n}, (_, i) => raw.getUint16(2*i,true)/65535);
  // Show the full range when the minimum is outside the usual view.
  // Otherwise use the same low-loss cutoff as the original figure.
  const [low, high] = experiment.landscapes.bounds;
  const minIndex = loss.indexOf(0);
  const delta = (high-low)/(n-1);
  const minX = low+(minIndex%n)*delta;
  const minY = low+Math.floor(minIndex/n)*delta;
  const full = Math.abs(minX-.052)>.835 || Math.abs(minY-.616)>.75;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  const pixels = ctx.createImageData(size, size);
  const colors = [
    [83,141,193],[95,153,204],[110,166,214],[127,178,221],[145,191,228],
    [162,203,234],[178,214,240],[193,222,244],[207,230,247],[219,236,249],
    [230,241,251],[239,247,253],[246,250,254]
  ];
  const step = (n-1)/size;
  for (let y=0; y<size; ++y) {
    const v=(y+.5)*step, row=Math.floor(v), fy=v-row;
    for (let x=0; x<size; ++x) {
      const u=(x+.5)*step, col=Math.floor(u), fx=u-col;
      const k=row*n+col;
      const a=loss[k]*(1-fx)+loss[k+1]*fx;
      const b=loss[k+n]*(1-fx)+loss[k+n+1]*fx;
      const value=(a*(1-fy)+b*fy)/(full ? 1 : .18);
      if (value>=1) continue;
      const level=(full ? value : Math.sqrt(value))*colors.length;
      const band=Math.floor(level);
      const color=colors[band];
      const line=level-band<.055 ? .92 : 1;
      const i=4*(y*size+x);
      pixels.data[i]=color[0]*line;
      pixels.data[i+1]=color[1]*line;
      pixels.data[i+2]=color[2]*line;
      pixels.data[i+3]=224;
    }
  }
  ctx.putImageData(pixels,0,0);
  return canvas;
}

function renderLandscape(panel, ctx) {
  if (!dist || !$("loss").checked || typeof lossGrids === "undefined" ||
      !experiment.methods.includes(panel.method.key)) return;
  if (!panel.contours) {
    const encoded = lossGrids[trackName(panel.method, panel.D)];
    panel.contours = contourImage(encoded, panel === enlarged ? 1536 : 640);
  }
  const [low, high] = experiment.landscapes.bounds;
  ctx.drawImage(panel.contours, low-.052, low-.616, high-low, high-low);
}
