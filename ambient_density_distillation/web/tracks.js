"use strict";
// Classic scripts keep the demo usable from both file:// and a static web host.
// Only request tracks for the current view. Pending loads are shared between panels.
const loadedTracks = new Map();
const pendingTracks = new Map();

function receiveTrack([name, rev, frames, count, scale, encoded]) {
  const task = pendingTracks.get(name);
  if (!task) return;
  if (rev !== experiment.tracks[name]) {
    task.reject(new Error("Stale track. Reload the page."));
    return;
  }
  task.received = true;
  decodeTrack(frames, count, scale, encoded).then(task.resolve, task.reject);
}

async function decodeTrack(frames, count, scale, encoded) {
  const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
  const data = new Uint8Array(await new Response(stream).arrayBuffer());
  const size = frames * count * 2;
  if (data.length !== size * 2) throw new Error("Invalid track length");
  const values = new Float32Array(size);
  const prev = new Int16Array(count * 2);
  for (let i = 0; i < size; ++i) {
    const j = i % prev.length;
    prev[j] += data[i] | (data[i + size] << 8);
    values[i] = Math.sinh(prev[j] / scale) - (j % 2 ? .616 : .052);
  }
  return {frames, count, values};
}

function loadTrack(name) {
  if (loadedTracks.has(name)) {
    const hit = loadedTracks.get(name);
    loadedTracks.delete(name);
    loadedTracks.set(name, hit);
    return hit;
  }
  const script = document.createElement("script");
  const promise = new Promise((resolve, reject) => {
    const task = {resolve, reject, received:false};
    pendingTracks.set(name, task);
    script.src = "./data/" + name + ".js?rev=" + experiment.tracks[name];
    script.onerror = () => reject(new Error("Missing track " + name));
    script.onload = () => {
      if (!task.received) reject(new Error("Invalid track " + name));
    };
    document.head.append(script);
  }).catch(error => {
    loadedTracks.delete(name);
    throw error;
  }).finally(() => {
    pendingTracks.delete(name);
    script.remove();
    // Keep enough decoded paths for two full comparisons.
    for (const key of loadedTracks.keys()) {
      if (loadedTracks.size <= 60) break;
      if (!pendingTracks.has(key)) loadedTracks.delete(key);
    }
  });
  loadedTracks.set(name, promise);
  return promise;
}
