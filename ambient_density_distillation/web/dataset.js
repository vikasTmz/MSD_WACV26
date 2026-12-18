"use strict";

// The introduction uses the same centered class A samples and geometry as the demo.
(() => {
  const canvas = $("dataset-plot");
  const ctx = canvas.getContext("2d");
  const slider = $("dataset-sigma");
  const buttons = [...document.querySelectorAll(".dataset-views button")];
  const labels = [
    "Samples from the fractal mixture",
    "248 Gaussian means and their two-standard-deviation ellipses",
    "Fractal density, darker where more probable",
    "Score directions pointing toward higher density"
  ];
  const w = canvas.width, h = canvas.height;
  const scale = h / 1.46;
  const noise = Float32Array.from(truth, normal);
  const heatmap = document.createElement("canvas");
  let view = 0;
  let pending;

  // Convolution with isotropic N(0, sigma² I) adds sigma² to both diagonal
  // entries of each covariance. Store the inverse for density and score queries.
  function components(sigma) {
    const result = [];
    for (const [x, y, dx, dy, weight, a, b, c] of trees.A) {
      const xx = a*a + sigma*sigma, xy = a*b, yy = b*b + c*c + sigma*sigma;
      const det = xx*yy - xy*xy;
      for (let i = 0; i < 8; i++) {
        const f = .07 + .86*i/7;
        result.push({
          x: x + f*dx - .052, y: y + f*dy - .616,
          xx, xy, yy, A: yy/det, B: -xy/det, C: xx/det,
          logPeak: Math.log(weight / (8*total*2*Math.PI*Math.sqrt(det)))
        });
      }
    }
    return result;
  }

  function drawSamples(sigma) {
    ctx.fillStyle = "rgba(216,74,16,.72)";
    for (let i = 0; i < truth.length; i += 2) {
      const x = truth[i] + sigma*noise[i];
      const y = truth[i+1] + sigma*noise[i+1];
      ctx.moveTo(x + .005, y);
      ctx.arc(x, y, .005, 0, Math.PI*2);
      if (i % 64 === 62) {
        ctx.fill();
        ctx.beginPath();
      }
    }
    ctx.fill();
  }

  function drawComponents(mix) {
    for (const {x, y, xx, xy, yy} of mix) {
      const diff = Math.hypot(xx-yy, 2*xy);
      const major = Math.sqrt(2*(xx+yy+diff));
      const minor = Math.sqrt(2*(xx+yy-diff));
      ctx.strokeStyle = "rgba(199,71,19," + Math.min(.66, .014/major) + ")";
      ctx.lineWidth = 1.6/scale;
      ctx.beginPath();
      ctx.ellipse(x, y, major, minor, Math.atan2(2*xy, xx-yy)/2, 0, Math.PI*2);
      ctx.stroke();
    }
    ctx.fillStyle = "#a4340a";
    for (const {x, y} of mix) {
      ctx.beginPath();
      ctx.arc(x, y, .006, 0, Math.PI*2);
      ctx.fill();
    }
  }

  function drawDensity(mix, sigma) {
    // Fewer pixels suffice at high noise. Only rasterize within five standard
    // deviations of each component. Apply log contrast to reveal thin branches.
    const width = heatmap.width = Math.round(Math.max(180, 600/(1+sigma*32)));
    const height = heatmap.height = Math.round(width*h/w);
    const unit = scale*width/w;
    const values = new Float32Array(width*height);
    let peak = 0;
    for (const g of mix) {
      const cx = width/2 + g.x*unit, cy = height/2 - g.y*unit;
      const rx = 5*Math.sqrt(g.xx)*unit, ry = 5*Math.sqrt(g.yy)*unit;
      const left = Math.max(0, Math.floor(cx-rx)), right = Math.min(width, cx+rx);
      const bottom = Math.min(height, cy+ry);
      for (let j = Math.max(0, Math.floor(cy-ry)); j < bottom; j++) {
        const dy = (cy-j-.5)/unit;
        for (let i = left; i < right; i++) {
          const dx = (i+.5-cx)/unit;
          const q = g.A*dx*dx + 2*g.B*dx*dy + g.C*dy*dy;
          const value = values[j*width+i] += Math.exp(g.logPeak-.5*q);
          peak = Math.max(peak, value);
        }
      }
    }
    const layer = heatmap.getContext("2d");
    const image = layer.createImageData(width, height);
    for (let i = 0; i < values.length; i++) {
      const u = Math.log1p(40*values[i]/peak)/Math.log(41);
      image.data.set([255-106*u*u, 255-211*u, 255-246*u, 255], 4*i);
    }
    layer.putImageData(image, 0, 0);
    ctx.save();
    ctx.resetTransform();
    ctx.globalAlpha = view === 3 ? .64 : 1;
    ctx.drawImage(heatmap, 0, 0, w, h);
    ctx.restore();
  }

  function drawScores(mix) {
    ctx.strokeStyle = "#17665e";
    ctx.lineWidth = 2.25/scale;
    ctx.lineCap = "round";
    ctx.beginPath();
    for (let j = -6; j <= 6; j++) {
      for (let i = -8; i <= 8; i++) {
        const x = i*.1, y = j*.1;
        let sx = 0, sy = 0, max = -Infinity;
        // Stable weighted sum of component scores. The posterior normalizer
        // cancels because the arrows show the direction only.
        for (const g of mix) {
          const dx = g.x-x, dy = g.y-y;
          const u = g.A*dx + g.B*dy, v = g.B*dx + g.C*dy;
          const logp = g.logPeak - (dx*u + dy*v)/2;
          if (logp > max) {
            const factor = Math.exp(max-logp);
            sx *= factor;
            sy *= factor;
            max = logp;
          }
          const weight = Math.exp(logp-max);
          sx += u*weight;
          sy += v*weight;
        }
        const length = Math.hypot(sx, sy);
        if (!length) continue;
        const dx = .031*sx/length, dy = .031*sy/length;
        ctx.moveTo(x-dx, y-dy);
        ctx.lineTo(x+dx, y+dy);
        ctx.lineTo(x+.38*dx-.45*dy, y+.38*dy+.45*dx);
        ctx.moveTo(x+dx, y+dy);
        ctx.lineTo(x+.38*dx+.45*dy, y+.38*dy-.45*dx);
      }
    }
    ctx.stroke();
  }

  function render() {
    const sigma = slider.valueAsNumber;
    ctx.resetTransform();
    ctx.clearRect(0, 0, w, h);
    ctx.setTransform(scale, 0, 0, -scale, w/2, h/2);
    ctx.beginPath();
    if (view === 0) {
      drawSamples(sigma);
    } else {
      const mix = components(sigma);
      if (view === 1) drawComponents(mix);
      else drawDensity(mix, sigma);
      if (view === 3) drawScores(mix);
    }
    canvas.setAttribute("aria-label", labels[view] + ", noise σ = " + sigma);
  }

  function update() {
    slider.style.setProperty("--progress", (100*slider.valueAsNumber/Number(slider.max))+"%");
    $("dataset-value").value = slider.valueAsNumber.toFixed(3);
    cancelAnimationFrame(pending);
    pending = requestAnimationFrame(render);
  }
  buttons.forEach((button, index) => {
    button.addEventListener("click", () => {
      view = index;
      buttons.forEach((b, i) => pressed(b, i === view));
      update();
    });
  });
  slider.addEventListener("input", update);
  update();
})();
