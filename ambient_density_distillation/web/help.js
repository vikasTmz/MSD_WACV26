"use strict";

// Read the controls when opening a note, including in the dimension comparison.
const help = (() => {
  const byId = id => document.getElementById(id);
  const box = byId("help"), body = byId("helpContent");
  const close = box.querySelector("button");
  const eq = text => '<span class="formula">' + text + '</span>';
  const cite = key => '<span data-paper="' + key + '"></span>';
  const row = (active, name, paper, text) =>
    '<p class="choice"' + (active ? ' aria-current="true"' : '') + '><strong>' +
    name + '</strong>' + cite(paper) + ' ' + text + '</p>';

  function note(key) {
    const run = experiment.run;
    const flow = experiment.forms[byId("form").selectedIndex] === "flow";
    const model = byId("model").value;
    const heun = byId("sampler").selectedIndex === 0;
    const solver = heun ? "Heun" : "DDIM";
    const path = flow ? "Flow matching" : "VP diffusion";
    const v = flow ? "v = x − ε" : "v = α<sub>t</sub>ε − σ<sub>t</sub>x";
    const mix = "z<sub>t</sub> = α<sub>t</sub>x + σ<sub>t</sub>ε";
    const predictionNote = model === "learned"
      ? "Each target has its own trained network."
      : "All three targets use the same clean estimate here, so their results coincide.";
    const heunStep = "z<sub>t+1</sub> = z<sub>t</sub> + Δt (f₁ + f₂) / 2";
    const ddimStep = "z<sub>t+1</sub> = α<sub>t+1</sub> x̂ + σ<sub>t+1</sub> ε̂";
    const gradient = (title, text, formula) => [title, '<p>' + text + cite(key) +
      '</p>' + eq(formula) + '<p>Here, <var>g</var> is the gradient passed to Adam.</p>'];

    switch (key) {
      case "sampling":
        return ["Sampling", '<p>All three prediction targets start from the same Gaussian noise. ' +
          solver + ' takes ' + run.steps + ' steps toward clean samples' + cite(heun ? "edm" : "ddim") + '.</p>' +
          eq("z<sub>start</sub> ∼ 𝒩 (0, I<sub>D</sub> )") +
          '<p>Compare how well each prediction target recovers the branches. ' + predictionNote + '</p>'];
      case "distillation":
        return ["Distillation", '<p>Each method starts from the same grid. A fixed denoiser guides ' +
          run.optimization.iterations + ' Adam updates to the particle positions' + cite("msd") + '.</p>' +
          eq("x<sub>k+1</sub> = AdamStep(x<sub>k</sub>, g<sub>k</sub>)") +
          '<p>The methods differ in how they estimate the gradient <var>g</var>. Heun samples from noise for comparison.</p>'];
      case "form":
        return ["Formulation", '<p>Time runs from Gaussian noise ε at 0 to clean data <var>x</var> at 1.</p>' +
          eq(mix) +
          row(flow, "Flow matching", "flow", 'uses a straight line.' + eq("α<sub>t</sub> = t,　σ<sub>t</sub> = 1 − t")) +
          row(!flow, "VP diffusion", "vp", 'uses a variance-preserving schedule.' +
            eq("α<sub>t</sub> = sin(πt / 2),　σ<sub>t</sub> = cos(πt / 2)"))];
      case "model":
        return ["Denoiser", '<p>Given a noisy point <var>z</var>, estimate the mean clean point.</p>' +
          eq("x̂ = 𝔼[x | z, t]") +
          row(model === "learned", "Learned", "jit", "A neural network predicts a target that we convert to a clean estimate.") +
          row(model === "ideal", "Ideal", "edm", "Average " + run.references.toLocaleString("en-US") + " fixed samples, weighted by how likely each is to produce the observation.") +
          row(model === "analytical", "Analytical", "autoguidance", "Use the exact score of the Gaussian mixture to recover the mean.")];
      case "prediction":
      case "x":
      case "ε":
      case "v": {
        const target = key === "prediction" ? ["x","ε","v"][byId("prediction").selectedIndex] : key;
        return [path + " targets", eq(flow ? "z<sub>t</sub> = tx + (1 − t)ε" : mix) +
          row(target === "x", "x-prediction", "jit", "Predict the clean point <var>x</var>.") +
          row(target === "ε", "ε-prediction", "ddim", "Predict the Gaussian noise ε.") +
          row(target === "v", "v-prediction", flow ? "flow" : "vp",
            (flow ? "Predict the displacement from noise to data." : "Predict velocity with respect to the noise angle.") + eq(v)) +
          '<p>' + predictionNote + '</p>'];
      }
      case "sampler":
        return ["Sampler", '<p>Both solvers take ' + run.steps + ' deterministic steps.</p>' +
          row(heun, "Heun", "edm", "Average the slopes at the current point and a trial point. The last step uses only the first slope." + eq(heunStep)) +
          row(!heun, "DDIM", "ddim", "Remix the predicted clean point and noise at the next noise level." + eq(ddimStep))];
      case "dimension":
        return ["Ambient dimension", '<p>A fixed matrix <var>P</var> embeds the fractal in a 2D plane. Noise spans all <var>D</var> dimensions' + cite("jit") + '.</p>' +
          eq("y = Px,　P<sup>⊤</sup>P = I₂") +
          '<p>The plots show <var>P</var><sup>⊤</sup><var>y</var>, so errors perpendicular to the plane are invisible.</p>'];
      case "truth":
        return ["Ground truth", '<p>These points come directly from the fractal mixture' + cite("autoguidance") +
          '. Each of the 31 branches contains eight Gaussians.</p>' + eq("p(x) = ∑ᵢ wᵢ 𝒩(x | μᵢ, Σᵢ)") +
          '<p>Compare the density along the branches as well as their shape.</p>'];
      case "heun":
        return ["Heun baseline", '<p>This is the same ' + run.steps + '-step sampler as in Sampling' + cite("edm") +
          '. It starts from Gaussian noise and averages the slopes at the current and trial points.</p>' +
          eq(heunStep) + '<p>Playback aligns its final step with the last optimization step.</p>'];
      case "sds":
        return gradient("Score distillation sampling",
          "Add Gaussian noise to particle <var>x</var>. Denoise the result to get x̂, then average the scaled residual over noise draws",
          "z = x + σε,　g = 𝔼[(x − x̂) / σ]");
      case "vsd":
        return gradient("Variational score distillation",
          "Denoise the same noisy point twice. Compare the estimate from the current particle cloud with the target denoiser’s estimate",
          "g = 𝔼[(x̂<sub>particles</sub> − x̂<sub>target</sub>) / σ]");
      case "sdi":
        return gradient("Score distillation via inversion",
          "Follow a deterministic inversion path from particle <var>x</var> to noise level σ. Denoise that endpoint to get x̂. The noise level decreases during optimization",
          "g = (x − x̂) / σ");
      case "msd":
        return gradient("Mean-shift distillation",
          "Denoise several noise draws while pulling each trajectory toward particle <var>x</var>. Their mean endpoint gives a local target. A shrinking bandwidth keeps later draws closer to <var>x</var>",
          "g = x − mean(z<sub>end</sub>)");
    }
  }

  let anchor = null, pinned = false, timer;
  function position() {
    if (!anchor) return;
    const r = anchor.getBoundingClientRect();
    const w = document.documentElement.clientWidth, h = window.innerHeight;
    if (!anchor.isConnected || r.bottom <= 0 || r.top >= h || !r.width) return dismiss();
    const left = (r.left + r.right - box.offsetWidth) / 2;
    const below = r.bottom + 8, above = r.top - box.offsetHeight - 8;
    const top = below + box.offsetHeight > h - 10 && above >= 10 ? above : below;
    box.style.left = Math.max(10, Math.min(left, w - box.offsetWidth - 10)) + "px";
    box.style.top = Math.max(10, Math.min(top, h - box.offsetHeight - 10)) + "px";
  }

  function dismiss(restore = false) {
    clearTimeout(timer);
    if (!anchor) return;
    const previous = anchor;
    anchor = null;
    pinned = false;
    box.hidden = true;
    previous.setAttribute("aria-expanded", "false");
    if (restore) previous.focus({preventScroll:true});
  }

  function show(trigger, pin) {
    dismiss();
    anchor = trigger;
    pinned = pin;
    const [title, content] = note(trigger.dataset.help);
    byId("helpTitle").textContent = title;
    body.innerHTML = content;
    for (const marker of body.querySelectorAll("[data-paper]")) {
      marker.replaceWith(createCitation(marker.dataset.paper));
    }
    trigger.setAttribute("aria-expanded", "true");
    box.hidden = false;
    box.scrollTop = 0;
    position();
    if (pin) close.focus({preventScroll:true});
  }

  function leave() {
    clearTimeout(timer);
    if (!pinned) timer = setTimeout(dismiss, 240);
  }

  function button(key, name, info = false) {
    const trigger = document.createElement("button");
    trigger.type = "button";
    trigger.dataset.help = key;
    trigger.setAttribute("aria-label", "About " + name);
    trigger.setAttribute("aria-controls", "help");
    trigger.setAttribute("aria-expanded", "false");
    trigger.setAttribute("aria-haspopup", "dialog");
    if (info) {
      trigger.className = "info";
      trigger.innerHTML = '<svg width="15" height="15" viewBox="0 0 18 18" aria-hidden="true">' +
        '<circle cx="9" cy="9" r="7.5" fill="none" stroke="currentColor" stroke-width="1.4"/>' +
        '<path d="M9 8v5M9 5.2v.2" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>';
    }
    trigger.onclick = () => pinned && anchor === trigger ? dismiss(true) : show(trigger, true);
    trigger.onpointerenter = event => {
      if (event.pointerType !== "mouse" || pinned) return;
      clearTimeout(timer);
      if (trigger !== anchor) timer = setTimeout(() => show(trigger, false), 260);
    };
    trigger.onpointerleave = leave;
    return trigger;
  }

  for (const tab of document.querySelectorAll(".modes [aria-pressed]")) {
    tab.after(button(tab.id, tab.textContent.trim(), true));
  }
  for (const label of document.querySelectorAll(".settings label")) {
    label.after(button(label.htmlFor, label.textContent, true));
  }
  document.querySelector(".dimLabel").append(button("dimension", "ambient dimension", true));

  box.onpointerenter = () => clearTimeout(timer);
  box.onpointerleave = leave;
  close.onclick = () => dismiss(true);
  body.onclick = event => {
    if (event.target.closest("a")) dismiss();
  };
  function outside(event) {
    if (!box.contains(event.target) && !event.target.closest("[data-help]")) dismiss();
  }
  document.addEventListener("pointerdown", outside);
  document.addEventListener("focusin", outside);
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && anchor) dismiss(pinned);
  });
  window.addEventListener("scroll", position, {passive:true});
  window.addEventListener("resize", position);
  new ResizeObserver(position).observe(box);
  return {button, dismiss};
})();
