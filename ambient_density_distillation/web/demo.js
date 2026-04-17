// Replay cached, projected samples. Only the independent ground truth is sampled here.
"use strict";
const $ = id => document.getElementById(id);
const paths = {
  paper: "M6 2h8l5 5v15H5V2h1M14 2v6h5M9 12h6M9 16h5",
  git: "M9 21v-3c-4 1-4-2-6-2m12 5v-3.5c0-1-.3-1.6-.8-2 3.6-.4 6.3-1.8 6.3-6 0-1.4-.5-2.6-1.5-3.5.2-1.1.1-2.5-.4-3.5-1 0-2.4.6-3.7 1.5a15 15 0 0 0-6 0C7.5 3 6.2 2.5 5 2.5 4.6 3.6 4.6 5 5 6 4 7 3.5 8.2 3.5 9.5c0 4.2 2.7 5.6 6.3 6-.5.4-.8 1-.8 2",
  samples:[ [3,10],[6,16],[7,5],[10,10],[13,19],[14,4],[15,13],[20,8],[21,17] ].map(([x,y])=>"M"+x+" "+y+"h.01").join(""),
  target:"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 12h.1",
  grid:"M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  reset:"M3 10a9 9 0 1 1 2 8M3 4v6h6",
  loop:"M3 11V9a4 4 0 0 1 4-4h13l-3-3m0 6 3-3M21 13v2a4 4 0 0 1-4 4H4l3 3m0-6-3 3",
  prev:"M6 5v14M18 5 9 12l9 7z", next:"M18 5v14M6 5l9 7-9 7z",
  play:"M7 4.5v15l12-7.5z",pause:"M6 5h4v14H6zM14 5h4v14h-4z",
  expand:"M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5",
  close:"M5 5l14 14M5 19 19 5"
};
function icon(key){
  const fill = ["prev","next","play","pause"].includes(key) ? "currentColor" : "none";
  const size = ["samples","target","play"].includes(key) ? 20 : 17;
  return '<svg aria-hidden="true" width="'+size+'" height="'+size+'" viewBox="0 0 24 24" fill="'+fill+'" stroke="currentColor" stroke-width="'+(key==="samples"?3.3:1.75)+'" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[key]+'"/></svg>';
}
document.querySelectorAll("[data-icon]").forEach(el=>el.innerHTML=icon(el.dataset.icon));

const dimensions = experiment.dimensions;
const reference = {name:"Ground truth", color:"#df591b", key:"truth"};
const heun = {name:"Heun",color:"#098578",key:"heun"};
const sampling = [reference, {name:"x-prediction",color:"#008a80",key:"x"},
  {name:"ε-prediction",color:"#3167d7",key:"ε"}, {name:"v-prediction",color:"#8750c8",key:"v"}];
const distillation = [reference, heun, {name:"SDS",color:"#3868d5",key:"sds"},
  {name:"VSD",color:"#9060c8",key:"vsd"}, {name:"SDI",color:"#c24674",key:"sdi"},
  {name:"MSD",color:"#1f303a",key:"msd"}];
let dist = false, dimension = 16, compare = false, step = 50, limit = 50;
let playing = false, repeat = false, speed = 1, tick = 0;
let outlinePath;
let panels = [], enlarged = null, hover = -1;
const plotRoot = $("plots"), timeline = document.querySelector(".timeline");
const group = document.querySelector(".dimensions");
const motion = window.matchMedia("(prefers-reduced-motion: reduce)");

// Draw a deterministic sample from the reference mixture, using eight centers per branch.
let seed = 423;
function uniform(){
  seed = (Math.imul(seed,1664525)+1013904223)>>>0;
  return (seed+.5)/4294967296;
}
const normal = ()=>Math.sqrt(-2*Math.log(uniform()))*Math.cos(2*Math.PI*uniform());
const total = trees.A.reduce((s,b)=>s+b[4],0);
const truth = new Float32Array(4900*2);
for(let i=0;i<truth.length;i+=2){
  let weight = uniform()*total;
  const b = trees.A.find(branch=>(weight-=branch[4])<0);
  const f = .07+.86*Math.floor(uniform()*8)/7;
  const z = normal();
  truth[i] = b[0]+b[2]*f+b[5]*z-.052;
  truth[i+1] = b[1]+b[3]*f+b[6]*z+b[7]*normal()-.616;
}

function trackName(method,D){
  const kind=$("model").value;
  const form=experiment.forms[$("form").selectedIndex];
  const pred=experiment.predictions[dist ? $("prediction").selectedIndex : sampling.indexOf(method)-1];
  const alg=dist ? method.key : experiment.solvers[$("sampler").selectedIndex];
  return experiment.lookup[[kind,form,D,pred,alg].join("-")];
}

function frame(track,t){
  const n=track.count*2;
  const start=Math.round(t*(track.frames-1))*n;
  return track.values.subarray(start,start+n);
}

let generation=0, ready=false, viewScale=1;
async function loadPanels(){
  const current=++generation;
  ready=false;
  $("status").textContent="Loading tracks…";
  for(const btn of timeline.querySelectorAll("button,input"))btn.disabled=true;
  try{
    await Promise.all(panels.map(async panel=>{
      if(panel.method===reference)return;
      panel.track=await loadTrack(trackName(panel.method,panel.D));
    }));
    if(current!==generation)return;
    ready=true;
    for(const panel of panels){
      panel.canvas.parentNode.disabled=false;
      delete panel.canvas.parentNode.dataset.note;
    }
    for(const btn of timeline.querySelectorAll("button,input"))btn.disabled=false;
    $("status").textContent="";
    update();
  }catch(error){
    if(current!==generation)return;
    stop();
    console.error(error);
    $("status").textContent="Track unavailable. Reset to retry.";
    for(const p of panels)if(!p.track)p.canvas.parentNode.dataset.note="Unavailable";
  }
}
const pressed = (el,yes)=>el.setAttribute("aria-pressed",yes);

function render(panel){
  const {canvas,method,track} = panel;
  if(!track)return;
  const xy = panel.xy = frame(track,step/limit);
  const count=track.count;
  const ctx = canvas.getContext("2d");
  const w=canvas.width, h=canvas.height;
  if(!w||!h)return;
  const s=Math.min(w/1.67,h/1.5)/viewScale;
  const u=step/limit;

  ctx.setTransform(s,0,0,-s,w/2,h/2);
  ctx.clearRect(-w/s,-h/s,2*w/s,2*h/s);
  renderLandscape(panel,ctx);
  ctx.fillStyle=method.color;
  if(dist && $("loss").checked && panel.contours){
    // Keep the particles legible over the darker blue bands.
    ctx.fillStyle=({sds:"#123c94",vsd:"#592999",sdi:"#9a214d",msd:"#13242d"})[method.key];
  }
  // Subtle coordinate ticks give the plots a shared scale.
  ctx.globalAlpha=1;
  ctx.strokeStyle="#e6e9ec";ctx.lineWidth=.0055*viewScale;
  ctx.beginPath();
  for(let a=-.6;a<.7;a+=.3){
    ctx.moveTo(a,-.705);ctx.lineTo(a,-.677);
    ctx.moveTo(-.79,a);ctx.lineTo(-.762,a);
  }
  ctx.stroke();
  if($("outline").checked){
    outlinePath ??= referenceOutline();
    ctx.strokeStyle="#ae4b18";ctx.lineWidth=.006*viewScale;ctx.globalAlpha=.8;
    ctx.stroke(outlinePath);
    ctx.globalAlpha=1;
  }
  const linked=hover>=0 && method!==reference && !(dist && method===heun);
  const active=linked && method!==reference;
  if((active||$("trails").checked)&&method!==reference){
    const indices=active ? [hover] : Array.from({length:22},(_,j)=>Math.floor(j*count/22));
    const lines=indices.map(()=>new Path2D());
    const last=Math.round(u*(track.frames-1));
    for(let k=0;k<=last;k++){
      const temp=frame(track,k/(track.frames-1));
      lines.forEach((line,j)=>{
        const i=2*indices[j];
        if(k)line.lineTo(temp[i],temp[i+1]);else line.moveTo(temp[i],temp[i+1]);
      });
    }
    ctx.strokeStyle=active?"#18202e":method.color;
    ctx.lineWidth=(active ? .009:.005)*viewScale;ctx.globalAlpha=active ? 0.85:.45;
    lines.forEach(line=>ctx.stroke(line));
  }
  const radius=Math.min(.015*viewScale,Math.max((count<2000 ? .006:.0044)*viewScale,.95/s));
  ctx.globalAlpha=active ? 0.32:.74;
  let inFrame=false;
  for(let i=0;i<xy.length;i+=2){
    if(Math.abs(xy[i])>w/(2*s) || Math.abs(xy[i+1])>h/(2*s))continue;
    inFrame=true;
    ctx.fillRect(xy[i]-radius,xy[i+1]-radius,2*radius,2*radius);
  }
  ctx.globalAlpha=1;
  if(!inFrame){
    ctx.textAlign="center";
    ctx.fillStyle="#505968";
    ctx.save();
    ctx.resetTransform();
    ctx.font=(14*w/canvas.clientWidth)+"px system-ui";
    ctx.fillText("Outside view", w/2,h/2,.95*w);
    ctx.restore();
  }
  if(linked){
    ctx.beginPath();ctx.arc(xy[2*hover],xy[2*hover+1],.034*viewScale,0,2*Math.PI);
    ctx.fillStyle="#fff";ctx.fill();ctx.lineWidth=.011*viewScale;ctx.strokeStyle="#17202e";ctx.stroke();
  }
}
function draw(){
  viewScale=1;
  if($("fit").checked){
    for(const panel of enlarged?[enlarged]:panels){
      if(!panel.track)continue;
      const xy=frame(panel.track,step/limit);
      for(let i=0;i<xy.length;i++)viewScale=Math.max(viewScale,Math.abs(xy[i])/.70);
    }
  }
  if(enlarged)render(enlarged);
  else panels.forEach(p=>{if(p.visible || !compare)render(p)});
}
function size(panel){
  const {canvas}=panel, dpr=Math.min(devicePixelRatio||1,2.5);
  const w=Math.round(canvas.clientWidth*dpr), h=Math.round(canvas.clientHeight*dpr);
  if(canvas.width!==w || canvas.height!==h){canvas.width=w;canvas.height=h}
}
const visible = new IntersectionObserver(entries=>{
  for(const entry of entries){
    const panel=panels.find(p=>p.canvas===entry.target);
    if(panel){panel.visible=entry.isIntersecting;if(panel.visible)render(panel)}
  }
});
function plot(method,D,canvas,track=null){
  if(method===reference)track={values:truth,frames:1,count:truth.length/2};
  const panel={canvas,method,D,track,visible:true};
  canvas.onpointermove=e=>{
    if(!ready || !panel.xy || method===reference || playing || e.pointerType==="touch" || (dist && method===heun))return;
    const {left,top,width,height}=canvas.getBoundingClientRect();
    const s=Math.min(width/1.67,height/1.5)/viewScale;
    const x=(e.clientX-left-width/2)/s,y=-(e.clientY-top-height/2)/s;
    const xy=panel.xy;
    let closest=-1,best=(.085*viewScale)**2;
    for(let i=0;i<xy.length;i+=2){
      const d=(x-xy[i])**2+(y-xy[i+1])**2;
      if(d<best){best=d;closest=i/2}
    }
    if(hover!==closest){hover=closest;draw()}
  };
  canvas.onpointerleave=()=>{if(hover!==-1){hover=-1;draw()}};
  return panel;
}
function heading(method){
  const label=document.createElement("span");
  label.className="plotTitle";
  label.style.setProperty("--color",method.color);
  const name=document.createElement("span");
  const title=help.button(method.key,method.name);
  if(method===reference)title.innerHTML='<span class="suffix">Ground </span>truth';
  else if(!dist)title.innerHTML='<em>'+method.key+'</em><span class="suffix">-prediction</span>';
  else title.textContent=method.name;
  name.append(title);
  if(dist && method!==reference && method!==heun)name.append(createCitation(method.key));
  label.append(name);
  return label;
}
function rebuild(){
  help.dismiss();stop();hover=-1;
  panels=[];visible.disconnect();plotRoot.replaceChildren();
  const methods=dist?distillation:sampling;
  plotRoot.style.setProperty("--n",methods.length);
  plotRoot.classList.toggle("matrix",compare);
  if(compare){
    const corner=document.createElement("span");
    corner.className="plotTitle";corner.textContent="D";
    plotRoot.append(corner,...methods.map(heading));
  }
  for(const D of compare?dimensions:[dimension]){
    if(compare){
      const row=document.createElement("span");
      row.className="rowLabel";row.textContent=D;
      plotRoot.append(row);
    }
    for(const method of methods){
      const button=document.createElement("button");
      button.className="plot";
      button.disabled=true;
      button.setAttribute("aria-label","Enlarge "+method.name+", D = "+D);
      const expand=document.createElement("i");expand.innerHTML=icon("expand");
      const canvas=document.createElement("canvas");
      button.append(canvas,expand);
      if(compare)plotRoot.append(button);
      else{
        // Keep reference links outside the button that enlarges the plot.
        const cell=document.createElement("div");
        cell.className="plotCell";
        cell.append(heading(method),button);
        plotRoot.append(cell);
      }
      const panel=plot(method,D,canvas);
      button.onclick=()=>openPlot(panel);
      panels.push(panel);
      if(compare)visible.observe(canvas);
    }
  }
  panels.forEach(size);
  pressed($("compare"),compare);
  $("compare").querySelector("span").textContent=compare?"Single dimension":"Compare dimensions";
  $("compare").setAttribute("aria-label",compare?"Single dimension":"Compare dimensions");
  [...group.children].forEach(b=>pressed(b,!compare&&+b.textContent===dimension));
  updateStory();update();return loadPanels();
}
function openPlot(panel){
  hover=-1;
  $("detailTitle").textContent=panel.method.name+" · D = "+panel.D;
  $("detail").showModal();
  $("fitDetail").checked=$("fit").checked;
  if(panel.method!==reference)$("zoomControls").append(timeline);
  else stop();
  enlarged=plot(panel.method,panel.D,$("zoom"),panel.track);
  updateLossControls();
  size(enlarged);draw();
}
$("detail").onclose=()=>{
  enlarged=null;hover=-1;document.querySelector(".panel").append(timeline);draw();
};
document.querySelectorAll("dialog").forEach(dialog=>{
  dialog.querySelector(".close").onclick=()=>dialog.close();
  dialog.onclick=e=>{if(e.target===dialog ){
    const r=dialog.getBoundingClientRect();
    if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dialog.close();
  }};
});
function updateStory(){
  const question = $("question"), explanation = $("explain");
  const examples = document.querySelector(".examples");
  if (!question || !explanation || !examples) return;
  const oracle=$("model").value!=="learned";
  question.textContent=dist?"Where do the particles settle?":oracle?"Should the three predictions agree?":"Which branches survive as D grows?";
  explanation.textContent=dist?
    "Heun starts from noise. The four distillation methods start from the same grid of points. Drag the timeline to compare how they move toward the trunk and the outer branches. The two processes share playback time, with 50 sampling steps and 150 optimization steps.":
    oracle?"When we convert one denoiser into three prediction types, their projected paths should agree under the same solver. The analytical score uses the mixture directly. The ideal denoiser uses 10,000 fixed reference samples.":
    "The clean fractal sits in a 2D plane, even when the model sees 512 coordinates. Compare the fine tips of the tree across models that predict clean data (x), noise (ε) or velocity (v). Hover over a point to follow the same particle across views.";
  examples.replaceChildren();
  function example(text,action){
    const b=document.createElement("button");b.textContent=text;b.onclick=async()=>{
      stop();compare=false;step=limit;action();await rebuild();
      if(ready && step===0)start();
      document.querySelector(".tabs").scrollIntoView({behavior:motion.matches?"instant":"smooth"});
    };examples.append(b);
  }
  example(dist?"Trace optimization":"Replay at D = 512",()=>{
    if(!dist)dimension=512;else $("trails").checked=true;
    step=0;
  });
  example(oracle?"Use learned model":"Try analytical score",()=>{$("model").value=oracle?"learned":"analytical"});
}
function update(){
  $("time").max=limit;$("time").value=step;
  $("time").style.setProperty("--progress",100*step/limit+"%");
  const isHeun=enlarged && enlarged.method===heun;
  const unit=dist&&!isHeun?"Iteration":"Step";
  const value=isHeun?Math.round(step/3):step;
  $("readout").innerHTML='<span class="unit">'+unit+' </span>'+value+' <span>/ '+(isHeun?50:limit)+'</span>';
  $("time").setAttribute("aria-valuetext",$("readout").textContent);
  draw();
}
function playLabel(){
  $("play").innerHTML=icon(playing?"pause":"play");
  $("play").setAttribute("aria-label",playing?"Pause":"Play");
}
function stop(){playing=false;cancelAnimationFrame(tick);playLabel()}
function start(){
  stop();hover=-1;playing=true;playLabel();
  if(step>=limit)step=0;
  let elapsed=step,previous=performance.now();
  function advance(now){
    elapsed+=(now-previous)*speed*limit/(dist?9500:6500);previous=now;
    if(elapsed>=limit+1 && repeat)elapsed=0;
    const frame=Math.min(limit,Math.floor(elapsed));
    if(frame!==step){step=frame;update()}
    if(step===limit&&!repeat)stop();else tick=requestAnimationFrame(advance);
  }
  update();tick=requestAnimationFrame(advance);
}
function mode(on){
  stop();dist=on;step=limit=dist?150:50;
  updateLossControls();
  pressed($("sampling"),!dist);pressed($("distillation"),dist);
  $("experimentCaption").hidden=dist;
  $("samplerLabel").hidden=dist;$("predictionLabel").hidden=!dist;
  rebuild();
}
function jump(v){stop();step=Math.min(limit,Math.max(0,v));update()}
$("play").onclick=()=>playing?stop():start();
$("time").oninput=e=>jump(+e.target.value);
$("back").onclick=()=>jump(step-(enlarged?.method===heun?3:1));
$("next").onclick=()=>jump(step+(enlarged?.method===heun?3:1));
$("loop").onclick=()=>pressed($("loop"),repeat=!repeat);
$("speed").onclick=()=>{speed=speed===2 ? 0.5:speed*2;$("speed").textContent=speed+"×"};
$("lossDetail").onchange=$("loss").onchange=e=>{
  $("loss").checked=e.target.checked;
  if($("loss").checked)requestLandscapes();
  updateLossControls();
  draw();
};
$("fitDetail").onchange=()=>{$("fit").checked=$("fitDetail").checked;draw()};
$("fit").onchange=$("outline").onchange=$("trails").onchange=draw;
$("sampling").onclick=()=>mode(false);
$("distillation").onclick=()=>mode(true);
$("compare").onclick=()=>{compare=!compare;rebuild()};
$("reset").onclick=()=>{
  speed=1;$("speed").textContent="1×";pressed($("loop"),repeat=false);
  $("loss").checked=$("fit").checked=$("outline").checked=$("trails").checked=false;
  document.querySelectorAll("select").forEach(el=>el.selectedIndex=0);
  dimension=16;compare=false;mode(false);
};
for(const d of dimensions){
  const b=document.createElement("button");b.textContent=d;
  b.onclick=()=>{dimension=d;compare=false;rebuild()};group.append(b);
}
document.querySelectorAll("select").forEach(el=>el.onchange=rebuild);
window.addEventListener("resize",()=>{panels.forEach(size);if(enlarged)size(enlarged);draw()});
mode(false);

// Marching squares on the reference mixture at p=0.1, matching the original
// plot's contour level. Only evaluate the local neighborhood of each component.
function referenceOutline(){
  const n=480, scale=n/1.6, mid=n/2;
  const density=new Float32Array(n*n);
  for(const [x,y,u,v,w,a,b,c] of trees.A){
    const factor=w/(8*total*2*Math.PI*a*c);
    const r=6*Math.max(a,Math.hypot(b,c))*scale;
    for(let j=0;j<8;j++){
      const f=.07+.86*j/7;
      const cx=mid+(x+u*f-.052)*scale, cy=mid+(y+v*f-.616)*scale;
      for(let row=Math.max(0,Math.floor(cy-r));row<Math.min(n,cy+r);row++){
        for(let col=Math.max(0,Math.floor(cx-r));col<Math.min(n,cx+r);col++){
          const h=(col-cx)/(a*scale), k=((row-cy)/scale-h*b)/c;
          density[n*row+col]+=factor*Math.exp(-.5*(h*h+k*k));
        }
      }
    }
  }
  const path=new Path2D();
  for(let y=0;y<n-1;y++)for(let x=0;x<n-1;x++){
    const i=n*y+x;
    const a=density[i], b=density[i+1], c=density[i+n], d=density[i+n+1];
    if(Math.max(a,b,c,d)<.1||Math.min(a,b,c,d)>=.1)continue;
    const points=[];
    if((a<.1)!==(b<.1))points.push([(.1-a)/(b-a),0]);
    if((b<.1)!==(d<.1))points.push([1,(.1-b)/(d-b)]);
    if((c<.1)!==(d<.1))points.push([(.1-c)/(d-c),1]);
    if((a<.1)!==(c<.1))points.push([0,(.1-a)/(c-a)]);
    points.forEach(([dx,dy],j)=>{
      const u=(x+dx-mid)/scale,v=(y+dy-mid)/scale;
      if(j%2)path.lineTo(u,v);else path.moveTo(u,v);
    });
  }
  return path;
}
