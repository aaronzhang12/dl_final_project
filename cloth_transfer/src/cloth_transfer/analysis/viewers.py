"""Standalone browser viewers; no server or frontend dependencies required."""

import json
from pathlib import Path


STYLE = """
body{margin:0;background:#101923;color:#e5edf5;font:16px system-ui,sans-serif}
main{max-width:1060px;margin:40px auto;padding:0 24px}h1{font-size:32px;margin-bottom:8px}
p{color:#a8bacb;line-height:1.6}.tag{color:#6de2c4;text-transform:uppercase;letter-spacing:2px;font-size:12px}
canvas,img{width:100%;background:#162330;border:1px solid #314557;border-radius:14px}
.controls{display:flex;align-items:center;gap:18px;margin:20px 0;flex-wrap:wrap}
input{flex:1;min-width:180px;accent-color:#6de2c4}button,select{padding:10px 18px;border:1px solid #4d687e;
border-radius:8px;background:#203649;color:#e5edf5;cursor:pointer}pre{overflow:auto;background:#162330;padding:18px;border-radius:10px}
.legend{display:flex;gap:24px;flex-wrap:wrap}.legend span{border-left:4px solid #6de2c4;padding-left:10px}
"""


def write_preview(path, paths, settings, timestep):
    data = json.dumps({"paths": paths, "settings": settings, "timestep": timestep}).replace("<", "\\u003c")
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Cloth trajectory preview</title>
<style>STYLE</style><main><div class="tag">Cloth transfer / geometry preview</div>
<h1>Two pickers. One folding path.</h1>
<p>This is a kinematic illustration, <strong>not SoftGym physics</strong>. The flat cloth is a reference plane;
no deformation, collision, stiffness response, or fold quality is simulated here.</p>
<canvas id="scene" width="1000" height="560" aria-label="Two synchronized picker paths over a cloth reference grid"></canvas>
<div class="controls"><button id="play">Pause</button><input id="time" aria-label="Trajectory time" type="range" min="0" value="0" step="1">
<output id="stamp"></output><select id="view" aria-label="View angle"><option value="oblique">Oblique view</option><option value="side">Side view</option></select></div>
<div class="legend"><span>Flat reference cloth</span><span style="border-color:#f6bb69">Picker paths and targets</span></div>
<p>The eight action parameters are two XYZ control-point offsets, duration, and timing bias.
Edit <code>configs/sim_demo.json</code> and regenerate to explore another trajectory. Cloth stiffness affects the real GPU simulator only.</p>
<details><summary>Configuration used for this preview</summary><pre id="config"></pre></details></main>
<script>
const data = DATA;
const canvas = document.getElementById('scene'), context = canvas.getContext('2d');
const slider = document.getElementById('time'), stamp = document.getElementById('stamp');
const button = document.getElementById('play'), view = document.getElementById('view');
slider.max = data.paths.length - 1;
document.getElementById('config').textContent = JSON.stringify(data.settings, null, 2);
let playing = true, last = null, elapsed = 0;
function project(point) {
  const [horizontal, height, depth] = point;
  return view.value === 'side' ? [500 + horizontal*1500, 430-height*1500] :
    [500+horizontal*1500+depth*850, 390-height*1450+depth*550-horizontal*210];
}
function line(points, color, width=1) {
  context.beginPath(); context.strokeStyle=color; context.lineWidth=width;
  points.forEach((point,index)=>{const projected=project(point); index ? context.lineTo(...projected) : context.moveTo(...projected);});
  context.stroke();
}
function draw() {
  context.clearRect(0,0,1000,560);
  const halfWidth=(data.settings.cloth_size[0]-1)*0.00625/2;
  const halfDepth=(data.settings.cloth_size[1]-1)*0.00625/2;
  for(let index=0;index<=12;index++) {
    const horizontal=-halfWidth+2*halfWidth*index/12;
    line([[horizontal,0.005,-halfDepth],[horizontal,0.005,halfDepth]],'#35665f');
  }
  for(let index=0;index<=8;index++) {
    const depth=-halfDepth+2*halfDepth*index/8;
    line([[-halfWidth,0.005,depth],[halfWidth,0.005,depth]],'#35665f');
  }
  line([[0,0.006,-halfDepth],[0,0.006,halfDepth]],'#6de2c4',3);
  for(let picker=0;picker<2;picker++) {
    line(data.paths.map(frame=>frame[picker]),'#b88d58',2);
    const position=project(data.paths[Number(slider.value)][picker]);
    context.beginPath();context.arc(...position,9,0,Math.PI*2);context.fillStyle='#f6bb69';context.fill();
    context.fillStyle='#e5edf5';context.font='15px system-ui';context.fillText('Picker '+(picker+1),position[0]+14,position[1]-12);
  }
  stamp.textContent=(Number(slider.value)*data.timestep).toFixed(2)+' s / '+data.settings.trajectory.duration.toFixed(2)+' s';
  context.fillStyle='#a8bacb';context.font='14px system-ui';context.fillText('Y: height · X: fold direction · Z: cloth edge',26,530);
}
button.onclick=()=>{playing=!playing;button.textContent=playing?'Pause':'Play';last=null;};
slider.oninput=()=>{playing=false;button.textContent='Play';elapsed=Number(slider.value)*data.timestep;draw();};
view.onchange=draw;
function animate(now) {
  if(playing) {if(last!==null) elapsed+=(now-last)/1000; elapsed%=data.settings.trajectory.duration+0.7;
    slider.value=Math.min(data.paths.length-1,Math.floor(elapsed/data.timestep));draw();}
  last=now; requestAnimationFrame(animate);
}
draw();requestAnimationFrame(animate);
</script></html>"""
    Path(path).write_text(page.replace("STYLE", STYLE).replace("DATA", data), encoding="utf-8")


def write_replay(path, frames):
    data = json.dumps(frames).replace("<", "\\u003c")
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>SoftGym replay</title>
<style>STYLE</style><main><div class="tag">Cloth transfer / recorded SoftGym frames</div>
<h1>Simulator replay</h1><p>Recorded feasibility demo. See <a href="manifest.json">manifest.json</a> for validity, reset checks, configuration and timings.
This demo is not a research evaluation.</p><img id="frame" alt="Recorded cloth simulation frame">
<div class="controls"><button id="play">Play</button><input id="time" aria-label="Recorded frame" type="range" min="0" value="0" step="1"><output id="stamp"></output></div></main>
<script>
const frames=DATA, slider=document.getElementById('time'), picture=document.getElementById('frame');
const button=document.getElementById('play');let timer=null;
slider.max=frames.length-1;
function show(){const frame=frames[Number(slider.value)];picture.src=frame.path;document.getElementById('stamp').textContent=frame.time.toFixed(2)+' s · '+frame.phase;}
function stop(){clearTimeout(timer);timer=null;button.textContent='Play';}
function advance(){const current=Number(slider.value);if(current>=frames.length-1){stop();return;}
timer=setTimeout(()=>{slider.value=current+1;show();advance();},1000*(frames[current+1].time-frames[current].time));}
slider.oninput=()=>{stop();show();};button.onclick=()=>{if(timer!==null){stop();return;}if(Number(slider.value)>=frames.length-1)slider.value=0;show();button.textContent='Pause';advance();};show();
</script></html>"""
    Path(path).write_text(page.replace("STYLE", STYLE).replace("DATA", data), encoding="utf-8")
