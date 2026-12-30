'use strict';
const el = id => document.getElementById(id);
const ctx = document.querySelector('canvas').getContext('2d');
let side = false, playing = false, start = 0, task;
function showPose(visible){
  el('pose').hidden=!visible;
  el('still').textContent=visible?'View joints':'Blender pose · 12.12 s';
  el('view').textContent=visible?'Side view':side?'Angled view':'Side view';
  document.querySelector('.legend').style.display=visible?'none':'flex';
}

function render(step) {
  const f = frames[step-1];
  el('time').value = step;
  el('stamp').textContent = (step/50).toFixed(2)+' s';
  el('phase').textContent = step<=500 ? 'Walking' : step<=600 ? 'Reversing' : step<=700 ? 'Push response' : 'Walking back';
  el('distance').textContent = f.distance.toFixed(2)+' m';
  el('tilt').textContent = f.tilt.toFixed(3)+' g';
  el('slip').textContent = (f.slip*1000).toFixed(1)+' mm/s';
  el('power').textContent = f.power.toFixed(1)+' W';
  el('cursor').setAttribute('transform','translate('+(step*.26)+' 0)');
  ctx.clearRect(0,0,900,505);
  const project = ([x,y,z]) => side ? [450+510*x,145-445*z] :
    [450+422*(.86*x-.51*y),143+422*(.20*x+.34*y-.91*z)];
  function stroke(points,width,color,fill) {
    ctx.beginPath();
    for(const p of points)ctx.lineTo(...project(p));
    ctx.lineWidth=width; ctx.strokeStyle=color; ctx.lineJoin=ctx.lineCap='round';
    if(fill){ctx.closePath();ctx.fillStyle=fill;ctx.fill();}
    ctx.stroke();
  }
  function joint(p,r,color,inside){
    ctx.beginPath();ctx.arc(...project(p),r,0,2*Math.PI);
    ctx.fillStyle=inside;ctx.fill();ctx.strokeStyle=color;ctx.lineWidth=3;ctx.stroke();
  }
  const j=f.joints, floor=Math.min(...j.map(p=>p[2]));
  for(let i=-10;i<=10;i++){
    stroke([[-2,i*.16,floor],[2,i*.16,floor]],1,'#34535b');
    if(!side)stroke([[i*.16,-2,floor],[i*.16,2,floor]],1,'#34535b');
  }
  function leg(i){
    const bones=j.slice(i*4,i*4+4), tone=i%2?'#87a8b3':'#f5f2df';
    stroke(bones,20,'#0b2027');stroke(bones,12,tone);
    for(const p of bones.slice(0,3))joint(p,10,tone,'#294e59');
    joint(bones[3],11,f.feet[i]?'#94f9d4':'#ffb568',f.feet[i]?'#58bda0':'#142a31');
  }
  leg(1);leg(3);
  stroke([j[0],j[4],j[12],j[8]],6,'#b2e3df','#265f66');
  stroke([j[0],j[8]],25,'#397b7c');
  leg(2);leg(0);
}
function pause(){
  playing=false;cancelAnimationFrame(task);el('play').textContent='Play';
}
function frame(now){
  const step=Math.min(1000,Math.max(1,Math.floor((now-start)/20)));
  render(step);
  if(step===1000)pause();else task=requestAnimationFrame(frame);
}
function play(step){
  showPose(false);
  pause();playing=true;el('play').textContent='Pause';
  start=performance.now()-20*(step===1000?1:step);task=requestAnimationFrame(frame);
}
if(typeof frames!=='undefined' && frames.length===1000){
  const maximum=Math.max(...frames.map(f=>f.tilt));
  el('trend').setAttribute('d',frames.map((f,i)=>(i?'L':'M')+(i*.26)+' '+(60-57*f.tilt/maximum)).join(' '));
  el('time').oninput=()=>{pause();showPose(false);render(+el('time').value);};
  el('play').onclick=()=>playing?pause():play(el('pose').hidden?+el('time').value:1);
  el('push').onclick=()=>play(550);
  el('view').onclick=()=>{side=!side;showPose(false);render(+el('time').value);};
  el('still').onclick=()=>{
    pause();
    if(el('pose').hidden){side=false;render(606);showPose(true);}
    else showPose(false);
  };
  el('pose').onerror=()=>{showPose(false);el('still').hidden=true;};
  render(606);
  el('still').hidden=false;
  if(el('pose').complete&&!el('pose').naturalWidth)el('pose').onerror();
  else showPose(true);
  for(const id of ['time','play','push']) el(id).disabled=false;
  el('notice').textContent='Play switches from the Blender still to recorded joint positions. This example uses a 96-robot scene. The benchmark below used 416 robots.';
}
