'use strict';
const $ = s => document.querySelector(s);
const canvas = $('canvas'), ctx = canvas.getContext('2d');
const unpack = (s, Type) => new Type(Uint8Array.from(atob(s), c=>c.charCodeAt(0)).buffer);
const pos = unpack(mesh.vertices, Int16Array), normal = unpack(mesh.normals, Int8Array);
const faces = unpack(mesh.faces, Uint16Array);
const x = new Float32Array(pos.length/3), y = x.slice(), z = x.slice(), light = x.slice();
let az=1.12, el=.25, active=32, rotating=false, drag=null, last=0, pending=false;
let frame, depth;
const pi=Math.PI, deg = a => Math.round(a*180/pi)+'°';
const pxFor = id => (typeof VIEW_PIXELS !== 'undefined' && VIEW_PIXELS[String(id)]) || 0;

function draw(time){
  pending=false;
  if(rotating){
    az += Math.min(60,time-last)*.00044;
    last=time;
    schedule();
  }
  if(!frame)return;
  const w=canvas.width, h=canvas.height, pixels=frame.data;
  depth.fill(-Infinity);
  pixels.fill(0);
  const ca=Math.cos(az), sa=Math.sin(az), ce=Math.cos(el), se=Math.sin(el);
  const scale=Math.min((h-60*w/canvas.clientWidth)/.176,w/.19)/350000;
  for(let i=0,j=0;i<x.length;i++,j+=3){
    const r=ca*pos[j]+sa*pos[j+1], nr=ca*normal[j]+sa*normal[j+1];
    x[i]=w*.5+scale*(ca*pos[j+1]-sa*pos[j]);
    y[i]=h*.5+scale*(se*r-ce*pos[j+2]);
    z[i]=ce*r+se*pos[j+2];
    const nx=ca*normal[j+1]-sa*normal[j], ny=ce*normal[j+2]-se*nr, nz=ce*nr+se*normal[j+2];
    light[i]=.47+.0036*(-.65*nx+.72*ny+.73*nz)+.11*(1-Math.abs(nz)/127);
  }
  const show=$('#mask').checked;
  for(let i=0;i<faces.length;i+=3){
    const a=faces[i],b=faces[i+1],c=faces[i+2], ax=x[a],ay=y[a];
    const bx=x[b]-ax,by=y[b]-ay,cx=x[c]-ax,cy=y[c]-ay;
    const det=bx*cy-by*cx;
    if(!det)continue;
    const left=Math.max(0,Math.ceil(Math.min(ax,x[b],x[c]))),right=Math.min(w-1,Math.max(ax,x[b],x[c]));
    const top=Math.max(0,Math.ceil(Math.min(ay,y[b],y[c]))),bottom=Math.min(h-1,Math.max(ay,y[b],y[c]));
    const highlight=show && i>=mesh.split;
    for(let row=top;row<=bottom;row++)for(let col=left;col<=right;col++){
      const u=((col-ax)*cy-(row-ay)*cx)/det,v=((row-ay)*bx-(col-ax)*by)/det,t=1-u-v;
      if(u<0||v<0||t<0)continue;
      const d=t*z[a]+u*z[b]+v*z[c], k=row*w+col;
      if(d<=depth[k])continue;
      depth[k]=d;
      const l=t*light[a]+u*light[b]+v*light[c];
      pixels[4*k]=highlight?143+135*l:13+157*l;
      pixels[4*k+1]=highlight?56+120*l:43+160*l;
      pixels[4*k+2]=highlight?5+42*l:79+149*l;
      pixels[4*k+3]=255;
    }
  }
  ctx.putImageData(frame,0,0);
  canvas.classList.add("ready");
}
function schedule(){
  if(!pending){pending=true;requestAnimationFrame(draw)}
}
let recorded=32;
function update(play=false,id=null){
  active=id;
  rotating=play;
  last=performance.now();
  $('#play').textContent=play?'Pause':'Rotate';
  $('#play').setAttribute('aria-pressed',String(play));
  if(id!==null){
    recorded=id;
    $('#pose').value=id;
    const num=String(id).padStart(2,'0');
    $('#thumb-img').src='recordings/v0'+num+'.png';
    $('#truth').src='masks/v0'+num+'.png';
    $('#thumb-img').alt='Wrist camera at view '+num+(pxFor(id)?', defect visible':', no visible defect');
    $('#thumb-badge').textContent=pxFor(id)?'Visible':'Hidden';
    $('#thumb-note').textContent=pxFor(id).toLocaleString()+' annotated pixels';
    $('#thumb-title').textContent='Wrist camera · '+num;
  }
  $('#mode').textContent=id===null?'Free orbit · select a view to realign':'Drag to rotate';
  $('output').textContent=id===null?'Camera held at view '+String(recorded).padStart(2,'0'):
    'View '+String(id).padStart(2,'0')+' · '+deg(az)+' az · '+deg(el)+' el';
  for(const dot of $('#plot').children)dot.setAttribute('aria-pressed',String(+dot.dataset.id===id));
  schedule();
}
function selectView(index){
  const id=(index+mesh.poses.length)%mesh.poses.length;
  [,az,el]=mesh.poses.find(p=>p[0]===id);
  update(false,id);
}
for(const [id,a,e] of mesh.poses){
  const dot=document.createElement('button');
  dot.dataset.id=id;
  if(pxFor(id)) dot.className='visible';
  dot.title='View '+id+' · '+(pxFor(id)?'visible':'hidden')+' · '+deg(a)+' az · '+deg(e)+' el';
  dot.setAttribute('aria-label',dot.title);
  dot.onclick=()=>selectView(id);
  $('#plot').append(dot);
}
$('#prev').onclick=()=>selectView(recorded-1);
$('#next').onclick=()=>selectView(recorded+1);
$('#pose').oninput=e=>selectView(+e.target.value);
$('#hidden').onclick=()=>selectView(0);
$('#visible').onclick=()=>selectView(32);
$('#play').onclick=()=>update(!rotating);
$('#reset').onclick=()=>{ $('#mask').checked=true; $('#mask').onchange(); selectView(32); };
$('#mask').onchange=()=>{
  $('#truth').style.visibility=$('#mask').checked?'visible':'hidden';
  schedule();
};
selectView(32);
function orbit(dx,dy){
  az-=dx*.012;
  el=Math.min(1.56,Math.max(-1.56,el+dy*.012));
  update();
}
canvas.onpointerdown=e=>{
  canvas.setPointerCapture(e.pointerId);
  drag=e;
  update();
};
canvas.onpointermove=e=>{
  if(drag?.pointerId!==e.pointerId)return;
  orbit(e.clientX-drag.clientX,e.clientY-drag.clientY);
  drag=e;
};
canvas.onlostpointercapture=()=>{drag=null};
canvas.onkeydown=e=>{
  const delta={ArrowUp:[0,10],ArrowDown:[0,-10],ArrowRight:[10,0],ArrowLeft:[-10,0]}[e.key];
  if(delta){e.preventDefault();orbit(...delta)}
};
// Offscreen frames can defer animation callbacks until the first scroll.
function resize(){
  if (!canvas.clientWidth || !canvas.clientHeight) return;
  const ratio=Math.min(2,Math.max(1.5,devicePixelRatio),1250/canvas.clientWidth);
  const width=Math.round(canvas.clientWidth*ratio), height=Math.round(canvas.clientHeight*ratio);
  if(frame && canvas.width===width && canvas.height===height)return;
  canvas.width=width;
  canvas.height=height;
  frame=ctx.createImageData(canvas.width,canvas.height);
  depth=new Float32Array(canvas.width*canvas.height);
  if(rotating)schedule();
  else draw(performance.now());
}
resize();
new ResizeObserver(resize).observe(canvas);
