const $=(root,s)=>root.querySelector(s);
const all=(s,root=document)=>Array.from(root.querySelectorAll(s));
const players=new Map();
const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
let expanded=null;

function setView(section,view){
  section.dataset.view=view;
  all('[data-mode]',section).forEach(btn=>btn.setAttribute('aria-pressed',String(btn.dataset.mode===view)));
  all('.player',section).forEach(p=>p.style.setProperty('--ratio',Number(p.dataset.ratio)*(view==='both'?2:1)));
}
all('.toolbar').forEach(t=>{
  const section=t.closest('section');
  for(const b of all('button',t)) b.addEventListener('click',()=>setView(section,b.dataset.mode));
  setView(section,'both');
});

function zoom(p){
  if(expanded&&expanded!==p)zoom(expanded);
  const on=p.classList.toggle('large');
  expanded=on?p:null;
  document.body.classList.toggle('expanded',on);
  const button=$(p,'.expand');
  button.setAttribute('aria-label',on?'Exit large view':'Enlarge video');
  button.title=button.getAttribute('aria-label');
  button.setAttribute('aria-pressed',String(on));
  button.focus({preventScroll:true});
  if(on){
    for(const other of players.values()) if(other.p!==p) other.v.pause();
  }else{
    for(const other of players.values())other.auto();
  }
}
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&expanded)zoom(expanded)});
function init(p) {
  const v=$(p,'video'),play=$(p,'.play'),rate=$(p,'.rate'),slider=$(p,'input'),label=$(p,'.frame');
  const fps=Number(p.dataset.fps),first=Number(p.dataset.first),states=p.dataset.outputs;
  const N=states.length;
  let speed=Number(p.dataset.speed),i=0,requested=null,manual=false,visible=false,started=false;
  const setRate=()=>{v.defaultPlaybackRate=v.playbackRate=speed;rate.textContent=speed+'×'};
  setRate();
  function show(index){
    i=Math.max(0,Math.min(index,N-1));
    label.textContent='Frame '+(first+i);
    slider.value=i;
    slider.style.setProperty('--pos',(100*i/(N-1))+'%');
    slider.setAttribute('aria-valuetext','Source frame '+(first+i));
    $(p,'.status').textContent=['No pose','Left','Right','Left + right'][Number(states[i])];
  }
  function decode(){
    if(v.dataset.src){
      v.preload='auto';
      const src=v.dataset.src;
      if(src.startsWith('data:video/mp4;base64,')){
        const raw=atob(src.slice(src.indexOf(',')+1));
        const bytes=new Uint8Array(raw.length);
        for(let j=0;j<raw.length;j++)bytes[j]=raw.charCodeAt(j);
        v.src=URL.createObjectURL(new Blob([bytes],{type:'video/mp4'}));
      }else v.src=src;
      delete v.dataset.src;
      v.load();
    }
  }
  function seek(n){
    manual=true;
    v.pause();
    decode();
    requested=Math.max(0,Math.min(N-1,n));
    show(requested);
    if(v.readyState>=1){
      v.currentTime=(requested+0.25)/fps;
      requested=null;
    }
  }
  function step(n){seek(i+n)}
  function start(){
    decode();
    v.playbackRate=speed;
    v.play().catch(()=>{});
  }
  function toggle(){
    manual=true;
    if(v.paused) start();
    else v.pause();
  }
  function auto(){
    if(!visible||document.hidden||(expanded && p!==expanded)){if(!p.classList.contains('large'))v.pause();return}
    if(!reduced && !manual)start();
  }
  v.onloadedmetadata=()=>{
    setRate();
    if(requested!==null)seek(requested);
  };
  v.onerror=()=>{$(p,'.error').hidden=false};
  v.onplay=v.onpause=()=>{
    p.dataset.playing=String(!v.paused);
    play.title=v.paused?'Play':'Pause';
    play.setAttribute('aria-label',play.title);
  };
  function tick(){
    if(!v.seeking && requested===null && !v.paused)show(Math.floor(v.currentTime*fps+0.0001));
    if(!v.paused)requestAnimationFrame(tick);
  }
  v.onplaying=()=>{started=true;requestAnimationFrame(tick)};
  v.onseeked=()=>{if(requested===null)show(Math.floor(v.currentTime*fps+0.0001))};
  v.onloadeddata=()=>{if(!started && requested===null)show(Math.floor(v.currentTime*fps+0.0001))};
  v.onended=()=>{if(!v.loop)show(N-1)};
  slider.addEventListener('input',()=>seek(Number(slider.value)));
  play.onclick=toggle;
  $(p,'.screen').onclick=toggle;
  $(p,'.back').onclick=()=>step(-1);
  $(p,'.forward').onclick=()=>step(1);
  $(p,'.expand').onclick=()=>zoom(p);
  rate.onclick=()=>{speed=speed===1?.25:speed===.25?.5:1;setRate()};
  p.addEventListener('keydown',e=>{
    if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();step(e.key==='ArrowRight'?1:-1)}
    if(e.key===' '&&e.target===p){e.preventDefault();toggle()}
    if(e.key==='Tab'&&expanded===p){
      const list=all('button,input',p);
      if(e.shiftKey&&e.target===list[0]){e.preventDefault();list.at(-1).focus()}
      if(!e.shiftKey&&e.target===list.at(-1)){e.preventDefault();list[0].focus()}
    }
  });
  show(Number(p.dataset.poster)-first);
  const observer=new IntersectionObserver(entries=>{
    visible=entries.at(-1).isIntersecting;
    auto();
  },{threshold:0.15});
  observer.observe(p);
  document.addEventListener('visibilitychange',auto);
  players.set(p.id,{p,v,seek,first,auto});
}
all('.player').forEach(init);
all('[data-jump]').forEach(b=>b.addEventListener('click',()=>{
  const player=players.get('clip-'+(b.dataset.clip||'eh_win_1'));
  player.seek(Number(b.dataset.jump)-player.first);
  player.p.scrollIntoView({block:'center',behavior:'instant'});
  player.p.focus({preventScroll:true});
}));
