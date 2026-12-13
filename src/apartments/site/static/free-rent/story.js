'use strict';
const $=s=>document.querySelector(s), all=s=>[...document.querySelectorAll(s)];
const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches;
if(!reduce)for(let i=0;i<16;i++){
 const a=document.createElement('b');
 a.style.cssText='left:'+((i*37)%100)+'%;background:'+['#ffbd28','#f6572a','#fa9039'][i%3]+';animation-delay:-'+i*.79+'s;animation-duration:'+(6+i%6)+'s';
 $('#leaves').append(a);
}
// A short original electric piano loop with a walking bass. Nothing plays until requested.
let audio,beat=0,loop;
function tone(midi,duration,gain,delay=0){
 if(!audio||audio.state!=='running')return;
 const osc=audio.createOscillator(),amp=audio.createGain(),t=audio.currentTime+delay;
 osc.type=midi<50?'triangle':'sine';osc.frequency.value=440*2**((midi-69)/12);
 amp.gain.setValueAtTime(0,t);amp.gain.linearRampToValueAtTime(gain,t+.018);
 amp.gain.exponentialRampToValueAtTime(.0001,t+duration);
 osc.connect(amp).connect(audio.destination);osc.start(t);osc.stop(t+duration+.04);
}
function music(){
 const j=beat%16;
 tone([38,45,48,42,43,50,53,47,36,43,47,40,45,52,55,39][j],.55,.045);
 if(j%2===0)[[53,60,64,69],[53,59,64,69],[52,59,62,67],[55,61,65,71]][j>>2].forEach((n,i)=>tone(n,1.35,.028,i*.027+(j%4?.34:0)));
 if(j%4===1)tone([76,74,71,73][j>>2],.55,.03,.33);
 beat++;
}
async function sound(on){
 if(on){audio??=new AudioContext();await audio.resume();music();loop=setInterval(music,685)}
 else{clearInterval(loop);await audio.suspend()}
 $('#sound').textContent=on?'♫ Sound on':'♫ Sound off';$('#sound').setAttribute('aria-pressed',on);
}
$('#sound').onclick=()=>sound(!audio||audio.state!=='running').catch(()=>$('#sound').textContent='Audio unavailable');
document.addEventListener('visibilitychange',()=>{if(document.hidden&&audio?.state==='running')sound(false)});

// Orthographic Three.js scene. Draw projected faces with Canvas2D for GPU-free embeds.
const c=$('#block'),ctx=c.getContext('2d'),v=new THREE.Vector3(),camera=new THREE.OrthographicCamera(-1,1,1,-1,.1,5000);
let turn=.18,shown=0,focus=-1,timer;
const lights=['#ff7668','#ffdb74','#77ebd2'];
function street(){
 const w=c.clientWidth,h=c.clientHeight,d=Math.min(devicePixelRatio,2);
 c.width=w*d;c.height=h*d;ctx.scale(d,d);
 const sky=ctx.createLinearGradient(0,0,0,h);
 sky.addColorStop(0,'#221937');sky.addColorStop(.37,'#8e456c');sky.addColorStop(.8,'#fc8168');
 ctx.fillStyle=sky;ctx.fillRect(0,0,w,h);
 function rect(x,y,a,b,col){ctx.fillStyle=col;ctx.fillRect(x,y,a,b)}
 function dot(x,y,r,col){ctx.fillStyle=col;ctx.beginPath();ctx.arc(x,y,r,0,7);ctx.fill()}
 function path(points,col,width=0){ctx.beginPath();points.forEach(([x,y])=>ctx.lineTo(x,y));if(width){ctx.strokeStyle=col;ctx.lineWidth=width;ctx.stroke()}else{ctx.fillStyle=col;ctx.fill()}}
 for(let i=1;i<=74;i++)dot(w*((i*47)%101)/101,h*((i*67)%103)/245,i%3?.65:1,'#ffedd7aa');
 dot(w*.73,h*.195,19,'#ffdb92');
 for(let i=0;i<31;i++){
 const x=w*i/30,y=h*(.38+.24*((i*41)%13)/13);
 rect(x,y,w/26,h,'#603757');
 for(let k=0;k<12;k++)rect(x+4,y+6+k*8,2,3,'#eb9474');
 }
 const bw=w*.215;
 camera.left=-w/2;camera.right=w/2;camera.top=h/2;camera.bottom=-h/2;
 camera.updateProjectionMatrix();camera.position.set(1100*Math.sin(turn),104,1100*Math.cos(turn));camera.lookAt(0,0,0);camera.updateMatrixWorld();
 for(let j=0;j<4;j++){
 const cx=w*(.15+j*.233),base=h-9,H=h*[.68,.78,.66,.735][j],b=bw/2,depth=b*.55;
 function P(x,y,z=0){v.set(x,y,z).project(camera);return [cx+v.x*w/2,base-v.y*h/2]}
 function face(x,y,a,t,col,z=0){path([P(x,y,z),P(x+a,y,z),P(x+a,y+t,z),P(x,y+t,z)],col)}
 const side=turn>=0?b:-b;
 path([P(side,0),P(side,H),P(side,H,-depth),P(side,0,-depth)],'#17142e');
 path([P(-b,H),P(-b,H,-depth),P(b,H,-depth),P(b,H)],'#b56465');
 face(-b,0,bw,H,['#462643','#683146','#372442','#592840'][j]);
 for(let i=0;i<56;i++)face(((i*97)%101)/101*bw*.85-b,((i*61)%103)/103*H,b*.22,1,'#e88b7128');
 for(let i=0;i<3;i++)face(-b-2,H-i*3,bw+4,2,i===1?'#ff987a':'#241630');
 face(b*.37,H+1,b*.25,11,'#241630');face(b*.33,H+11,b*.33,2,'#241630');
 if(j===0||j===3){
 const x=-b*.42,r=b*.28,y=H+10;
 for(const a of [-1,1]){face(x+a*r*.8,H,2,12,'#211934');path([P(x+a*r*.8,H),P(x-a*r*.8,y)],'#211934',1)}
 face(x-r,y,2*r,r*1.5,'#211934');path([P(x-r*1.12,y+r*1.5),P(x,y+r*2.15),P(x+r*1.12,y+r*1.5)],'#211934');
 for(let k=1;k<=3;k++)face(x-r,y+k*r*.36,2*r,.7,'#91435a');
 }
 const dx=bw/5.55,dy=(H-25)/11;
 for(let row=0;row<11;row++)for(let col=0;col<5;col++){
 // Multiplication by 73 permutes the integers 0..219 without repeats.
 const n=(j*55+row*5+col)*73%220,g=n<36?0:n<197?1:2;
 const x=(col-2)*dx-dx*.31,y=15+row*dy,a=dx*.62,t=dy*.69;
 face(x-1,y-1,a+2,t+2,'#18132a');
 face(x,y,a,t,n<shown&&(focus<0||focus===g)?lights[g]:'#382e4b');
 face(x-1,y-1,a+2,1,'#ae6464');
 face(x,y+t*.63,a,.8,'#23173299');
 if(a>10)face(x+a*.48,y,1,t,'#22193788');
 }
 face(-b,0,bw,12,'#18132a');face(-b*.79,1,b*.92,8,'#f69856');face(.34*b,0,b*.31,10,'#ffa960');
 for(let i=0;i<8;i++)face(-b*.83+i*b*.13,9,b*.13,3,i%2?'#cf4142':'#ffe0b0');
 }
 rect(0,h-9,w,9,'#17142e');for(let i=0;i<20;i++)rect(i*w/20,h-5,w/38,1,'#f2bf76');
}
const picks=all('#choices button'),filters=all('#counts .row:first-child button');
function reveal(i){
 focus=-1;cancelAnimationFrame(timer);
 picks.forEach((b,k)=>b.setAttribute('aria-pressed',i===k));
 filters.forEach(b=>b.setAttribute('aria-pressed',true));
 $('#prompt').hidden=true;$('#counts').hidden=false;
 $('#verdict').textContent=(i===0?'You got it. ':'Lower than your guess. ')+'The sticker price rose just 16.4% of the time. In 23 cases the landlord even cut the rent and threw in free months.';
 c.setAttribute('aria-label','36 raised the asking rent, 161 left it alone and 23 lowered it.');
 [60,64,67,74].forEach((n,k)=>tone(n,.75,.05,k*.09));
 const start=performance.now();
 function light(t){shown=reduce?220:Math.min(220,Math.floor((t-start)*.24));street();if(shown<220)timer=requestAnimationFrame(light)}
 light(start);
}
picks.forEach((b,i)=>b.onclick=()=>reveal(i));
filters.forEach((b,i)=>b.onclick=()=>{
 focus=focus===i?-1:i;filters.forEach((a,k)=>a.setAttribute('aria-pressed',focus===-1||focus===k));
 street();tone([67,71,76][i],.5,.06)
});
$('#reset').onclick=()=>{
 cancelAnimationFrame(timer);focus=-1;shown=0;$('#counts').hidden=true;$('#prompt').hidden=false;
 picks.forEach(b=>b.removeAttribute('aria-pressed'));street();picks[0].focus({preventScroll:true})
};
if(!reduce)c.onpointermove=e=>{turn=(e.clientX-c.getBoundingClientRect().left)/c.clientWidth*.72-.36;street()};
new ResizeObserver(street).observe(c);street();

const field=$('#price');
const rent=$('#old'),term=$('#term'),free=$('#free'),ask=$('#ask');
for(let m=6;m<=24;m++)term.add(new Option(m+' months',m,m===12,m===12));
for(let i=1;i<=8;i++)free.add(new Option(i/2,i/2,i===2,i===2));
const dollar=n=>n.toLocaleString('en-US',{style:'currency',currency:'USD',maximumFractionDigits:2,minimumFractionDigits:0});
function bill(mode){
 const r=+rent.value,t=+term.value,f=+free.value;
 if(!rent.checkValidity()||r<1){$('#receipt').textContent='Enter a rent from $1 to $50,000.';return}
 const limit=r*t/(t-f);
 if(mode==='price'&&(!field.checkValidity()||+field.value<1)){
  $('#receipt').textContent='Enter a new rent from $1 to $150,000.';return
 }
 const value=mode==='price'? +field.value:mode==='rent'?r:mode==='even'?limit:+ask.value;
 ask.step='any';
 if(mode!=='slider'){
  ask.min=Math.min(Math.max(1,Math.floor(r*.6)),value);
  ask.max=Math.ceil(Math.max(1.5*r,limit*1.1,value));
 }
 ask.value=value;

 const q=+ask.value,gross=mode==='even'?limit:Math.round(q*100)/100,saving=r*t-gross*(t-f);
 if(mode!=='price')field.value=Number(gross.toFixed(2));
 ask.setAttribute('aria-valuetext',dollar(gross));
 $('#receipt').innerHTML=[['Old total',dollar(r*t)],['New total',dollar(gross*(t-f))],['Monthly avg.',dollar(gross*(t-f)/t)]].map(([a,b])=>'<div class="row"><span>'+a+'</span><b>'+b+'</b></div>').join('')+
 '<strong>'+dollar(Math.abs(saving)<.005?0:Math.abs(saving))+'</strong>'+(Math.abs(saving)<.005?'BREAK EVEN':saving>0?'SAVED ON THIS LEASE':'EXTRA ON THIS LEASE');
}
field.oninput=()=>bill('price');
[rent,term,free,ask].forEach(a=>a.oninput=()=>bill(a===rent?'rent':a===ask?'slider':''));$('#even').onclick=()=>{bill('even');tone(72,.8,.055)};bill('rent');
const local=!/^https?:$/.test(location.protocol)||location.href==='about:srcdoc'||location.origin==='null';
if(local){$('#deals').removeAttribute('href');$('#deals').hidden=true}
$('#share').onclick=async()=>{
 const title='One month free. What’s the catch?',text='How often did NYC landlords raise the price when free months appeared? We tracked 220 offers.';
 const url=location.origin+location.pathname;
 try{
 if(!local&&navigator.share){await navigator.share({title,text,url});return}
 await navigator.clipboard.writeText(text+(local?'':' '+url));
 $('#status').textContent=local?'Caption copied. Attach the offline story to share it.':'Story link copied.';
 }catch(e){if(e.name!=='AbortError')$('#status').textContent=local?text:url}
};
