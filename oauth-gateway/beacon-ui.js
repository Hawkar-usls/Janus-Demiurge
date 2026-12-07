'use strict';
const $=id=>document.getElementById(id);
const data=JSON.parse(new TextDecoder().decode(Uint8Array.from(atob(document.body.dataset.payload),c=>c.charCodeAt(0))));
let muted=false,brain=false,led=true,audio=null;
function setMode(){ $('tachyon').classList.add('active');$('tachyon').textContent='1488 · ALWAYS ON';$('tachyon').setAttribute('aria-pressed','true');$('launch').href='/api/start?task=beaconlearn';}
function sliders(){ $('volout').textContent=$('volume').value;$('briout').textContent=$('brightness').value;document.body.style.setProperty('--brightness',Number($('brightness').value)/100);$('restorebrightness').hidden=Number($('brightness').value)>10;}
function sound(){if(muted||!brain||!data.run?.events?.length||Number($('volume').value)===0)return;try{audio=audio||new (window.AudioContext||window.webkitAudioContext)();void audio.resume();const last=data.run.events.at(-1),o=audio.createOscillator(),g=audio.createGain();o.frequency.value=220+440*last.predicted;g.gain.value=Number($('volume').value)/100*.07;o.connect(g);g.connect(audio.destination);o.start();o.stop(audio.currentTime+.18)}catch{}}
$('house').onclick=()=>{document.body.classList.toggle('cool');$('house').classList.toggle('active',!document.body.classList.contains('cool'))};
$('tachyon').onclick=()=>{$('modehelp').scrollIntoView({block:'center',behavior:'smooth'});};
$('brain').onclick=()=>{brain=!brain;$('brain').classList.toggle('active',brain);sound()};
$('mute').onclick=()=>{muted=!muted;$('mute').classList.toggle('active',muted)};
$('led').onclick=()=>{led=!led;$('lamp').classList.toggle('off',!led);$('led').classList.toggle('active',led)};
function exportWitness(value){const blob=new Blob([JSON.stringify(value,null,2)+'\n'],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='janus-beacon-witness.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
$('witness').onclick=()=>exportWitness(data);
let local=null;try{if(data.run)localStorage.setItem('janus.beacon.last.v1',JSON.stringify(data));const raw=localStorage.getItem('janus.beacon.last.v1');if(raw&&raw.length<100000){const x=JSON.parse(raw);if(x?.schema==='janus.beacon.dashboard.v1'&&x.run&&typeof x.run.time==='string')local=x;}}catch{}
$('localreceipt').textContent=local?'NIMB LOCAL · '+local.run.time+' · '+(local.run.events?.length??0)+' вызовов · локальная копия, не серверная память':'NIMB LOCAL · нет локального свидетельства';
$('lastwitness').disabled=!local;$('lastwitness').onclick=()=>{if(local)exportWitness(local)};
$('experiment').onclick=()=>{const section=$('replay');section.hidden=!section.hidden;$('experiment').classList.toggle('active',!section.hidden);if(!section.hidden)section.scrollIntoView({block:'start',behavior:'smooth'})};$('experiment').classList.add('active');
$('restorebrightness').onclick=()=>{$('brightness').value=100;sliders()};
$('volume').oninput=sliders;$('brightness').oninput=sliders;
let keys='';document.addEventListener('keydown',e=>{if(e.target instanceof HTMLInputElement)return;if(/^[0-9]$/.test(e.key)){keys=(keys+e.key).slice(-6);if(keys.endsWith('112269')){$('house').click();keys=''}else if(keys.endsWith('1488')){$('tachyon').click();keys=''}return}const k=e.key.toLowerCase();if(k==='m')$('mute').click();else if(k==='l')$('led').click();else if(k==='u')$('witness').click();else if(k==='j')$('experiment').click();else if(k==='enter'&&e.target===document.body)$('brain').click();else if(k==='+'||k==='-'||k==='['||k===']'){const s=$(k==='+'||k==='-'?'volume':'brightness');s.value=Number(s.value)+(k==='+'||k===']'?5:-5);sliders()}});
$('house').classList.add('active');$('led').classList.add('active');setMode();sliders();
