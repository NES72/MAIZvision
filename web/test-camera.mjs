// Windows smoke test: real browser and HTTP backend, Chromium synthetic video device.
// npm run build && node test-camera.mjs (requires Edge and backend on port 8000).
import {spawn} from 'node:child_process';
import {createServer} from 'node:http';
import {readFile,mkdtemp} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';
import assert from 'node:assert/strict';

const server=createServer(async(req,res)=>{
  try {
    const path=new URL(req.url,'http://localhost').pathname;
    if(path!=='/'&&!/^\/assets\/[\w.-]+$/.test(path)){res.writeHead(404).end();return;}
    res.setHeader('Content-Type',path.endsWith('.js')?'text/javascript':path.endsWith('.css')?'text/css':'text/html');
    res.end(await readFile(new URL('./dist'+(path==='/'?'/index.html':path),import.meta.url)));
  } catch {res.writeHead(404).end();}
});
await new Promise((resolve,reject)=>server.once('error',reject).listen(4173,'127.0.0.1',resolve));
const profile=await mkdtemp(join(tmpdir(),'opencode','maizvision-edge-'));
const proc=spawn(process.env.EDGE_PATH??'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',[
 '--headless=new','--disable-gpu','--no-first-run','--remote-debugging-port=0','--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream',`--user-data-dir=${profile}`
 ,...(process.env.CAMERA_Y4M ? [`--use-file-for-fake-video-capture=${process.env.CAMERA_Y4M}`] : [])
],{stdio:'ignore'});
let id=0,socket;const waiting=new Map();
function cmd(method,params={},sessionId){const i=++id;return new Promise((ok,no)=>{const t=setTimeout(()=>{waiting.delete(i);no(Error(method+' timeout'));},12000);waiting.set(i,m=>{clearTimeout(t);waiting.delete(i);if(m.error)no(Error(m.error.message));else ok(m.result);});socket.send(JSON.stringify({id:i,method,params,sessionId}));});}
try {
  let endpoint;
  for(let i=0;i<100&&!endpoint;i++){try{const [port,path]=(await readFile(join(profile,'DevToolsActivePort'),'utf8')).trim().split(/\r?\n/);if(path)endpoint=`ws://127.0.0.1:${port}${path}`;}catch{}await sleep(200);}
  if(!endpoint)throw Error('Edge no abrió el puerto de pruebas');
  socket=new WebSocket(endpoint);await new Promise((ok,no)=>{socket.onopen=ok;socket.onerror=no;});
  socket.onmessage=e=>{const m=JSON.parse(e.data);waiting.get(m.id)?.(m);};
  const {targetId}=await cmd('Target.createTarget',{url:'about:blank'});
  const {sessionId}=await cmd('Target.attachToTarget',{targetId,flatten:true});
  const run=async expression=>(await cmd('Runtime.evaluate',{expression,returnByValue:true},sessionId)).result.value;
  await cmd('Page.navigate',{url:'http://127.0.0.1:4173/#camara'},sessionId);
  const click=t=>run(`Array.from(document.querySelectorAll('button')).find(b=>b.textContent.trim()===${JSON.stringify(t)})?.click()`);
  const wait=async expr=>{for(let i=0;i<80;i++){if(await run(expr))return;await sleep(250);}throw Error(expr+' not observed: '+await run('document.body.innerText.slice(-2000)'));};
  await wait(`document.body?.innerText.includes('Activar cámara')`);
  const count=`performance.getEntriesByType('resource').filter(r=>r.name.endsWith('/analyze')).length`;
  await click('Activar cámara'); await wait(`${count}>=3`);
  if(process.env.CAMERA_Y4M) await wait(`document.querySelector('svg[aria-label="Hoja detectada en el último fotograma"]') !== null && document.body.innerText.includes('Diagnóstico:')`);
  await run(`window.liveTrack=document.querySelector('video').srcObject.getVideoTracks()[0]`);
  await click('Pausar');await sleep(700);const paused=await run(count);await sleep(1200);assert.equal(await run(count),paused);
  await click('Reanudar');await wait(`${count}>=${paused+2}`);
  const durations=await run(`performance.getEntriesByType('resource').filter(r=>r.name.endsWith('/analyze')).map(r=>r.startTime)`);
  await click('Detener');await wait(`window.liveTrack.readyState==='ended' && !document.querySelector('video').srcObject`);
  console.log(JSON.stringify({requests:durations.length,firstThreeEffectiveFps:2000/(durations[2]-durations[0]),pauseResumeStop:'pass',physicalCamera:false}));
} finally {socket?.close();proc.kill();server.close();}
