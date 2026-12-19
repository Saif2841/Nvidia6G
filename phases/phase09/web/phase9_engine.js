// Offline playback of immutable Python rollouts. All counters include the current slot.
function makeNetwork(d) {
 const N=d.start.length,n=d.n;
 function unpack(text,Type,length){
  const raw=atob(text),bytes=new Uint8Array(raw.length);
  for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);
  const out=new Type(bytes.buffer);
  if(out.length!==length)throw Error('Invalid replay length');
  return out;
 }
 const cells=unpack(d.cell,Uint8Array,n*N);
 const switches=new Uint32Array(n);
 for(let t=1;t<n;t++){
  switches[t]=switches[t-1];
  for(let u=t*N;u<(t+1)*N;u++)switches[t]+=Number(cells[u]!==cells[u-N]);
 }
 const runs=d.modes.map(data=>{
  const action=unpack(data.actions,Uint8Array,n*3),length=unpack(data.lengths,Uint8Array,n);
  const rec=unpack(data.records,Int16Array,n*24*6),panels=unpack(data.panel,Uint8Array,n*192);
  const state=unpack(data.state,Uint8Array,n*N*2),out=unpack(data.outcome,Uint16Array,n*6);
  const power=unpack(data.power,Float32Array,n);
  const total=new Float64Array(n+1),energy=new Float64Array(n+1),latest=new Int32Array(n*N).fill(-1);
  const deadlines=new Uint32Array(6*(n+1)),p95=new Uint8Array(n*3),hist=d.services.map(()=>new Uint32Array(101));
  const waiting=new Uint32Array(n),blocked=new Uint32Array(n+1);
  const layer=new Uint8Array(n*24);
  for(let t=0;t<n;t++){
   if(t)latest.copyWithin(t*N,(t-1)*N,t*N);
   energy[t+1]=energy[t]+power[t]/1000;
   total[t+1]=total[t];blocked[t+1]=blocked[t];
   for(let u=0;u<N;u++)waiting[t]+=state[2*(t*N+u)];
   const count=[0,0,0],ok=[0,0,0];
   for(let j=0;j<length[t];j++){
    const i=t*24+j,u=rec[6*i],c=cells[t*N+u],age=state[2*(t*N+u)+1];
    layer[i]=count[c]++;
    if(latest[t*N+u]>=24*t||!age||count[c]>[2,5,8][action[3*t+c]])throw Error('Invalid assignment '+t);
    latest[t*N+u]=i;
    const bits=rec[6*i+5];
    blocked[t+1]+=1-rec[6*i+1];
    if(bits){
     if(!rec[6*i+1]||bits!==d.sizes[u%3]||age>d.limits[u%3])throw Error('Invalid completion');
     ok[u%3]++;hist[u%3][age]++;total[t+1]+=bits;
    }
   }
   for(let j=0;j<6;j++)deadlines[6*(t+1)+j]=deadlines[6*t+j]+out[6*t+j];
   for(let k=0;k<3;k++){
    if(ok[k]!==out[6*t+2*k])throw Error('Incorrect packet count');
    const threshold=deadlines[6*(t+1)+2*k]*.95;
    let age=0,sum=0;
    while(sum<threshold&&age<100)sum+=hist[k][++age];
    p95[3*t+k]=age;
   }
  }
  function stream(i){
   const t=Math.floor(i/24),u=rec[i*6];
   return {t,c:cells[t*N+u],u,layer:layer[i],ack:rec[i*6+1],mcs:rec[i*6+2],
           pred:rec[i*6+3]/100,db:rec[i*6+4]/100,bits:rec[i*6+5]};
  }
  return {at(t){
   if(!Number.isInteger(t)||t<0||t>=n)throw RangeError('slot');
   const decisions=Array.from({length:length[t]},(_,j)=>stream(t*24+j));
   const classes=d.services.map((name,i)=>{
    const k=6*(t+1)+2*i,ok=deadlines[k],late=deadlines[k+1];
    return {name,ok,late,p95:p95[t*3+i],pct:ok+late?100*ok/(ok+late):null};
   });
   return {decisions,switches:switches[t],classes,total:total[t+1],joules:energy[t+1],watts:power[t],queued:waiting[t],
           actions:action.subarray(t*3,t*3+3),panels:panels.subarray(t*192,t*192+192),
           errors:blocked[t+1],outcome:out.subarray(6*t,6*t+6),rate:total[t+1]/(1000*(t+1))};
  },queue(t,u){
   const k=(t*N+u)*2;
   return {packets:state[k],age:state[k+1]};
  },latest(t,u){
   const i=latest[t*N+u];
   return i<0?null:stream(i);
  },rate(t){
   const start=Math.max(0,t-99);
   return (total[t+1]-total[start])/((t-start+1)*1000);
  }};
 });
 return {runs,cells};
}
if(typeof module!=='undefined')module.exports=makeNetwork;
