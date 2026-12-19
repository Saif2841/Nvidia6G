// All decisions are computed before playback. Prefix sums permit exact seeks.
function makeNetwork(d) {
    const N=d.start.length, angles=d.vectors.length;
    function unpack(s,Type,length){
        const raw=atob(s),bytes=new Uint8Array(raw.length);
        for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);
        const array=new Type(bytes.buffer);
        if(array.length!==length)throw Error('Incomplete radio trace');
        return array;
    }
    const cells=unpack(d.cell,Uint8Array,N*d.n);
    const budget=unpack(d.budget,Uint8Array,3*d.n);
    const switches=new Uint32Array(d.n);
    for(let t=1;t<d.n;t++){
        switches[t]=switches[t-1];
        for(let u=t*N;u<(t+1)*N;u++)switches[t]+=Number(cells[u]!==cells[u-N]);
    }
    const runs=d.modes.map(data=>{
        const layers=data.layers,K=3*layers,L=d.n*K;
        const rec=unpack(data.records,Uint8Array,3*L);
        const levels=unpack(data.levels,Int16Array,4*L);
        const patterns=unpack(data.patterns,Uint8Array,L*angles/2);
        const panels=unpack(data.panels,Uint8Array,d.n*3*64);
        if(layers!==(data.name==='pair'?2:8))throw Error('Invalid group size');
        const total=new Float64Array(d.n+1),failed=new Uint32Array(d.n+1);
        const last=new Int32Array(N*d.n).fill(-1);
        for(let t=0;t<d.n;t++){
            if(t)last.copyWithin(t*N,(t-1)*N,t*N);
            total[t+1]=total[t];failed[t+1]=failed[t];
            for(let j=0;j<K;j++){
                const i=t*K+j,u=rec[3*i],mcs=rec[3*i+1],ack=rec[3*i+2];
                if(cells[t*N+u]!==Math.floor(j/layers)||last[t*N+u]>=t*K||
                   ack>1||mcs>=d.payload.length)throw Error('Invalid stream in slot '+t);
                last[t*N+u]=i;
                total[t+1]+=ack*d.payload[mcs];
                failed[t+1]+=1-ack;
            }
        }
        function shape(i){
            const result=new Uint8Array(angles);
            for(let j=0;j<angles;j+=2){
                const pair=patterns[(i*angles+j)/2];
                result[j]=17*(pair>>4);
                result[j+1]=17*(pair&15);
            }
            return result;
        }
        function stream(i){
            const t=Math.floor(i/K),c=Math.floor((i%K)/layers);
            const u=rec[3*i],mcs=rec[3*i+1],ack=rec[3*i+2],tx=budget[3*t+c];
            return {t,c,u,mcs,ack,layer:i%layers,bits:ack*d.payload[mcs],tx,
                mw:10**(tx/10)/layers,db:levels[4*i]/100,desired:levels[4*i+1]/100,
                intra:levels[4*i+2]/100,inter:levels[4*i+3]/100,
                shape:shape(i)};
        }
        return {layers,K,at(t){
            if(!Number.isInteger(t)||t<0||t>=d.n)throw RangeError('slot');
            const decisions=Array.from({length:K},(_,j)=>stream(t*K+j));
            return {decisions,panels:panels.subarray(192*t,192*t+192),total:total[t+1],failures:failed[t+1],switches:switches[t],
                    rate:total[t+1]/(1000*(t+1)),errors:100*failed[t+1]/((t+1)*K)};
        },latest(t,u){
            const i=last[t*N+u];
            return i<0?null:stream(i);
        },rate(t){
            const start=Math.max(0,t-99);
            return (total[t+1]-total[start])/((t-start+1)*1000);
        }};
    });
    return {runs,cells};
}
if(typeof module!=='undefined')module.exports=makeNetwork;
