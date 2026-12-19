// Offline replay of the three closed-loop Python experiments. Measurements are
// stored in hundredths of a dB. Never feed display quantization back into policy.
function makeNetwork(d){
    const N=d.start.length;
    function unpack(s, Type, length){
        const raw=atob(s), bytes=new Uint8Array(raw.length);
        for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);
        const array=new Type(bytes.buffer);
        if(array.length!==length)throw Error('Inconsistent radio trace');
        return array;
    }
    const cells=unpack(d.cell,Uint8Array,N*d.n);
    const switches=new Uint32Array(d.n);
    for(let t=1;t<d.n;t++){
        switches[t]=switches[t-1];
        for(let u=t*N;u<(t+1)*N;u++)switches[t]+=Number(cells[u]!==cells[u-N]);
    }
    const signals=[],power=[];
    const runs=d.modes.map((data,mode)=>{
        const rec=unpack(data.record,Uint8Array,15*d.n);
        const s=unpack(data.signal,Int16Array,N*d.n);
        power.push(unpack(data.rx,Int16Array,3*N*d.n));
        signals.push(Float32Array.from(s,v=>v/100));
        const total=new Float64Array(d.n+1),failed=new Uint32Array(d.n+1);
        const mw=new Float64Array(d.n+1),snr=new Float64Array(d.n+1);
        for(let t=0;t<d.n;t++){
            total[t+1]=total[t];failed[t+1]=failed[t];mw[t+1]=mw[t];snr[t+1]=snr[t];
            for(let c=0;c<3;c++){
                const k=15*t+c*5, u=rec[k];
                if(cells[t*N+u]!==c || rec[k+2]>d.az.length ||
                   (rec[k+2]===0)!==(mode===2))throw Error('Invalid decision at '+t);
                total[t+1]+=rec[k+4]*d.payload[rec[k+3]];
                failed[t+1]+=1-rec[k+4];
                mw[t+1]+=10**(rec[k+1]/10);
                snr[t+1]+=s[t*N+u]/100;
            }
        }
        return {at(t){
            if(!Number.isInteger(t)||t<0||t>=d.n)throw RangeError('slot');
            const tx=[],decisions=[];
            for(let c=0;c<3;c++){
                const k=t*15+c*5,u=rec[k],beam=rec[k+2]-1,mcs=rec[k+3],ack=rec[k+4];
                tx.push(rec[k+1]);
                decisions.push({u,beam,mcs,ack,bits:ack*d.payload[mcs],db:s[t*N+u]/100});
            }
            return {decisions,tx,total:total[t+1],failures:failed[t+1],switches:switches[t],
                    sumMw:mw[t+1],meanSinr:snr[t+1]/(3*(t+1))};
        }};
    });
    return {runs,cells,signals,power};
}
if(typeof module!=='undefined')module.exports=makeNetwork;
