// Live three-cell PPO engine. The cache contains channel measurements only.
function makeNetwork(d){
    function unpack(key,Type){
        const s=atob(d[key]), bytes=new Uint8Array(s.length);
        for(let i=0;i<s.length;i++)bytes[i]=s.charCodeAt(i);
        return new Type(bytes.buffer);
    }
    const cells=unpack('cell',Uint8Array),power=unpack('power',Int16Array);
    const draws=unpack('draw',Float32Array),error=unpack('error',Float32Array);
    const signals=[unpack('reuse',Float32Array),unpack('isolated',Float32Array)];
    const w=d.weights;
    const input=new Float64Array(4), first=new Float64Array(32), last=new Float64Array(32);
    const N=d.start.length;
    const weights1=w['encoder.0.weight'], weights2=w['encoder.2.weight'];
    function layer(x,out,weights,bias) {
        let k=0;
        for(let r=0;r<out.length;r++){
            let s=bias[r];
            for(let j=0;j<x.length;j++)s+=x[j]*weights[k++];
            out[r]=Math.tanh(s);
        }
    }
    function actor(db,average,feedback,age,load) {
        input[0]=db/15;
        input[1]=Math.log(average+.001);
        input[2]=feedback;
        input[3]=age/load;
        layer(input,first,weights1,w['encoder.0.bias']);
        layer(first,last,weights2,w['encoder.2.bias']);
        let s=w['score.bias'][0];
        for(let j=0;j<32;j++)s+=last[j]*w['score.weight'][j];
        return s;
    }
    const bin=db=>Math.max(0,Math.min(500,Math.round((db+15)*10)));

    function scenario(signal){
        const avg=new Float64Array(N).fill(1), age=new Int32Array(N);
        const fb=new Int8Array(N),margin=new Float32Array(N), history=[];
        const load=new Uint8Array(3),a=new Int32Array(3),best=new Float64Array(3);
        let total=0,failures=0,switches=0;
        function step(t){
            const offset=N*t;
            load.fill(0);a.fill(-1);best.fill(-Infinity);
            for(let i=0;i<N;i++){
                const c=cells[offset+i];
                load[c]++;
                if(t && c!==cells[offset+i-N])switches++;
            }
            for(let i=0;i<N;i++){
                const c=cells[offset+i];
                const score=actor(signal[offset+i],avg[i],fb[i],age[i],load[c]);
                if(score>best[c]){best[c]=score;a[c]=i}
                avg[i]*=.95; age[i]++;
            }
            const decisions=[];
            for(let c=0;c<3;c++){
                const u=a[c];
                if(u<0)throw Error('Cell is empty');
                const db=signal[offset+u],mcs=d.mcs[bin(db-margin[u])];
                const p=error[bin(db)*29+mcs];
                if(!Number.isFinite(p))throw Error('Invalid TBLER');
                const ack=Number(draws[offset+u]>=p),bits=ack*d.payload[mcs];
                margin[u]=Math.max(-8,Math.min(8,margin[u]+(ack?-.05:.45)));
                avg[u]+=.05*bits/d.re;
                age[u]=0;fb[u]=ack?1:-1;
                total+=bits; failures+=1-ack;
                decisions.push({u,mcs,ack,bits,db,load:load[c]});
            }
            history.push({decisions,total,failures,switches});
        }
        return {at(t){
            if(!Number.isInteger(t)||t<0||t>=d.n)throw RangeError('slot');
            while(history.length<=t)step(history.length);
            return history[t];
        },reset(){avg.fill(1);age.fill(0);fb.fill(0);margin.fill(0);
                 total=failures=switches=history.length=0;}};
    }
    const runs=signals.map(scenario);
    return {signals,power,cells,runs};
}
if(typeof module!=='undefined')module.exports=makeNetwork;

