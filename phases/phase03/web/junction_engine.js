// One causal PPO and NR downlink step per simulated millisecond.
// Python exports the actor and physical curves, never a list of decisions.
function makeEngine(d) {
    const decode=(text,Type)=>new Type(Uint8Array.from(atob(text),c=>c.charCodeAt(0)).buffer);
    const signal=decode(d.sinr,Float32Array), draws=decode(d.draw,Float64Array);
    const error=decode(d.error,Float32Array), w=d.weights;
    const input=new Float32Array(4), first=new Float32Array(32), last=new Float32Array(32);
    const N=d.start.length, F=Math.fround;
    const weights1=w['encoder.0.weight'], weights2=w['encoder.2.weight'];
    const scores=new Float64Array(N);
    function layer(x,out,weights,bias) {
        let k=0;
        for(let r=0;r<out.length;r++){
            let s=bias[r];
            for(let j=0;j<x.length;j++)s+=x[j]*weights[k++];
            out[r]=Math.tanh(F(s));
        }
    }
    function actor(db,average,feedback,age) {
        input[0]=db/15;
        input[1]=Math.log(average+.001);
        input[2]=feedback;
        input[3]=age/N;
        layer(input,first,weights1,w['encoder.0.bias']);
        layer(first,last,weights2,w['encoder.2.bias']);
        let s=w['score.bias'][0];
        for(let j=0;j<32;j++)s+=last[j]*w['score.weight'][j];
        return F(s);
    }
    const bin=db=>Math.max(0,Math.min(500,Math.round((db+15)*10)));
    const avg=new Float64Array(N), age=new Int32Array(N), fb=new Int8Array(N);
    const margin=new Float32Array(N), count=new Uint32Array(N);
    const history=[];
    let total=0, failures=0;
    function reset(){
        history.length=0;
        avg.fill(1);age.fill(0);fb.fill(0);margin.fill(0);count.fill(0);
        total=failures=0;
    }
    function step(t) {
        let a=0;
        for(let i=0;i<N;i++){
            scores[i]=actor(signal[N*t+i],avg[i],fb[i],age[i]);
            if(scores[i]>scores[a])a=i;
        }
        const db=signal[N*t+a], mcs=d.mcs[bin(db-margin[a])];
        const p=error[bin(db)*29+mcs];
        if(!Number.isFinite(p))throw Error('Invalid TBLER');
        const ack=Number(draws[N*t+a]>=p), bits=ack*d.payload[mcs];
        const waited=age[a];
        margin[a]=Math.max(-8,Math.min(8,margin[a]+(ack?-.05:.45)));
        for(let i=0;i<N;i++){age[i]++;avg[i]*=.95}
        age[a]=0;fb[a]=ack?1:-1;avg[a]+=.05*bits/d.re;
        count[a]++;total+=bits;failures+=1-ack;
        history.push({a,mcs,ack,bits,db,waited,p,total,failures,count:count.slice()});
    }
    function at(t){
        if(!Number.isInteger(t)||t<0||t>=d.n)throw RangeError('slot');
        while(history.length<=t)step(history.length);
        return history[t];
    }
    reset();
    return {at,reset,signal,history};
}
if(typeof module!=='undefined')module.exports=makeEngine;

