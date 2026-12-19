const path = require('node:path');
const phase = path.resolve(__dirname, '../phases/phase07');
const fs=require('node:fs'),assert=require('node:assert/strict');
const makeNetwork=require('../phases/phase07/web/phase7_engine.js');
const d=JSON.parse(fs.readFileSync(path.join(phase, 'data', 'phase7_data.json'),'utf8')),net=makeNetwork(d);
for(const [index,mode] of ['mu','mrt','su'].entries()){
    const rows=fs.readFileSync(path.join(phase, 'results', 'phase7_'+mode+'.csv'),'utf8').trim().split(/\r?\n/).slice(1);
    const run=net.runs[index],K=index===2?3:6;
    assert.equal(rows.length,K*d.n);
    let sum=0,failed=0;
    const totals=[0],last=Array(30).fill(-1);
    for(let t=0;t<d.n;t++){
        const o=run.at(t);
        assert.equal(o.decisions.length,K);
        assert.equal(new Set(o.decisions.map(x=>x.u)).size,K);
        o.decisions.forEach((x,j)=>{
            const row=rows[K*t+j].split(',').map(Number);
            assert.deepEqual([t,x.c+1,x.layer+1,x.u+1,x.tx],row.slice(0,5));
            assert.ok(Math.abs(x.mw-row[5])<1e-6);
            [x.db,x.desired,x.intra,x.inter].forEach((v,k)=>assert.ok(Math.abs(v-row[6+k])<=.00501));
            assert.deepEqual([x.mcs,x.ack,x.bits],row.slice(-3));
            assert.equal(Math.max(...x.shape),255);
            last[x.u]=t;
            sum+=x.bits;failed+=1-x.ack;
        });
        totals.push(sum);
        const start=Math.max(0,t-99);
        assert.equal(run.rate(t),(sum-totals[start])/((t+1-start)*1000));
        assert.equal(o.total,sum);
        assert.equal(o.failures,failed);
        const u=t%30;
        assert.equal(run.latest(t,u)?.t??-1,last[u]);
    }
    assert.equal(run.at(d.n-1).switches,17);
    assert.throws(()=>run.at(d.n),RangeError);
    assert.equal(run.at(0).total,totals[1]);
    console.log(mode,rows.length,'transmissions verified');
}
