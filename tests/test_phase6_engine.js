const path = require('node:path');
const phase = path.resolve(__dirname, '../phases/phase06');
const assert=require('node:assert/strict'),fs=require('node:fs');
const makeNetwork=require('../phases/phase06/web/phase6_engine.js');
const d=JSON.parse(fs.readFileSync(path.join(phase, 'data', 'phase6_data.json'),'utf8')),net=makeNetwork(d);
for(const [m,mode] of ['joint','local','single'].entries()){
    const rows=fs.readFileSync(path.join(phase, 'results', 'phase6_'+mode+'.csv'),'utf8').trim().split(/\r?\n/).slice(1);
    assert.equal(rows.length,3*d.n);
    let sum=0,failed=0;
    for(let t=0;t<d.n;t++){
        const o=net.runs[m].at(t);
        o.decisions.forEach(({u,beam,mcs,ack,bits,db},c)=>{
            const row=rows[3*t+c].split(',');
            const angle=beam<0?'':String(d.az[beam]);
            assert.deepEqual([t,c+1,u+1,o.tx[c],angle].map(String),row.slice(0,5));
            assert.ok(Math.abs(db-Number(row[5]))<=.00501);
            assert.deepEqual([mcs,ack,bits],row.slice(6).map(Number));
            sum+=bits;failed+=1-ack;
        });
        assert.equal(o.total,sum);
        assert.equal(o.failures,failed);
    }
    assert.equal(net.runs[m].at(d.n-1).switches,17);
    assert.throws(()=>net.runs[m].at(d.n),RangeError);
    console.log(mode,rows.length,'transmissions verified');
}
