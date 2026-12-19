const path = require('node:path');
const phase = path.resolve(__dirname, '../phases/phase05');
const fs=require('node:fs'),assert=require('node:assert/strict');
const makeNetwork=require('../phases/phase05/web/phase5_engine.js');
const d=JSON.parse(fs.readFileSync(path.join(phase, 'data', 'phase5_data.json'),'utf8'));
const sim=makeNetwork(d);
for(const [m,name] of ['mappo','fixed'].entries()){
 const ref=fs.readFileSync(path.join(phase, 'results', 'phase5_'+name+'.csv'),'utf8').trim().split(/\r?\n/).slice(1);
 assert.equal(ref.length,3*d.n);
 let errors=0;
 console.time(name);
 for(let t=0;t<d.n;t++){
    const o=sim.runs[m].at(t);
    assert.equal(new Set(o.decisions.map(x=>x.u)).size,3);
    assert.equal(o.decisions.reduce((s,x)=>s+x.load,0),30);
    o.decisions.forEach(({u,mcs,ack,bits},c)=>{
        assert.equal(sim.cells[30*t+u],c);
        const got=[t,c+1,u+1,o.tx[c],mcs,ack,bits].join(',');
        const [slot,cell,user,tx,pilot,db,order,success,payload]=ref[3*t+c].split(',').map(Number);
        if(got!==[slot,cell,user,tx,order,success,payload].join(',')){
            if(errors<3)console.log('expected',ref[3*t+c],'got',got);
            errors++;
        }
    });
 }
 console.timeEnd(name);
 console.log(name,ref.length,'transmissions, differences',errors);
 if(errors)process.exitCode=1;
}
