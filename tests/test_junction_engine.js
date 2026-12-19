const path = require('node:path');
const phase = path.resolve(__dirname, '../phases/phase03');
const fs=require('node:fs');
const makeEngine=require('../phases/phase03/web/junction_engine.js');
const d=JSON.parse(fs.readFileSync(path.join(phase, 'data', 'junction_stream.json'),'utf8'));
const ref=fs.readFileSync(path.join(phase, 'results', 'junction_reference.csv'),'utf8').trim().split(/\r?\n/).slice(1);
const eng=makeEngine(d);
let errors=0;
console.time('rollout');
for(let t=0;t<ref.length;t++){
 const o=eng.at(t);
 const got=[t,o.a+1,o.mcs,o.ack,o.bits].join(',');
 if(got!==ref[t]){
    if(errors<5)console.log('Expected',ref[t],'got',got,'SINR',o.db);
    errors++;
 }
}
console.timeEnd('rollout');
console.log('checked',ref.length,'differences',errors);
if(errors||ref.length!==d.n)process.exitCode=1;
