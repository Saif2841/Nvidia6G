const path = require('node:path');
const phase = path.resolve(__dirname, '../phases/phase09');
const fs=require('node:fs'),assert=require('node:assert/strict');
const makeNetwork=require('../phases/phase09/web/phase9_engine.js');
const d=JSON.parse(fs.readFileSync(path.join(phase, 'data', 'phase9_data.json'),'utf8')),net=makeNetwork(d);
const summary=fs.readFileSync(path.join(phase, 'results', 'phase9_metrics.csv'),'utf8').trim().split(/\r?\n/).slice(1);
for(const [i,name] of ['adaptive','fixed','ideal'].entries()){
 const run=net.runs[i];
 const rows=fs.readFileSync(path.join(phase, 'results', 'phase9_'+name+'.csv'),'utf8').trim().split(/\r?\n/).slice(1);
 assert.equal(rows.length,d.n);
 let total=0,attempts=0,errors=0;
 for(let t=0;t<d.n;t++){
  const row=rows[t].split(','),o=run.at(t);
  assert.deepEqual([t,...o.actions,o.decisions.length,o.queued],[+row[0],...row.slice(3,8).map(Number)]);
  assert.deepEqual([...o.outcome],row.slice(9,15).map(Number));
  total+=Number(row[8]);
  assert.equal(o.total,total);
  assert.ok(Math.abs(o.watts-row[15])<.00001);
  assert.equal(new Set(o.decisions.map(x=>x.u)).size,o.decisions.length);
  for(const x of o.decisions){
   assert.equal(run.latest(t,x.u).t,t);
   assert.ok(run.queue(t,x.u).packets>0);
   if(i===2)assert.equal(x.pred,x.db);
   errors+=1-x.ack;
   attempts++;
  }
 }
 const last=run.at(d.n-1);
 const stats=summary.filter(x=>x.startsWith(name+',')).map(x=>x.split(','));
 assert.equal(last.switches,44);
 assert.equal(last.total,Math.round(Number(stats[0][8])*20e6));
 assert.ok(Math.abs(last.joules-Number(stats[0][9]))<.001);
 assert.ok(Math.abs(errors/attempts-Number(stats[0][12]))<1e-8);
 assert.equal(attempts,+stats[0][13]);
 last.classes.forEach((x,j)=>{
  const r=stats[j+1];
  assert.deepEqual([x.name,x.ok,x.late,x.p95],[r[1],+r[3],+r[4],+r[6]]);
 });
 assert.throws(()=>run.at(-1),RangeError);
 assert.equal(run.at(0).total,Number(rows[0].split(',')[8]));
 console.log(name,attempts,'transmissions, slot counters and QoS verified');
}
