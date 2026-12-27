// Dependency-free rendering and interaction smoke check; not a visual browser test.
const {readFileSync}=require('node:fs');
const vm=require('node:vm');
const assert=require('node:assert/strict');
const path=require('node:path');
const root=path.join(__dirname,'../frontend');
const html=readFileSync(path.join(root,'index.html'),'utf8');
const ids=[...html.matchAll(/id="([^"]+)"/g)].map(m=>m[1]);
assert.equal(ids.length,new Set(ids).size,'unique DOM ids');
const observers=new Map(); let paints=0, frame, bounds={width:900,height:440}, resize;
const context=new Proxy({measureText:t=>({width:t.length*7}),createLinearGradient:()=>({addColorStop(){}})}, {get:(t,k)=>k in t?t[k]:(...args)=>{for(const a of args)if(typeof a==='number')assert(Number.isFinite(a),`${k}: finite coordinate`);paints++;}});
const element=()=>({textContent:'',style:{setProperty(k,v){this[k]=v;}},children:[],value:20,max:56,events:{},addEventListener(k,fn){this.events[k]=fn;},setAttribute(){},replaceChildren(){this.children=[];},append(v){this.children.push(v);},dispatchEvent(e){this.dispatched=e.type;},getBoundingClientRect:()=>bounds,getContext:()=>context});
const dom=Object.fromEntries(ids.map(id=>[id,element()]));
const sandbox={document:{getElementById:id=>{assert(dom[id],id);return dom[id];},createElement:element,addEventListener(){}},window:{},matchMedia:()=>({matches:false,addEventListener(){}}),ResizeObserver:class{constructor(cb){this.cb=cb;}observe(target){if(target===dom.circuit)resize=this.cb;this.cb();}},IntersectionObserver:class{constructor(cb){this.cb=cb;}observe(target){observers.set(target,this.cb);}},requestAnimationFrame:cb=>{frame=cb;return 1;},devicePixelRatio:1,fetch:async url=>({ok:true,json:async()=>JSON.parse(readFileSync(path.join(root,String(url).replace('/static/','')),'utf8'))}),Event:class{constructor(type){this.type=type;}}};
vm.runInNewContext(readFileSync(path.join(root,'teams.js'),'utf8'),sandbox);
vm.runInNewContext(readFileSync(path.join(root,'scene.js'),'utf8'),sandbox);
setImmediate(async()=>{
  const update=sandbox.window.raceScene.update, L=sandbox.window.TEAM_LIVERIES;
  const state={race:{session_id:'2025_bahrain_R',season:2025,total_laps:57},rows:[{lap:15,pit_in:true,compound:'SOFT',position:2,tyre_age:15},{lap:20,compound:'HARD',position:3,tyre_age:5}],lap:20,selectedDriver:'VER'};
  update(state);frame(100);
  assert(paints>100,'renderer produced scene geometry');
  assert.equal(dom['scene-position'].textContent,'第 3 名');
  assert.match(dom['scene-team'].textContent,/Red Bull/);
  assert.equal(dom['scene-driver'].style.color,L.redbull.ui,'driver name uses the readable team colour');
  update({...state,rows:[{lap:20,compound:'SOFT',position:3,tyre_age:1}]});frame(130);
  assert.equal(dom['scene-driver'].style.color,L.redbull.ui,'tyre changes must not change team livery');
  update(state);
  assert.equal(dom['pit-timeline'].children.length,1);
  dom['pit-timeline'].children[0].onclick();assert.equal(dom.lap.value,15);assert.equal(dom.lap.dispatched,'input');
  update({...state,lap:10});assert.equal(dom['pit-timeline'].children.length,0);assert.match(dom['scene-event'].textContent,/沒有/);
  for(const size of [{width:340,height:360},{width:1100,height:440}]){bounds=size;resize();for(const id of ['scene-top','scene-reset','scene-in','scene-out','scene-follow','scene-in','scene-follow']){dom[id].onclick();frame(200);}}
  dom['scene-follow'].onclick();frame(210);assert.equal(sandbox.window.raceScene.getCamera().follow,true,'follow camera on');assert(sandbox.window.raceScene.getCamera().zoom>=3,'follow camera zooms in');
  dom['scene-reset'].onclick();frame(220);assert.equal(sandbox.window.raceScene.getCamera().follow,false,'reset leaves follow mode');
  update({...state,selectedDriver:'HAM'});assert.match(dom['scene-team'].textContent,/Ferrari/);assert.equal(dom['scene-driver'].style.color,L.ferrari.ui);
  update({...state,selectedDriver:'HAM',race:{...state.race,session_id:'2024_bahrain_R',season:2024}});assert.match(dom['scene-team'].textContent,/Mercedes/);assert.notEqual(dom['scene-driver'].style.color,L.ferrari.ui);
  update({...state,selectedDriver:'HAM',race:{...state.race,session_id:'2022_bahrain_R',season:2022}});assert.match(dom['scene-team'].textContent,/Mercedes/);assert.equal(dom['scene-driver'].style.color,L.mercedes.ui);frame(240);
  // One fixed livery per team in every season, and no two teams in a race look alike.
  const hex=c=>[1,3,5].map(i=>parseInt(c.slice(i,i+2),16));
  for(const identities of Object.values(sandbox.window.RACE_TEAMS)){assert(Object.keys(identities).length>=18);for(const t of Object.values(identities)){assert.match(t.color,/^#[a-f0-9]{6}$/i);assert.equal(t.color,L[t.livery].color,`${t.name} keeps its livery`);}
    const colors=[...new Set(Object.values(identities).map(t=>t.color))];assert.equal(colors.length,new Set(Object.values(identities).map(t=>t.livery)).size,'one colour per team');
    for(let i=0;i<colors.length;i++)for(let j=i+1;j<colors.length;j++){const a=hex(colors[i]),b=hex(colors[j]);assert(Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2])>70,`${colors[i]} vs ${colors[j]} too similar`);}}
  assert.equal(L.redbull.color,'#1b2a6b');assert.equal(L.mercedes.color,'#111316');assert.equal(L.alpine.color,'#ff4fa7');assert.equal(L.rb.color,'#f2f4f7');
  for(const sid of ['2022_bahrain_R','2024_bahrain_R','2025_bahrain_R']){const rb=Object.values(sandbox.window.RACE_TEAMS[sid]).find(t=>t.livery==='rb');assert.equal(rb.color,L.rb.color,'AlphaTauri / RB / Racing Bulls share the white livery');}
  update({...state,selectedDriver:'???'});assert.equal(dom['scene-driver'].style.color,'#aab6c2');assert.match(dom['scene-team'].textContent,/沒有車隊資料/);
  update({...state,race:{session_id:'unknown'}});assert.match(dom['scene-name'].textContent,/沒有這條賽道/);
  // One car spends time in the pit lane while the shared clock runs.
  const lap=(n,start,end,tyre='SOFT')=>({kind:'lap',lap:n,start_time_s:start,end_time_s:end,duration_s:end-start,lap_time_s:end-start,compound:tyre,tyre_age:tyre==='HARD'?1:10,progress_from:n-1,progress_to:n,scenario:'GREEN'});
  const pit={kind:'pit',lap:21,start_time_s:100,end_time_s:120,duration_s:20,pit_loss_s:20,compound:'HARD',from_compound:'SOFT',tyre_age:0,progress_from:21,progress_to:21,scenario:'SC'};
  const oneCar={selected_driver:'VER',duration_s:220,cutoff_lap:20,cars:[{driver:'VER',team:'Red Bull Racing',segments:[lap(21,0,100),pit,lap(22,120,220,'HARD')]}]};
  const scene=sandbox.window.raceScene;let emitted;
  update(state);
  scene.loadPlayback({...state,field:oneCar,onFrame:info=>emitted=info});
  assert.equal(emitted.duration_s,220);assert.equal(emitted.next_pit_s,100);
  assert.equal(scene.seek(104).selected.phase,'pit_entry');assert.equal(emitted.compound,'SOFT');
  const before=scene.seek(108);assert.equal(before.selected.phase,'pit_stop');assert.equal(before.compound,'SOFT');
  const after=scene.seek(112);assert.equal(after.selected.phase,'pit_stop');assert.equal(after.compound,'HARD');assert.equal(after.tyre_age,0);
  assert.deepEqual(after.selected.point,before.selected.point,'car stays stationary while tyres change');
  assert.equal(after.selected.progress,21,'pit loss consumes time without advancing race progress');assert.match(after.event,/Safety Car 期間.*換胎/);
  assert.equal(scene.seek(116).selected.phase,'pit_exit');
  const out=scene.seek(125);assert.equal(out.selected.phase,'track');assert.equal(out.compound,'HARD');assert.equal(out.tyre_age,1);
  scene.setSpeed(10);scene.play();frame(1000);frame(1100);assert.equal(scene.getPlaybackState().time_s,126,'10x clock uses elapsed milliseconds');
  // AI view: the 3D track is off screen, the 2D mini map keeps the race running and is redrawn.
  observers.get(dom.circuit)([{isIntersecting:false}]);observers.get(dom.minimap)([{isIntersecting:true}]);
  {const before=scene.getPlaybackState().time_s,painted=paints;frame(1200);assert(scene.getPlaybackState().time_s>before,'race keeps running behind the AI view');assert(paints>painted,'mini map is drawn');assert.match(dom['minimap-info'].textContent,/圈/);
  scene.seek(before);scene.play();}
  observers.get(dom.circuit)([{isIntersecting:true}]);observers.get(dom.minimap)([{isIntersecting:false}]);
  scene.pause();frame(1200);frame(1300);assert.equal(scene.getPlaybackState().time_s,126,'pause freezes the race');
  scene.seek(999);assert.equal(scene.getPlaybackState().time_s,220);assert.equal(scene.getPlaybackState().selected.finished,true);
  scene.loadPlayback({...state,rows:[{lap:1,lap_time_s:100,compound:'SOFT',tyre_age:1,pit_in:true},{lap:2,lap_time_s:99,compound:'HARD',tyre_age:1}],onFrame:info=>emitted=info});
  assert.equal(emitted.mode,'historical');assert.equal(emitted.duration_s,199,'historical pit animation never adds time to recorded laps');
  assert.equal(scene.seek(90).selected.phase,'pit_stop');assert.equal(scene.getPlaybackState().selected.pit_loss_s,null,'history never invents a measured pit loss');
  assert.equal(scene.seek(100).lap,1,'seeking a completed-lap boundary keeps its snapshot instead of showing a future lap');
  // Whole-field fixture: live order from shared-clock progress, pit status, retirement and finish order.
  const fl=(n,start,end,extra={})=>({kind:'lap',lap:n,start_time_s:start,end_time_s:end,duration_s:end-start,compound:'MEDIUM',tyre_age:5,progress_from:n-1,progress_to:n,scenario:'GREEN',...extra});
  const field={cutoff_lap:20,selected_driver:'VER',duration_s:224,cars:[
    {driver:'LEC',team:'Ferrari',finish_position:1,segments:[fl(20,-100,0,{observed:true}),fl(21,0,100),fl(22,100,200)]},
    {driver:'VER',team:'Red Bull Racing',finish_position:3,segments:[fl(20,-99,1,{observed:true}),fl(21,1,101),{kind:'pit',lap:21,start_time_s:101,end_time_s:124,duration_s:23,pit_loss_s:23,compound:'HARD',from_compound:'MEDIUM',from_tyre_age:6,tyre_age:0,progress_from:21,progress_to:21},fl(22,124,224,{compound:'HARD',tyre_age:1})]},
    {driver:'HAM',team:'Ferrari',finish_position:2,segments:[fl(20,-98,2,{observed:true}),fl(21,2,102),fl(22,102,203)]},
    {driver:'SAI',team:'Williams',finish_position:4,retired_after_lap:21,segments:[fl(20,-97,3,{observed:true}),fl(21,3,103)]}]};
  update(state);
  scene.loadPlayback({...state,field,onFrame:info=>emitted=info});
  assert.equal(emitted.mode,'field');assert.equal(emitted.duration_s,224);assert.equal(emitted.next_pit_s,101);
  let live=scene.seek(50);
  assert.deepEqual(Array.from(live.standings,r=>r.driver),['LEC','VER','HAM','SAI']);assert.equal(live.position,2);
  assert.equal(dom['scene-position'].textContent,'模擬第 2 名','simulated order is labelled as simulation');
  live=scene.seek(110);
  assert.deepEqual(Array.from(live.standings,r=>r.driver),['LEC','HAM','VER','SAI'],'pit stop costs places without an overtake');
  assert.equal(live.standings[2].pit,true);assert.equal(live.standings[3].out,true,'retired car drops to the bottom');
  assert.equal(live.standings.find(r=>r.driver==='HAM').team.name,'Ferrari','field cars use historical team identity');
  assert.equal(live.standings[2].interval.text,'PIT','a car in the pit lane shows PIT');
  live=scene.seek(130);
  const afterStop=live.standings.find(r=>r.driver==='VER');
  assert(afterStop.interval.seconds>5,`after a stop the gap to the car ahead is live, not +0.000 (${afterStop.interval.text})`);
  live=scene.seek(210);
  assert.deepEqual(Array.from(live.standings.slice(0,2),r=>[r.driver,r.finished]),[['LEC',true],['HAM',true]],'finished cars ordered by finish time');
  assert.equal(live.finish_position,3);frame(1350);
  // Safety car: drawn just ahead of the car leading on track, only while that car is on an SC lap.
  const scField={...field,race_elapsed_at_t0_s:1000,cars:field.cars.map(c=>c.driver==='LEC'?{...c,segments:[fl(20,-100,0,{observed:true}),fl(21,0,100),fl(22,100,200,{scenario:'SC'})]}:c)};
  scene.loadPlayback({...state,field:scField,onFrame:info=>emitted=info});
  live=scene.seek(50);
  assert.equal(live.safety_car,null,'no safety car on green laps');assert.equal(live.flag,'GREEN');
  assert.equal(live.race_time_s,1050,'race clock = elapsed time at the cutoff + playback time');
  assert.equal(scene.seek(101).safety_car.phase,'pit_exit','first SC lap: the safety car drives out of the pit exit');
  live=scene.seek(150);
  assert.equal(live.safety_car.phase,'track');assert.equal(live.flag,'SC','tower footer shows the safety car');
  assert(live.safety_car.progress>live.standings.find(r=>r.driver==='LEC').progress,'safety car runs ahead of the leader');
  assert(live.safety_car.point.every(Number.isFinite),'safety car has a track position');frame(1400);
  assert.equal(scene.seek(199).safety_car.phase,'pit_entry','last SC lap: the safety car peels off into the pit lane');frame(1450);
  // Timing tower intervals: the gap at the last line both cars crossed; status words for pit / retired cars.
  live=scene.seek(210);
  assert.equal(live.standings[0].interval.text,'Interval');
  assert.equal(live.standings.find(r=>r.driver==='HAM').interval.text,'+3.000','HAM finished 3 s after LEC');
  assert.equal(live.standings.find(r=>r.driver==='SAI').interval.text,'OUT');
  assert(!('segments' in live.standings[0]),'segment arrays stay inside the scene');
  // Historical full field: the tower uses recorded positions, not positions inferred from progress.
  const hl=(n,start,end,recorded)=>({...fl(n,start,end),recorded_position:recorded});
  const history={historical:true,selected_driver:'VER',duration_s:210,cars:[
    {driver:'LEC',team:'Ferrari',finish_position:2,segments:[hl(1,0,100,3),hl(2,100,201,1)]},
    {driver:'VER',team:'Red Bull Racing',finish_position:1,segments:[hl(1,0,100.5,3),hl(2,100.5,200,2)]},
    {driver:'HAM',team:'Ferrari',finish_position:3,segments:[hl(1,0,101,3),hl(2,101,205,3)]}]};
  scene.loadPlayback({...state,field:history,onFrame:info=>emitted=info});
  assert.equal(emitted.mode,'historical');assert.equal(emitted.historical,true);
  live=scene.seek(150);
  assert.deepEqual(Array.from(live.standings,r=>r.driver),['LEC','VER','HAM'],'recorded lap-1 positions order the tower');
  assert.equal(dom['scene-position'].textContent,'第 2 名');
  live=scene.seek(209);
  assert.deepEqual(Array.from(live.standings,r=>r.driver),['VER','LEC','HAM'],'finished cars use the real classification');
  // Race start: staggered grid boxes in grid order, no two cars touching, back on the centre line after lap 1.
  // Footprints as drawn: 5.75 x 2 m at the scene's units per metre; two boxes touch unless some axis separates them.
  const unit=Number(readFileSync(path.join(root,'scene.js'),'utf8').match(/const K = ([\d.]+);/)[1]);
  const footprint=v=>{const n=Math.hypot(v.next[0]-v.point[0],v.next[1]-v.point[1]),c=(v.next[0]-v.point[0])/n,s=(v.next[1]-v.point[1])/n;return {axes:[[c,s],[-s,c]],corners:[[-2.85,-1],[2.9,-1],[2.9,1],[-2.85,1]].map(([x,z])=>[v.point[0]+unit*(x*c-z*s),v.point[1]+unit*(x*s+z*c)])};};
  const touch=(a,b)=>[...a.axes,...b.axes].every(([x,z])=>{const [p,q]=[a,b].map(o=>o.corners.map(k=>k[0]*x+k[1]*z));return Math.max(...p)>Math.min(...q)&&Math.max(...q)>Math.min(...p);});
  const touching=rows=>{const cars=rows.map(r=>[r.driver,footprint(r.state)]),out=[];cars.forEach(([a,p],i)=>cars.slice(i+1).forEach(([b,q])=>{if(touch(p,q))out.push(`${a}/${b}`);}));return out;};
  const gridCars=Array.from({length:22},(_,i)=>({driver:i===4?'VER':`D${i+1}`,team:'Ferrari',finish_position:i+1,segments:[{...hl(1,0,100+(21-i),i+1),grid_position:i+1},hl(2,100+(21-i),240,22-i)]}));
  const startRace={...state,field:{historical:true,selected_driver:'VER',duration_s:240,cars:gridCars}};
  scene.loadPlayback({...startRace,onFrame:info=>emitted=info});live=scene.seek(0);
  assert.deepEqual(Array.from(live.standings,r=>r.driver),gridCars.map(c=>c.driver),'the tower opens in grid order');
  assert(live.standings.every((r,i,all)=>!i||r.progress<all[i-1].progress),'every car lines up behind the one before it');
  assert(live.standings[0].progress<0,'pole stands behind the line');
  assert.deepEqual(touching(Array.from(live.standings)),[],'no two cars touch on the grid');
  assert.equal(scene.seek(99.99).standings.every(r=>r.state.phase==='track'),true);frame(1450);
  // Name tags: only our car, the car one place ahead and the car one place behind.
  const tagsFor=(code,cars=gridCars)=>{const seen=[];scene.loadPlayback({...startRace,selectedDriver:code,field:{...startRace.field,cars,selected_driver:code},onFrame:info=>emitted=info});scene.seek(0);context.fillText=t=>seen.push(t);frame(1460);delete context.fillText;return seen.map(t=>t.replace(/^隊友 | #.*$/g,'')).filter(t=>cars.some(c=>c.driver===t)).sort();};
  assert.deepEqual(tagsFor('VER'),['D4','D6','VER'],'one car ahead, one behind');
  const spots=[];scene.loadPlayback({...startRace,onFrame:info=>emitted=info});scene.seek(0);context.fillText=(t,x,y)=>{if(/^(VER #|隊友 |D\d)/.test(t))spots.push([x-t.length*3.5,x+t.length*3.5,y]);};frame(1470);delete context.fillText;
  assert.equal(spots.length,3);assert(spots.every((a,i)=>spots.slice(i+1).every(b=>a[1]<b[0]||b[1]<a[0]||Math.abs(a[2]-b[2])>=12)),'the three tags never cover each other');
  assert.deepEqual(tagsFor('D1'),['D1','D2'],'the leader has nobody ahead');
  assert.deepEqual(tagsFor('D22'),['D21','D22'],'the last car has nobody behind');
  // Simulated versions of our car next to the recorded one: same clock, and how many seconds each is in front.
  const run=(...parts)=>parts.map(([kind,lap,start,end])=>kind==='pit'?{...pit,lap,start_time_s:start,end_time_s:end,duration_s:end-start,progress_from:lap,progress_to:lap,scenario:'GREEN'}:hl(lap,start,end,1));
  const real=run(['lap',1,0,100],['lap',2,100,200],['pit',2,200,220],['lap',3,220,320]);
  const staysOut={key:'own',name:'你的模擬',color:'#2fe0c0',from_s:100,finish_position:1,positions:{1:2,2:1,3:1},segments:run(['lap',1,0,100],['lap',2,100,199],['lap',3,199,300])};
  const sameLap={key:'system',name:'系統模擬',color:'#b78bff',from_s:100,finish_position:4,positions:{1:2,2:3,3:4},segments:run(['lap',1,0,100],['lap',2,100,205],['pit',2,205,225],['lap',3,225,325])};
  const other={driver:'LEC',team:'Ferrari',finish_position:2,segments:[hl(1,0,101,2),hl(2,101,202,2),hl(3,202,321,2)]};
  scene.loadPlayback({...state,field:{historical:true,selected_driver:'VER',duration_s:321,cars:[{driver:'VER',team:'Red Bull Racing',finish_position:1,segments:real},other]},onFrame:info=>emitted=info});
  assert.equal(emitted.ghosts.length,0,'only the real car until simulated ones are added');
  scene.seek(150);scene.setGhosts([staysOut,sameLap],'當年');
  assert.equal(emitted.time_s,150,'the race stays where it is');assert.equal(emitted.duration_s,325,'the slowest car still reaches the finish');
  const gaps=t=>Array.from(scene.seek(t).ghosts,g=>+g.gap_s.toFixed(3));
  assert.equal(scene.seek(99).ghosts.length,0,'one car before the decision');
  assert.deepEqual(gaps(150),[2.727,-2.381]);assert.deepEqual(Array.from(emitted.ghosts,g=>g.position),[2,2],'place at the last completed lap');
  const seen=t=>{const i=scene.seek(t),at=v=>v.road??v.lane_road;return Array.from(i.ghosts,g=>Math.sign(at(g.state)-at(i.selected))===Math.sign(g.gap_s));};
  assert([101,150,190,203,206,212,219,230,299].every(t=>seen(t).every(Boolean)),'the car drawn in front is the one said to be in front, also around a stop');
  assert.deepEqual(gaps(210),[8.475,-5],'our car stands in the pit lane: the one that stays out pulls away, the one stopping on the same lap is 5 s behind');
  assert.deepEqual(gaps(322),[20,-5],'after our finish the slower one is still measured');assert.deepEqual(gaps(325),[20,-5]);assert.deepEqual(Array.from(emitted.ghosts,g=>g.position),[1,4]);
  assert.equal(scene.seek(150).next_pit_s,200);assert.equal(scene.seek(221).next_pit_s,221,'the next stop of any of the three cars');
  const [v,a,b]=[scene.seek(150).selected,...emitted.ghosts.map(g=>g.state)],apart=(p,q)=>Math.hypot(p.point[0]-q.point[0],p.point[1]-q.point[1]);
  assert(apart(v,a)>8&&apart(v,b)>8&&apart(a,b)>16,'side by side, never inside each other');
  const written=t=>{const seen=[];scene.seek(t);context.fillText=x=>seen.push(x);frame(1465);delete context.fillText;return seen;};
  assert.deepEqual(written(150).filter(t=>/模擬|當年/.test(t)),['VER #1 · 當年 · 行駛','你的模擬 · 快 2.7 秒','系統模擬 · 慢 2.4 秒'],'each car says what it is and how far apart it is');
  assert(written(214).includes('系統模擬 · 換胎中'));
  scene.setNotes({LEC:'進站 62%'});assert(written(150).includes('LEC · 進站 62%'),'a forecast is written on the car it is about');
  scene.setGhosts([]);scene.setNotes({});assert.equal(emitted.ghosts.length,0);assert.equal(emitted.duration_s,321);
  // Other circuits: outline scaled to the scene, schematic pit lane, finite geometry.
  scene.loadPlayback({...state,field,onFrame:info=>emitted=info});const bahrainStop=scene.seek(110).selected.point;
  const sp={...state,race:{session_id:'2025_saopaulo_R',season:2025,total_laps:71}};
  update(sp);for(let i=0;i<4;i++)await new Promise(r=>setImmediate(r));
  assert.match(dom['scene-name'].textContent,/巴西站 · 英特拉格斯/);
  scene.loadPlayback({...sp,field,onFrame:info=>emitted=info});frame(1500);
  const spStop=scene.seek(110).selected;assert.equal(spStop.phase,'pit_stop');
  assert(spStop.point.every(Number.isFinite),'pit station on a generated lane');
  assert(Math.hypot(spStop.point[0],spStop.point[1])<1200,'pit station stays inside the scene');
  assert.notDeepEqual(Array.from(spStop.point),Array.from(bahrainStop),'Sao Paulo uses its own pit lane');
  for(const t of [104,116,125]){const v=scene.seek(t).selected;assert(v.point.every(Number.isFinite));frame(1500+t);}
  update({...state,race:{session_id:'2026_kualalumpur_R',season:2026,total_laps:55}});for(let i=0;i<4;i++)await new Promise(r=>setImmediate(r));frame(1700);
  assert.match(dom['scene-name'].textContent,/吉隆坡.*雪邦/);
  // Monza and Spa: own outline, generated pit lane, decorated venue (stands, buildings, trees) and finite geometry.
  for(const [sid,name] of [['2024_italy_R',/義大利站 · 蒙扎/],['2024_belgium_R',/比利時站 · 斯帕/]]){
    const race={...state,race:{session_id:sid,season:2024,total_laps:sid.includes('italy')?53:44},selectedDriver:'LEC'};
    update(race);for(let i=0;i<4;i++)await new Promise(r=>setImmediate(r));
    assert.match(dom['scene-name'].textContent,name);const cam=sandbox.window.raceScene.getCamera();assert.equal(cam.objects,0,`${sid} track-only style has no scenery objects`);assert(cam.corners>=6,`${sid} corners found`);
    scene.loadPlayback({...race,field:{...field,selected_driver:'LEC'},onFrame:info=>emitted=info});const stop=scene.seek(110).selected;
    assert(stop.point.every(Number.isFinite)&&Math.hypot(stop.point[0],stop.point[1])<1200,`${sid} pit station is finite and inside the scene`);
    for(const t of [5,104,116,125,200]){const v=scene.seek(t).selected;assert(v.point.every(Number.isFinite));frame(1800+t);}
    dom['scene-follow'].onclick();frame(1900);dom['scene-follow'].onclick();frame(1910);}
  // Every circuit of the 2022-2026 calendar: outline loads, name shown, generated pit lane finite and inside the scene.
  const sceneSource=readFileSync(path.join(root,'scene.js'),'utf8');
  const allTracks=[...sceneSource.matchAll(/^ {4}(\w+): \{file: '([\w.]+)', name: '([^']+)'/gm)].map(m=>({key:m[1],file:m[2],name:m[3]}));
  assert(allTracks.length>=28,`every calendar circuit has a 3D entry (${allTracks.length})`);
  for(const t of allTracks.filter(t=>t.key!=='bahrain')){
    const race={...state,race:{session_id:`2024_${t.key}_R`,season:2024,total_laps:60},selectedDriver:'LEC'};
    update(race);for(let i=0;i<4;i++)await new Promise(r=>setImmediate(r));
    assert.equal(dom['scene-name'].textContent,`2024 ${t.name}`,`${t.key} outline loaded`);
    const cam=sandbox.window.raceScene.getCamera();assert.equal(cam.track,t.key);assert(cam.corners>=3,`${t.key} corners found (${cam.corners})`);assert(cam.zoom>=.65&&cam.zoom<=1.25,`${t.key} overview zoom fits the outline (${cam.zoom})`);
    scene.loadPlayback({...race,field:{...field,selected_driver:'LEC'},onFrame:info=>emitted=info});
    for(const s of [5,110,200]){const p=scene.seek(s).selected.point;assert(p.every(Number.isFinite)&&Math.hypot(p[0],p[1])<1200,`${t.key} car stays finite and inside the scene at ${s}s`);}
    frame(2100);
    scene.loadPlayback({...race,field:startRace.field,onFrame:info=>emitted=info});
    assert.deepEqual(touching(Array.from(scene.seek(0).standings)),[],`${t.key}: no two of 22 cars touch on the grid`);frame(2150);}
  // Rain tyres stay visible; tyre choices alone must not claim actual wet-track conditions.
  const wl=(n,start,end,c)=>({...fl(n,start,end),compound:c});
  const wetField={cutoff_lap:1,selected_driver:'VER',duration_s:200,cars:[{driver:'VER',team:'Red Bull Racing',finish_position:1,segments:[wl(1,0,100,'INTERMEDIATE'),wl(2,100,200,'INTERMEDIATE')]},{driver:'LEC',team:'Ferrari',finish_position:2,segments:[wl(1,0,101,'WET'),wl(2,101,201,'WET')]},{driver:'HAM',team:'Ferrari',finish_position:3,segments:[wl(1,0,102,'SOFT'),wl(2,102,202,'SOFT')]}]};
  update(state);for(let i=0;i<4;i++)await new Promise(r=>setImmediate(r));scene.loadPlayback({...state,field:wetField,onFrame:info=>emitted=info});live=scene.seek(50);
  assert.match(dom['scene-tyre'].textContent,/半雨胎/);assert(live.rain_share>.6,'two of three cars on rain tyres');assert.doesNotMatch(dom['scene-event'].textContent,/濕地/,'rain tyres alone do not claim observed weather');frame(2000);
  update(state);for(let i=0;i<4;i++)await new Promise(r=>setImmediate(r));
  scene.loadPlayback({...state,field,onFrame:info=>emitted=info});
  assert.deepEqual(Array.from(scene.seek(110).selected.point),Array.from(bahrainStop),'Bahrain keeps its original pit straight');
  frame(1400);assert(paints>1000);
  // Real race control (historical replay): flags switch at message times; the safety car waits at the pit exit,
  // joins right ahead of the leader, and returns down the pit lane after "in this lap".
  const rl=(n,start,end)=>({...fl(n,start,end),recorded_position:1});
  const rcHistory={historical:true,selected_driver:'VER',duration_s:420,cars:[
    {driver:'LEC',team:'Ferrari',finish_position:1,segments:[rl(1,0,100),rl(2,100,200),rl(3,200,300),rl(4,300,400)]},
    {driver:'VER',team:'Red Bull Racing',finish_position:2,segments:[rl(1,2,102),rl(2,102,202),rl(3,202,302),rl(4,302,402)]}],
    race_control:{chequered_s:395,periods:[{kind:'SC',start_s:30,end_s:300,in_lap_s:250,through_pit_lane_s:[]},
      {kind:'VSC',start_s:320,end_s:350,ending_s:340},{kind:'RED',start_s:360,end_s:380},{kind:'YELLOW',start_s:385,end_s:390}]}};
  scene.loadPlayback({...state,field:rcHistory,onFrame:info=>emitted=info});
  assert.equal(scene.seek(20).safety_car,null,'no safety car before deployment');
  assert.equal(scene.seek(35).safety_car.phase,'pit_exit','waits at the pit exit from the real deployment time');
  live=scene.seek(220);
  assert.equal(live.safety_car.phase,'track');
  assert(live.safety_car.progress>live.standings.find(r=>r.driver==='LEC').progress,'leader has caught the safety car and runs behind it');
  assert.equal(scene.seek(297).safety_car.phase,'pit_entry','returns through the pit entry on the "in this lap" lap');frame(1500);
  assert.equal(scene.seek(320.5).safety_car,null,'gone after the restart');
  {const seen=[];scene.seek(220);context.fillText=t=>seen.push(t);frame(1510);delete context.fillText;
  assert(seen.includes('Safety Car'),'the safety car keeps its own name tag');assert(!seen.some(t=>/當年實際出現|指定情境/.test(t)),'no reminder text over a replay');}
  // A new circuit loads after the race data: the safety car must follow the new outline, not the previous one.
  {const miami={...state,race:{session_id:'2026_miami_R',season:2026,total_laps:57}},points=()=>[110,150,220].map(t=>Array.from(scene.seek(t).safety_car.point));
  update(miami);scene.loadPlayback({...miami,field:rcHistory,onFrame:info=>emitted=info});
  assert.equal(scene.seek(220).safety_car,null,'no safety car until the outline is in place');
  for(let i=0;i<4;i++)await new Promise(r=>setImmediate(r));const late=points();
  scene.loadPlayback({...miami,field:rcHistory,onFrame:info=>emitted=info});assert.deepEqual(late,points(),'same path whichever loads first');
  for(const t of [110,150,220]){const v=scene.seek(t),lead=v.standings.find(r=>r.driver==='LEC').state.point,d=Math.hypot(v.safety_car.point[0]-lead[0],v.safety_car.point[1]-lead[1]);assert(d>40&&d<=112,`right ahead of the leader at ${t}s (${d})`);}
  update(state);for(let i=0;i<4;i++)await new Promise(r=>setImmediate(r));scene.loadPlayback({...state,field:rcHistory,onFrame:info=>emitted=info});}
  // The leader pits behind the safety car, in a replay and in a simulation: nobody drives past it, it passes nobody, and it never jumps.
  {const sl=(n,start,end,extra)=>({...rl(n,start,end),scenario:'SC',...extra}),stop=(n,start,end)=>({kind:'pit',lap:n,start_time_s:start,end_time_s:end,duration_s:end-start,compound:'HARD',from_compound:'MEDIUM',from_tyre_age:5,tyre_age:0,progress_from:n,progress_to:n,scenario:'SC'});
  const follow=(driver,late,i)=>({driver,team:'Ferrari',finish_position:i+2,segments:[rl(1,late,100+late),...[2,3,4].map(n=>sl(n,(n-1)*100+late,n*100+late)),rl(5,400+late,500+late)]});
  const cars=[{driver:'LEC',team:'Ferrari',finish_position:1,segments:[rl(1,0,100),sl(2,100,196),stop(2,196,226),sl(3,226,320),sl(4,320,408),rl(5,408,508)]},...['VER','HAM','SAI'].map((d,i)=>follow(d,6+i*4,i))];
  for(const historical of [true,false]){
    scene.loadPlayback({...state,field:{historical,selected_driver:'VER',duration_s:515,cars,...(historical?{race_control:{chequered_s:510,periods:[{kind:'SC',start_s:100,end_s:400,in_lap_s:300,through_pit_lane_s:[]}]}}:{})},onFrame:info=>emitted=info});
    let last=null,before={},led=0;const size=1300;
    for(let t=100;t<=400;t+=.5){const v=scene.seek(t),car=v.safety_car;assert(car,`safety car present at ${t}s`);
      if(last)assert(Math.hypot(car.point[0]-last[0],car.point[1]-last[1])<size/15,`no jump at ${t}s`);last=car.point;
      if(car.progress!=null)led++;
      const near={};for(const r of v.standings)if(r.state.road!=null&&car.phase==='track'){const c=r.state,n=Math.hypot(c.next[0]-c.point[0],c.next[1]-c.point[1]),dx=car.point[0]-c.point[0],dy=car.point[1]-c.point[1];
        if(Math.hypot(dx,dy)<60){near[r.driver]=(dx*(c.next[0]-c.point[0])+dy*(c.next[1]-c.point[1]))/n>0;assert(!(r.driver in before)||before[r.driver]===near[r.driver],`${r.driver} and the safety car keep their order at ${t}s`);}}
      before=near;}
    assert(led>300,`leads for most of the period (${led/2}s)`);}
  scene.loadPlayback({...state,field:rcHistory,onFrame:info=>emitted=info});}
  assert.deepEqual([100,310,330,345,370,387,396].map(t=>scene.seek(t).flag),['SC','GREEN','VSC','VSC_ENDING','RED','YELLOW','CHEQUERED']);
  console.log('Scene smoke passed: finite projection, historical teams, shared clock, pit entry/stop/exit, tyre change, SC, seek, pause, whole-field order and every 2022-2026 circuit outline (oriented, pit lane, fitted overview).');
});
