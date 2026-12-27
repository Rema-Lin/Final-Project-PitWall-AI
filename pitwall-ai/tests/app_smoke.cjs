// Runs the UI workflow with a small DOM, real app.js and explicit API/scene doubles.
// Scene geometry and backend numeric behavior have separate checks.
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const assert = require('node:assert/strict');
const html = fs.readFileSync(path.join(__dirname, '../frontend/index.html'), 'utf8');
const ids = [...html.matchAll(/id="([^"]+)"/g)].map(m => m[1]);
assert.equal(new Set(ids).size, ids.length, 'DOM ids are unique');
const element = () => ({value:'',max:'57',min:'1',textContent:'',disabled:false,hidden:false,checked:false,options:[],events:{},dataset:{},className:'',classList:{toggle() {}, remove() {}},setAttribute(){},addEventListener(name,fn){const previous=this.events[name];this.events[name]=previous?(event)=>Promise.all([previous(event),fn(event)]):fn;},dispatchEvent(event){return this.events[event.type]?.(event);},_html:'',set innerHTML(value){this._html=value; if(value.includes('<option')) {this.options=[...value.matchAll(/<option(?: value="([^"]+)")?[^>]*>([^<]+)<\/option>/g)].map(m=>({value:m[1]||m[2],disabled:false})); this.value=this.options[0]?.value||'';}},get innerHTML(){return this._html;}});
const dom = Object.fromEntries(ids.map(id => [id, element()]));
for (const [id, value] of Object.entries({lap:'20','lap-number':'20',scenario:'green','sc-start':'21','sc-end':'23','playback-speed':'15'})) dom[id].value=value;
const race={session_id:'2025_bahrain_R',strategy_available:true,season:2025,race:'Bahrain',track:'bahrain',drivers:['VER','HAM','TSU','NOR'],total_laps:57,supported:true,event_name:'Bahrain Grand Prix',source:'TracingInsights-Archive/2025 / FastF1-derived historical snapshot',api_path:'https://raw.githubusercontent.com/TracingInsights-Archive/2025/main/Bahrain%20Grand%20Prix/Race/'};
const demoRace={session_id:'2023_italy_R',season:2023,race:'Italy',track:'italy',drivers:['HAM','VER','NOR'],total_laps:51,supported:true,strategy_available:true};
// Experimental (strategy available, not validated): available, never the default selection.
const trialRace={session_id:'2026_madrid_R',season:2026,round:14,race:'Madrid',track:'madrid',drivers:['VER','NOR'],total_laps:57,supported:false,strategy_available:true,strategy_mode:'experimental',strategy_note:'實驗試算',unsupported_reasons:['rules_not_verified: 2026']};
const wetRace={session_id:'2026_saopaulo_R',season:2026,race:'Sao Paulo',track:'saopaulo',drivers:['VER','NOR'],total_laps:71,supported:false,unsupported_reasons:['wet_tyres_used: 比賽中有車使用半雨胎或雨胎，乾地規則與模型不適用']};
const rows=Array.from({length:57},(_,i)=>({lap:i+1,lap_time_s:100,clean:true,compound:i<15?'SOFT':'HARD',tyre_age:i<15?i+1:i-14}));
const requests=[]; let held=null,holdNext=null,failNextState=false,sceneConfig=null;
let ghostCars=[],mainName='',carNotes={};
const playback={ghosts:[],selected:{compound:'HARD',tyre_age:9,phase:'track',progress:25.4},time_s:0,duration_s:5700,playing:false,lap:1,next_pit_s:1500};
const scene={
  update(){},
  loadPlayback(config){sceneConfig=config; ghostCars=[]; carNotes={}; Object.assign(playback,{ghosts:[],time_s:0,historical:!!config.field?.historical,duration_s:config.field?.duration_s||5700,playing:false,next_pit_s:config.field?300:1500,position:config.field?8:null,finish_position:config.field?6:null,standings:config.field?[{driver:'VER',team:{color:'#3671C6'},selected:true}]:null}); config.onFrame({...playback});},
  setSpeed(speed){playback.speed=speed;},
  // The real scene works out the gaps (scene_smoke); here every simulated car is 4.2 s in front.
  setGhosts(cars,main){ghostCars=cars; mainName=main; playback.ghosts=cars.map(c=>({key:c.key,name:c.name,color:c.color,compound:'SOFT',tyre_age:3,phase:'track',position:c.finish_position,gap_s:4.2})); sceneConfig?.onFrame({...playback});},
  setNotes(notes){carNotes=notes;},
  seek(time){playback.time_s=time; sceneConfig?.onFrame({...playback});},
  play(){playback.playing=true; sceneConfig?.onFrame({...playback});},
  pause(){playback.playing=false; sceneConfig?.onFrame({...playback});},
  getPlaybackState(){const field=sceneConfig?.field;return {...playback,race_time_s:playback.time_s+(field&&!field.historical?field.race_elapsed_at_t0_s:0)};}
};
const label=(text,simple)=>({verdict:'not_confirmed',group:'2026',label:text,simple_label:simple,note:'最後 3 場全新比賽，能算的 59 次進站平均差 0.7 名，簡單規則差 0.8 名，場數太少，還不能說已確認。',system:.62,simple_rule:1.03,cases:355});
const outlookData=lap=>lap===30?{blocked:'wet',rejoin:{available:false,reason_text:'下雨或場上有人用雨胎：這三題只適用乾地。'}}:{blocked:null,
  rejoin:{available:true,position_now:lap-17,position:lap-15,low:lap-16,high:lap-14,places_lost:2,confidence:{level:'中',stops:532,exact:.532,within_one:.8703},car_ahead:'HAD',gap_ahead_s:2.6,car_behind:'ANT',gap_behind_s:1.2,traffic_probability:.7,simple_rule_position:7},
  rival_stops:{available:true,ahead:{driver:'HAD',status:'ok',probability:.36,observed_frequency:{low:.3,high:.4,happened:.34,text:'系統說 30%–40% 時，實際 34% 有進站'}},
    behind:{driver:'ANT',status:'ok',probability:.62,observed_frequency:{low:.6,high:.7,happened:.44,text:'系統說 60%–70% 時，實際 44% 有進站'}}},
  undercut:{available:true,attack:{driver:'HAD',gap_s:2.6,cases:69,successes:17},threat:{driver:'ANT',gap_s:1.2}},
  reliability:{rejoin:label('2026 盲測：平均差 0.6 名，355 次'),rival_pit:label('2026 盲測：分辨誰會進站，76% 對','只看胎齡 70% 對'),undercut:label('盲測 108 次：還沒證明看車距比看平均準','2025–2026 實際成功 40%')}};
const reviewData=()=>({mode:'hindsight_review',rejoin:{status:'scored',correct:false,text:'猜第 5 名，實際第 6 名，差 1 名。'},
  rival_stops:{ahead:{text:'HAD：說 36%，實際 5 圈內沒進站。',correct:true},behind:{text:'ANT：說 62%，實際第 23 圈進站。',correct:true},text:'全場 18 台：猜對 16 台。'},
  undercut:{attack:{text:'當年 VER 沒有在下一圈先進站，沒有結果可比。'},threat:null},
  strategy:{available:true,verdict:'system_faster',basis:'decision_time',text:'建議比較快：在模擬裡快 10.8 秒。只是模擬，不代表真的會贏。',difference_s:-10.8,own:null,system:{stops:[{lap:27,compound:'HARD'}],text:'第 27 圈換硬胎',simulated_s:3129.1,position:4,expected:{position:5,simulated_s:3130}},actual:{text:'第 32 圈換中性胎',stops:[{lap:32,compound:'MEDIUM'}],simulated_by_lap_s:Array.from({length:38},(_,k)=>k*102+(k===12?30:0)),simulated_s:3139.9,real_s:3146.4,position:6,real_position:6,expected:{position:7,simulated_s:3141}}}});
const ownReview=()=>{const d=reviewData();d.strategy.own={stops:[{lap:30,compound:'SOFT'}],text:'第 30 圈換軟胎',simulated_s:3142,position:7,difference_s:2.1,verdict:'about_equal',conclusion:'你的和當年差不多：在模擬裡差 2.1 秒，不到 10 秒就分不出高下。',expected:{position:3,simulated_s:3135}};return d;};
const simLap=(lap,start,end)=>({kind:'lap',lap,start_time_s:start,end_time_s:end,compound:'HARD',tyre_age:3,progress_from:lap-1,progress_to:lap});
const planData=body=>({selected:{position:3,race_time_from_cutoff_s:3135,traffic_loss_s:4.2},timeline:{selected_driver:'VER',cutoff_lap:20,race_elapsed_at_t0_s:2000,duration_s:3200,made_for:body,cars:[{driver:'VER',team:'Red Bull Racing',finish_position:body.hindsight?7:3,segments:[...Array.from({length:10},(_,i)=>simLap(21+i,i*100,(i+1)*100-1)),{kind:'pit',lap:30,start_time_s:1000,end_time_s:1022,compound:'SOFT'},...Array.from({length:27},(_,i)=>simLap(31+i,1022+i*100,1122+i*100))]},{driver:'NOR',team:'McLaren',finish_position:1,segments:Array.from({length:37},(_,i)=>simLap(21+i,i*100-5,(i+1)*100-5))}]}});
const response=data=>({ok:true,json:async()=>data});
const historyLaps=(final,at20)=>Array.from({length:57},(_,i)=>({lap:i+1,lap_start_s:i*100,lap_end_s:(i+1)*100,lap_time_s:100,compound:'HARD',tyre_age:i+1,pit_in:false,position:i+1===20?at20:final,track_status:'1'}));
const historyData=sid=>({session_id:sid,mode:'historical_display_only',total_laps:57,classification_verified:true,classification_source_url:'https://www.formula1.com/en/results/2025/races/1/bahrain/race-result',drivers:[
  {driver:'PIA',team:'McLaren',laps:historyLaps(1,1),laps_completed:57,finished:true,final_position:1,status:'finished',pit_stops:2},
  {driver:'VER',team:'Red Bull Racing',laps:historyLaps(6,8),laps_completed:57,finished:true,final_position:6,status:'finished',pit_stops:2,grid_position:3},
  {driver:'ALO',team:'Aston Martin',laps:historyLaps(3,6),laps_completed:57,finished:true,final_position:3,status:'finished',pit_stops:2},
  {driver:'NOR',team:'McLaren',laps:historyLaps(2,2),laps_completed:57,finished:true,final_position:2,status:'finished',pit_stops:2},
  {driver:'TSU',team:'Red Bull Racing',laps:historyLaps(9,11),laps_completed:57,finished:true,final_position:9,status:'finished',pit_stops:1},
  {driver:'SAI',team:'Williams',laps:historyLaps(20,12).slice(0,45),laps_completed:45,finished:false,final_position:20,status:'retired_after_lap_45',pit_stops:1},
  {driver:'HUL',team:'Kick Sauber',laps:historyLaps(null,null).slice(0,1),laps_completed:0,finished:false,final_position:null,status:'DNS',pit_stops:0}]});
const later=(kind,data)=>holdNext===kind?(holdNext=null,new Promise(resolve=>held=()=>resolve(response(data)))):response(data);
const querySelectorAll=()=>[];
const toasts=[],views=[];
const lastToast=()=>toasts.at(-1);
const sandbox={window:{pitwallUI:{toast:(message,error=false)=>toasts.push({message,error}),show:name=>views.push(name)},raceScene:scene,RACE_TEAMS:{'2025_bahrain_R':{VER:{name:'Red Bull Racing',color:'#3671C6'},TSU:{name:'Red Bull Racing',color:'#3671C6'},HAM:{name:'Mercedes',color:'#27F4D2'}}}},document:{getElementById:id=>{assert(dom[id],`DOM element ${id}`);return dom[id];},querySelectorAll},Event:class{constructor(type){this.type=type;}},URLSearchParams,performance:{now:()=>100},fetch:async(url,options)=>{
  const body=options?.body?JSON.parse(options.body):null;
  if(url==='/api/me')return response({user:'Tester',can_see_records:true});
  if(url==='/api/records'&&body){if(failSave)return {ok:false,status:500,json:async()=>({})};saved.unshift({id:saved.length+1,user:'<Tester>',created_at:'2026-12-26T06:03:00+00:00',...body});return response({id:saved.length});}
  if(url==='/api/records')return response({records:saved.map(({snapshot,...r})=>r),keep:150});
  if(url.startsWith('/api/records/')){const found=saved.find(r=>r.id===Number(url.split('/').at(-1)));return found?response(found):{ok:false,status:404,json:async()=>({detail:'x'})};}
  requests.push({url,body});
  if(url==='/api/races')return response({data:[trialRace,wetRace,race,demoRace]});
  if(url.startsWith('/api/replay?'))return response({laps:rows});
  // The suggested decision lap differs from the lap opened from an AI answer, which must be kept.
  if(url.startsWith('/api/decision-default?'))return response({lap:20});
  if(url.startsWith('/api/history?'))return response(historyData(new URLSearchParams(url.split('?')[1]).get('session_id')));
  if(url.startsWith('/api/state?')) {if(failNextState){failNextState=false;return {ok:false,json:async()=>({detail:'state unavailable'})};}return response({data:{compound:'HARD',tyre_age:5,used_compounds:['SOFT','HARD'],recent_pace_s:100,strategy_mode:'validated_dry',strategy_reliability:{label:'情境比較：盲測沒有勝過猜名次不變'}}});}
  if(url.startsWith('/api/outlook?'))return response({ok:true,data:outlookData(Number(new URLSearchParams(url.split('?')[1]).get('as_of_lap')))});
  if(url.startsWith('/api/review?'))return later('review',{ok:true,data:/[?&]own=/.test(url)?ownReview():reviewData()});
  if(url==='/api/plan')return failPlan?(m=>{failPlan=null;return {ok:false,json:async()=>({ok:false,error:{message:m}})};})(failPlan):later('plan',{ok:true,data:planData(body)});
  if(url==='/api/evaluation')return response({blind_test:{created_at_utc:'2026-12-23T06:09:54+00:00',holdout_scored_at_utc:'2026-12-27T05:50:42+00:00',rows:[{question:'rejoin',verdict:'not_confirmed',pooled:{system:.73,simple_rule:1.28,cases:826},holdout:{system:.7119,simple_rule:.7627,cases:59}},{question:'race_order',verdict:'no_advantage',pooled:{system:2.31,simple_rule:2.32,cases:81},holdout:null}],holdout_races:[{session_id:'2026_lasvegas_R',included:true,stops:0},{session_id:'2026_qatar_R',included:true,stops:30},{session_id:'2026_abudhabi_R',included:true,stops:29}]},reports:{field_backtest:{test_2025:{simulated:{mae_positions:1.35,spearman:.93,cases:21,mae_race_time_s:19.52},no_traffic:{mae_race_time_s:21.09},frozen_order:{mae_positions:1.95}}}}});
  throw Error(`unexpected ${url}`);
}};
const stored={}, saved=[]; let recordsOpen=false, failSave=false, failPlan=null;
Object.assign(dom.records,{showModal(){recordsOpen=true;},close(){recordsOpen=false;}});
// The live panel redraws at most five times a second; this clock moves on at every look, so no frame is skipped on a fast computer.
let clock=0;
Object.assign(sandbox,{localStorage:{getItem:k=>stored[k]??null,setItem:(k,v)=>{stored[k]=String(v);}},performance:{now:()=>clock+=250},setInterval,clearInterval});
vm.createContext(sandbox);
// Server text goes through the plain-wording table first, as in ui.js.
vm.runInContext(fs.readFileSync(path.join(__dirname, '../frontend/plain.js'),'utf8'),sandbox);
const deep=v=>typeof v==='string'?sandbox.window.pitwallPlain.plain(v):Array.isArray(v)?v.map(deep):v&&typeof v==='object'?Object.fromEntries(Object.entries(v).map(([k,x])=>[k,deep(x)])):v;
sandbox.window.pitwallUI.english=deep;
vm.runInContext(fs.readFileSync(path.join(__dirname, '../frontend/records.js'),'utf8'),sandbox);
vm.runInContext(fs.readFileSync(path.join(__dirname, '../frontend/app.js'),'utf8'),sandbox);
vm.runInContext(fs.readFileSync(path.join(__dirname, '../frontend/compare.js'),'utf8'),sandbox);
vm.runInContext(fs.readFileSync(path.join(__dirname, '../frontend/own_plan.js'),'utf8'),sandbox);
const flush=async()=>{for(let i=0;i<8;i++)await new Promise(resolve=>setImmediate(resolve));};
const fire=async(id,event='click')=>{await dom[id].events[event]?.({type:event});await flush();};
(async()=>{
  // The AI assistant waits until race, driver and lap are chosen: at the last sync before "ready" the lap no longer changes.
  const settling=()=>sandbox.window.pitwallApp.settling(), lapsWhenReady=[];
  sandbox.window.pitwallChat={sync:()=>{if(!settling())lapsWhenReady.push(Number(dom.lap.value));}};
  assert.equal(settling(),true,'not ready while the page loads');
  await flush();
  assert.equal(settling(),false); assert.deepEqual(lapsWhenReady,[20]);
  dom.lap.value='33'; const changing=dom.driver.events.change({type:'change'}); assert.equal(settling(),true,'a new driver brings a new lap'); await changing; await flush();
  assert.equal(settling(),false); assert.deepEqual(lapsWhenReady,[20,20]);
  failNextState=true; await dom.race.events.change({type:'change'}); await flush(); assert.equal(settling(),false,'a failed load does not lock the assistant');
  await dom.race.events.change({type:'change'}); await flush(); toasts.length=0;
  assert.equal(dom.race.value,race.session_id);
  assert.equal(sceneConfig.field.historical,true,'initial playback is the whole recorded field');
  assert.equal(sceneConfig.field.cars.length,6); assert.equal(sceneConfig.field.selected_driver,'VER');
  assert.equal(playback.time_s,2000,'decision cutoff seeks to the recorded end of our cutoff lap');
  assert.equal(toasts.length,0,'opening the page announces nothing');
  const lapOne=code=>sceneConfig.field.cars.find(c=>c.driver===code).segments[0];
  assert.equal(lapOne('VER').grid_position,3,'lap 1 starts from the official grid box');assert.equal(lapOne('VER').recorded_position,3,'the tower shows grid order during lap 1');
  assert.equal(lapOne('PIA').grid_position,1,'without a stored grid the order after lap 1 is used');
  assert(!sceneConfig.field.cars.some(c=>c.driver==='HUL'),'a car that never started is not on the grid');
  assert.equal(dom['field-order'].hidden,false,'actual classification is shown');
  assert.match(dom['field-classification'].innerHTML,/第 20 圈時/); assert.match(dom['field-classification'].innerHTML,/第 45 圈後退賽/);
  assert.match(dom['race-events'].innerHTML,/沒有資料/,'no race-control record is not the same as no events');
  const eventsOf=periods=>{const h=historyData('x');Object.assign(h.drivers[0].laps[10],{pit_in:true,tyre_age:null});Object.assign(h.drivers[1].laps[10],{pit_in:true});h.drivers[1].laps[11].tyre_age=1;h.drivers[2].laps[10].pit_in=true;
    h.race_control={alignment:{method:'chequered_flag'},periods};sandbox.testHistory=h;vm.runInContext('{const kept=state.history;state.history=testHistory;renderRaceEvents();state.history=kept;}',sandbox);return dom['race-events'].innerHTML;};
  const listed=eventsOf([{kind:'YELLOW',start_s:950,end_s:980},{kind:'YELLOW',start_s:960,end_s:1010},{kind:'SC',start_s:1005,end_s:1290},{kind:'RED',start_s:2000.5,end_s:2300},{kind:'YELLOW',start_s:3010,end_s:3910}]);
  assert.match(listed,/黃旗<\/td><td>10–11<\/td><td>1 分 0 秒<\/td><td>—/,'overlapping sector yellows are one event');
  assert.match(listed,/Safety Car<\/td><td>11–13<\/td><td>4 分 45 秒<\/td><td>2 台/,'only real tyre changes count, also when the tyre age is missing');
  assert.match(listed,/紅旗<\/td><td>21–23<\/td><td>5 分 0 秒<\/td><td>—/); assert.match(listed,/黃旗<\/td><td>31<\/td><td>沒有紀錄/,'an uncleared yellow has no length');
  assert.match(eventsOf([]),/這場沒有 Safety Car、紅旗或黃旗/);
  // Every block of the data page says where its numbers come from, for the race on screen.
  const archive=/href="https:\/\/github\.com\/TracingInsights-Archive\/2025\/tree\/main\/Bahrain%20Grand%20Prix\/Race"/;
  assert.match(dom['order-source'].innerHTML,/資料來源.*formula1\.com\/en\/results\/2025.*F1 官方賽果.*第 20 圈名次/); assert.match(dom['order-source'].innerHTML,archive);
  assert.match(dom['events-source'].innerHTML,/TracingInsights 賽會公告/); assert.match(dom['events-source'].innerHTML,archive);
  assert.match(dom['score-source'].innerHTML,/我們自己做的測試（2026\/12\/23、2026\/12\/27）/);
  assert.match(dom['metrics-source'].innerHTML,/field_backtest\.json.*21 個時間點/); assert.doesNotMatch(dom['metrics-source'].innerHTML,/每圈時間：/,'no source for a number that is not shown');
  const sourcesOf=extra=>{sandbox.testRace=extra;return vm.runInContext('{const r=state.races.find(x=>x.session_id===$("race").value),kept={...r};Object.assign(r,testRace);const s=raceSources();Object.assign(r,kept);s}',sandbox);};
  const direct=sourcesOf({season:2022,source:'FastF1 / Formula 1 historical timing',api_path:'/static/2022/x/'});
  assert.match(direct.laps,/theOehrly\/Fast-F1.*FastF1 每圈時間/); assert.match(direct.control,/TracingInsights-Archive\/2022\/tree\/main\/Bahrain%20Grand%20Prix\/Race/,'lap times and race control can have different sources');
  assert.equal(sourcesOf({source:'',api_path:'javascript:alert(1)'}).laps,'TracingInsights 每圈時間','an unknown address is never a link');
  assert.equal(dom['scene-motion'].disabled,false,'the real-race replay plays at once');
  assert.equal(dom['playback-time'].disabled,false,'the real-race replay can be scrubbed at once');
  assert.equal(dom['playback-next-pit'].disabled,false,'jump to our real pit stop works on the real-race replay');
  assert.doesNotMatch(html,/quick-demo|看示範|開始計算（/,'no demo button and no guessed waiting time');
  assert.deepEqual([...dom.driver.innerHTML.matchAll(/label="([^"]+)">(.*?)<\/optgroup>/g)].map(m=>[m[1],[...m[2].matchAll(/value="(\w+)"/g)].map(o=>o[1])]),[['Mercedes',['HAM']],['Red Bull Racing',['VER','TSU']],['其他',['NOR']]],'team mates sit together, teams in alphabetical order, unknown teams last');
  assert.match(dom.race.innerHTML,/value="2026_saopaulo_R">2026 年 · 巴西站<\/option>/,'race menu preserves the year and race labels');
  assert.match(dom.race.innerHTML,/value="2026_madrid_R">2026 年 · 西班牙站<\/option>/,'experimental races remain selectable');
  assert.match(dom.race.innerHTML,/label="2025 年"/,'races are grouped by season');
  assert.equal(dom.race.value,'2025_bahrain_R','default selection is the first supported race');
  assert.match(dom.metrics.innerHTML,/19\.5 秒/,'field backtest time error is shown');
  assert.match(dom.metrics.innerHTML,/先把當年真正的進站和 Safety Car 告訴系統.*不代表系統能預測/,'the old backtest says what it was given');
  assert.match(dom.scorecard.innerHTML,/0\.73 名<\/td><td>1\.28 名<\/td><td>826<\/td>.*還不能確定/); assert.match(dom.scorecard.innerHTML,/沒有比較準/);
  assert.match(dom.scorecard.innerHTML,/最後用 3 場全新的比賽來考（2026 拉斯維加斯、卡達、阿布達比）：進站後的名次平均差 0\.71 名，簡單算法差 0\.76 名。能算的只有 59 次進站（拉斯維加斯的進站都受 Safety Car 影響，沒有算），太少，所以還不能確定。/,'the unseen races are on the page, with what they cannot show');
  sandbox.testCard={rows:[{question:'rejoin',verdict:'not_confirmed',holdout:{system:.77,simple_rule:.63,cases:30}}],holdout_races:[{session_id:'2026_lasvegas_R',included:false},{session_id:'2026_qatar_R',included:true,stops:30}]};
  assert.match(vm.runInContext("{const box=$('scorecard'),kept=box.innerHTML;renderScorecard(testCard);const said=box.innerHTML;box.innerHTML=kept;said}",sandbox),/最後用 1 場全新的比賽來考（2026 卡達）：.*能算的只有 30 次進站，太少/,'a race that was left out is not counted');

  // Step 1: the three short answers appear without pressing anything; their scores are next to them.
  assert.equal(dom['rejoin-answer'].textContent,'約第 5 名'); assert.equal(dom['rejoin-brief'].textContent,'現在第 3 名，掉 2 名，把握中');
  assert.equal(dom['rejoin-detail'].innerHTML.replace(/<\/dd>/g,'|').replace(/<[^>]+>/g,' '),' 可能範圍  第 4–6 名| 把握  中：測試時像這樣的 532 次，53% 完全猜中，87% 差 1 名以內| 前面的車  HAD，差 2.6 秒| 後面的車  ANT，差 1.2 秒| 路況  容易卡在車後|');
  assert.equal((html.match(/<details id="(rejoin|rivals|undercut)-more" class="more"><summary>細節/g)||[]).length,3,'method and scores are folded away until asked for');
  assert.equal(dom['rejoin-score'].textContent,'用系統沒學過的 2026 比賽測試 355 次：平均差 0.6 名。簡單算法（進站固定算 23 秒）平均差 1.0 名，這題它猜第 7 名。\n最後 3 場全新比賽，能算的 59 次進站平均差 0.7 名，簡單算法差 0.8 名，場數太少，還不能說一定比較準。','plain words, same numbers, and the caveat stays');
  assert.match(dom['rivals-score'].textContent,/76% 分得出是哪台。只看輪胎新舊是 70%/); assert.match(dom['undercut-score'].textContent,/2025–2026 比賽測試 355 次：.*還沒證明/);
  vm.runInContext("setScore('rejoin',{group:'2025–2026',system:1,note:window.pitwallPlain.plain('這一年是訓練資料，這裡列的是 2025–2026 的成績。但書。')},tested=>tested+'。')",sandbox);
  assert.equal(dom['rejoin-score'].textContent,'用系統沒學過的 2025–2026 比賽測試。\n但書。\n這場是 2025 年，系統學過，所以不拿來算成績。','a training race says why its own year is not scored');
  vm.runInContext("setScore('rejoin',{label:'尚未盲測'})",sandbox); assert.equal(dom['rejoin-score'].textContent,'還沒測試過');
  assert.match(dom['rivals-answer'].innerHTML,/前車 HAD.*36%.*後車 ANT.*62%/s);
  assert.equal(dom['rivals-answer'].innerHTML.match(/class="off">可能高估</g).length,1,'only the over-confident chance is marked'); assert.match(dom['rivals-detail'].innerHTML,/系統說 30%–40% 的車，真的進站的有 34%.*系統說 60%–70% 的車，真的進站的有 44%/);
  assert.equal(dom['undercut-answer'].textContent,'平均 40% 成功','no proven advantage: the plain average is the answer'); assert.match(dom['undercut-brief'].textContent,/不是這場的預測/);
  assert.match(dom['undercut-detail'].innerHTML,/2025–2026 實際成功 40%.*69 次成功 17 次.*小心後車.*ANT（1\.2 秒）也可能用這招/);
  assert.equal(dom['rejoin-truth'].hidden,true); assert.equal(dom['real-strategy'].hidden,true); assert.equal(requests.some(r=>r.url.startsWith('/api/review')),false,'the real result is not even requested before asking for it');
  await fire('reveal');
  assert.match(requests.filter(r=>r.url.startsWith('/api/review')).at(-1).url,/^\/api\/review\?.*as_of_lap=20&strategy=true$/);
  assert.equal(dom['rejoin-truth'].className,'truth wrong'); assert.equal(dom['rivals-truth'].className,'truth right'); assert.equal(dom['undercut-truth'].className,'truth');
  assert.match(dom['rejoin-truth'].innerHTML,/當年結果<\/b>✗ 猜第 5 名，實際第 6 名/); assert.match(dom['rivals-truth'].innerHTML,/當年結果<\/b>前後車 2 台，猜對 2 台/); assert.match(dom['rivals-detail'].innerHTML,/✓ HAD：說 36%.*✓ ANT：說 62%.*全場 18 台/s); assert.match(dom['undercut-truth'].innerHTML,/當年結果<\/b>當年 VER 沒有在下一圈先進站/);
  assert.match(dom['real-strategy'].innerHTML,/<th><\/th><th>系統<\/th><th>當年<\/th>.*第 27 圈換硬胎<\/td><td>第 32 圈換中性胎.*事前猜名次<\/th><td>第 5 名<\/td><td>第 7 名.*模擬名次<\/th>.*真正名次<\/th><td>—<\/td><td>第 6 名<\/td>.*和當年比<\/th><td>快 10\.8 秒<\/td><td>—/,'without a plan of your own only two columns'); assert.match(dom['real-strategy'].innerHTML,/<strong>建議比較快<\/strong>.*<details.*在模擬裡快 10\.8 秒。只是模擬/s,'the conclusion is outside, the reason is folded'); assert.match(dom['real-strategy'].innerHTML,/不算進測試成績/);
  assert.equal(dom.reveal.hidden,true,'nothing left to reveal');
  // The test record goes to the server with everything needed to show this screen again, also when the prediction was wrong.
  await flush(); assert.equal(dom.account.textContent,'Tester'); assert.equal(dom['records-open'].hidden,false,'the admin gets the button');
  assert.equal(saved.length,1); assert.equal(saved[0].kind,'對答案'); assert.match(saved[0].title,/VER・第 20 圈$/); assert.match(saved[0].result,/^✗ 猜第 5 名，實際第 6 名/); assert.ok(saved[0].seconds>=0);
  assert.deepEqual(saved[0].snapshot.screen,{race:'2025_bahrain_R',driver:'VER',lap:20,scenario:'green',sc_start:21,sc_end:23});
  await fire('records-open'); assert.equal(recordsOpen,true); assert.match(dom['records-title'].textContent,/最近 150 筆/);
  assert.match(dom['records-list'].innerHTML,/data-id="1".*&lt;Tester&gt;<\/b>・2026\/12\/26/s,'who and when, escaped');
  await fire('records-close'); assert.equal(recordsOpen,false);
  // Opening a record from another race brings the race, driver, lap, answers and real result back, without asking for them again.
  const openRecord=async id=>{await dom['records-list'].events.click({target:{closest:()=>({dataset:{id}})}});await flush();};
  const shown=()=>['rejoin-answer','rejoin-brief','rejoin-truth','rivals-answer','rivals-truth','rivals-detail','undercut-answer','undercut-truth','real-strategy'].map(id=>dom[id].innerHTML||dom[id].textContent);
  const before=shown(); dom.race.value='2023_italy_R'; await fire('race','change'); dom.scenario.value='SC'; await fire('scenario','change'); assert.notDeepEqual(shown(),before);
  const reviews=requests.filter(r=>r.url.startsWith('/api/review')).length;
  await openRecord('1');
  assert.deepEqual([dom.race.value,dom.driver.value,Number(dom.lap.value),dom.scenario.value],['2025_bahrain_R','VER',20,'green']);
  assert.deepEqual(shown(),before); assert.equal(dom.reveal.hidden,true); assert.equal(dom['rejoin-truth'].hidden,false); assert.equal(views.at(-1),'plan');
  assert.equal(requests.filter(r=>r.url.startsWith('/api/review')).length,reviews,'the saved result is shown, not a new one'); assert.equal(saved.length,1,'opening a record adds no record');
  assert.match(lastToast().message,/^已還原：<Tester>・2026\/12\/26/);
  await openRecord('99'); assert.deepEqual(lastToast(),{message:'這筆紀錄已經刪除',error:true});
  failSave=true; await sandbox.window.pitwallRecords.add({view:'x',kind:'x',title:'x',result:'r'}); assert.match(lastToast().message,/沒有存到/); failSave=false; toasts.length=0;
  // A revealed lap keeps its result while the race and driver stay the same; other laps still have to be asked.
  const asked=()=>requests.filter(r=>/^\/api\/(review|plan)/.test(r.url)).length, askedOnce=asked();
  dom.lap.value='21'; await fire('lap','input'); assert.equal(dom.reveal.hidden,false); assert.equal(dom['rejoin-truth'].hidden,true); assert.equal(dom['real-strategy'].hidden,true);
  dom.lap.value='20'; await fire('lap','input'); assert.equal(dom.reveal.hidden,true); assert.deepEqual(shown(),before,'the kept result is back'); assert.equal(dom['rejoin-truth'].hidden,false); assert.equal(dom['real-strategy'].hidden,false);
  assert.equal(asked(),askedOnce,'nothing is calculated again'); assert.equal(saved.length,1,'coming back adds no record');
  dom.driver.value='HAM'; await fire('driver','change'); dom.lap.value='20'; await fire('lap','input'); assert.equal(dom.reveal.hidden,false,'another driver has no result yet');
  dom.driver.value='VER'; await fire('driver','change'); dom.lap.value='20'; await fire('lap','input'); assert.equal(dom.reveal.hidden,false,'changing the driver forgets the results'); assert.equal(dom['rejoin-truth'].hidden,true);
  holdNext='review'; const late=fire('reveal'); await flush(); assert.match(dom.reveal.textContent,/^對照中… \d+ 秒$/,'the button counts the seconds');
  dom.lap.value='21'; await fire('lap','input');
  assert.equal(dom['rejoin-truth'].hidden,true,'a new lap hides the old result'); assert.equal(dom['rejoin-answer'].textContent,'約第 6 名');
  held(); await late; await flush(); assert.equal(dom['rejoin-truth'].hidden,true,'a late result cannot appear under another lap'); assert.equal(saved.length,1,'a discarded result is not recorded'); assert.equal(dom.reveal.textContent,'對答案');
  dom.lap.value='30'; await fire('lap','input');
  assert.equal(dom['outlook-cards'].hidden,true); assert.match(dom['outlook-note'].textContent,/只能在路面乾的時候回答/); assert.equal(dom.reveal.disabled,true);
  dom.lap.value='20'; await fire('lap','input'); assert.equal(dom['outlook-cards'].hidden,false); assert.equal(dom.reveal.disabled,false);
  assert.equal(dom['whole-race-label-mc'].textContent,'模擬僅供參考：測試時，沒有比直接猜「名次不變」準','every race, also a "validated" dry one, carries the whole-race label');
  assert.equal(dom['race-tag'].hidden,true);

  // The own-strategy tab is gone for good: no trace on the page, and the page never asks for it.
  assert.doesNotMatch(html,/自己試|自己選|整場比較|panel-try|rival-policy|playback-mode|ghost/);

  // Timing tower.
  const towerFrame=extra=>sceneConfig.onFrame({...playback,leader_lap:30,standings:[{driver:'VER',team:{color:'#3671C6'},selected:true,interval:{text:'Interval'},compound:'HARD'},{driver:'HAM',team:{color:'#111316'},interval:{text:'+1.234'},compound:'MEDIUM'}],...extra});
  towerFrame({flag:'GREEN',race_time_s:3725});
  assert.doesNotMatch(dom['live-standings'].innerHTML,/brand-mark/,'tower has no wordmark');
  assert.match(dom['live-standings'].innerHTML,/Lap <b>30<\/b> \/ 57</,'lap counter');
  assert.match(dom['live-standings'].innerHTML,/gap is-label">Interval</,'leader shows Interval');
  assert.match(dom['live-standings'].innerHTML,/\+1\.234/,'interval to the car ahead');
  assert.match(dom['live-standings'].innerHTML,/tyre-medium" title="MEDIUM">M</,'tyre letter');
  assert.match(dom['live-standings'].innerHTML,/flag-green">1:02:05</,'footer shows the race clock');
  towerFrame({flag:'RED',race_time_s:3726});
  assert.match(dom['live-standings'].innerHTML,/flag-red">Red Flag</,'red flag replaces the clock');
  towerFrame({flag:'SC',race_time_s:3727});
  assert.match(dom['live-standings'].innerHTML,/flag-sc">Safety Car</);
  assert.equal(dom['live-standings'].hidden,false,'timing tower is shown');
  dom['scene-motion'].onclick(); assert.equal(playback.playing,true); dom['scene-motion'].onclick(); assert.equal(playback.playing,false);
  dom['playback-time'].value='123'; await fire('playback-time','input');
  assert.equal(playback.time_s,123); assert.equal(Number(dom.lap.value),20,'playback seeking does not change decision cutoff');
  dom['playback-speed'].value='60'; await fire('playback-speed','change'); assert.equal(playback.speed,60);
  dom['playback-speed'].value='1'; await fire('playback-speed','change'); assert.equal(playback.speed,1,'normal 1x real-time speed');

  // The what-if flag (random simulation, assistant) shows its lap range and leaves the replay alone.
  dom.scenario.value='SC'; await fire('scenario','change'); assert.equal(dom['sc-range'].hidden,false); assert.equal(playback.time_s,123);
  // The assumed condition starts on the next lap at the earliest: a lap already driven is corrected, not sent.
  const next=Number(dom.lap.value)+1; dom['sc-start'].value=String(next-1); dom['sc-end'].value=String(next-1); await fire('sc-start','change');
  assert.deepEqual([dom['sc-start'].min,dom['sc-start'].value,dom['sc-end'].min,dom['sc-end'].value].map(Number),[next,next,next,next]);
  dom.scenario.value='green'; await fire('scenario','change'); assert.equal(dom['sc-range'].hidden,true);

  // A new lap moves the replay; an unusable lap says so.
  dom.lap.value='22'; await fire('lap','input'); assert.equal(toasts.length,0,'picking a usable race, driver or lap shows no message');
  assert.equal(sceneConfig.field.historical,true); assert.equal(playback.time_s,2200);
  assert.equal(dom['scene-motion'].disabled,false,'the real-race replay stays playable after the cutoff changes');
  failNextState=true; dom.lap.value='22'; await fire('lap','input');
  assert.deepEqual(lastToast(),{message:'這一圈不能選，請換一圈',error:true},'an unusable lap is not reported as a success');
  // An unsupported (wet / 2026) race is replay-only.
  const stateRequests=requests.filter(r=>r.url.startsWith('/api/state?')).length;
  dom.scenario.value='RED'; await fire('scenario','change');
  dom.race.value='2026_saopaulo_R'; await fire('race','change');
  assert.equal(dom.scenario.value,'green','a red flag picked for one race is not carried into the next race');
  assert.equal(requests.filter(r=>r.url.startsWith('/api/state?')).length,stateRequests,'no decision state is requested for unsupported races');
  assert.equal(dom['race-tag'].textContent,'這場只能看比賽'); assert.match(dom['race-tag'].title,/有車用雨胎/);
  assert.equal(dom['scene-motion'].disabled,false,'history replay remains available');
  dom.race.value='2025_bahrain_R'; await fire('race','change'); assert.equal(dom['race-tag'].hidden,true);
  dom.driver.value='VER'; await fire('driver','change');
  assert.equal(Number(dom.lap.value),20,'a manual driver change still takes the suggested decision lap');
  // Tyre changes: a picked driver opens one lap before the first change the system can answer; each change is a button.
  const stopsAt=(code,laps)=>{const car=vm.runInContext('state',sandbox).history.drivers.find(c=>c.driver===code);car.laps.forEach(r=>{r.pit_in=laps.includes(r.lap);r.compound=laps.filter(l=>l<r.lap).length%2?'MEDIUM':'HARD';});};
  stopsAt('VER',[3,16,38]); stopsAt('NOR',[4]);
  dom.driver.value='VER'; await fire('driver','change');
  assert.equal(Number(dom.lap.value),15,'opens one lap before the tyre change, past the first four laps');
  const stopButtons=()=>[...dom['lap-stops'].innerHTML.matchAll(/data-lap="(\d+)" aria-pressed="(\w+)".*?第 (\d+) 圈<\/button>/g)].map(m=>m.slice(1)), stopDots=()=>(dom['lap-stops'].innerHTML.match(/<i /g)||[]).length;
  assert.equal(dom['lap-stops'].hidden,false); assert.deepEqual(stopButtons(),[['2','false','3'],['15','true','16'],['37','false','38']],'the laps are listed from the start');
  assert.equal(stopDots(),1,'the tyre of a later change is part of the answer'); assert.equal((dom['lap-stops'].innerHTML.match(/title="換/g)||[]).length,1);
  assert.equal((dom.stints.innerHTML.match(/class="stint/g)||[]).length,2,'only the tyres used so far'); assert.doesNotMatch(dom['pit-marks'].innerHTML,/第 (16|38) 圈進站/); assert.match(dom['pit-marks'].innerHTML,/第 3 圈進站/);
  assert.doesNotMatch(dom.chart.innerHTML,/第 16 圈：/); assert.match(dom.chart.innerHTML,/第 15 圈：/);
  await fire('reveal'); assert.equal(stopDots(),3); assert.equal((dom.stints.innerHTML.match(/class="stint/g)||[]).length,4); assert.match(dom['pit-marks'].innerHTML,/第 38 圈進站/); assert.match(dom.chart.innerHTML,/第 16 圈：/);
  assert.deepEqual(stopButtons(),[['2','false','3'],['15','true','16'],['37','false','38']]);
  await dom['lap-stops'].events.click({target:{closest:()=>({dataset:{lap:'37'}})}}); await flush();
  assert.equal(Number(dom.lap.value),37,'a tyre-change button moves to the lap before it'); assert.equal(Number(dom['lap-number'].value),37);
  assert.match(dom['lap-stops'].innerHTML,/data-lap="37" aria-pressed="true"/);
  dom.driver.value='NOR'; await fire('driver','change'); assert.equal(Number(dom.lap.value),3,'only an early change: still the lap before it'); assert.deepEqual(stopButtons(),[['3','true','4']]); assert.equal(stopDots(),0,'another driver: the tyre is hidden again');
  dom.driver.value='TSU'; await fire('driver','change'); assert.equal(Number(dom.lap.value),20,'no tyre change: the suggested lap'); assert.match(dom['lap-stops'].innerHTML,/當年沒有換胎/);

  // Your own tyre plan: simulated without the later race, then next to the system and the real plan; the 3D track follows.
  const planCalls=()=>requests.filter(r=>r.url==='/api/plan'), sourceButtons=()=>[...dom['replay-source'].innerHTML.matchAll(/data-kind="(\w+)" aria-pressed="(\w+)"/g)].map(m=>m.slice(1).join(':'));
  const pick=async kind=>{await dom['replay-source'].events.click({target:{closest:()=>({dataset:{kind}})}});await flush();};
  dom.driver.value='VER'; await fire('driver','change'); dom.lap.value='20'; await fire('lap','input');
  assert.equal(dom['own-run'].disabled,false); assert.equal(Number(dom['own-lap-1'].value),21); assert.deepEqual([dom['own-tyre-1'].value,Number(dom['own-lap-2'].value),dom['own-tyre-2'].value],['HARD',41,'MEDIUM'],'many laps left: two stops, one set would not last');
  dom.lap.value='40'; await fire('lap','input'); assert.deepEqual([dom['own-tyre-1'].value,dom['own-tyre-2'].value,dom['own-lap-2'].disabled],['MEDIUM','',true],'few laps left: one stop, not the tyre already on the car');
  dom.lap.value='20'; await fire('lap','input'); dom['own-tyre-2'].value='';
  assert.equal(dom['replay-source'].hidden,true,'nothing to switch before a simulation');
  dom['own-lap-1'].value='30'; dom['own-tyre-1'].value='SOFT'; await fire('own-tyre-1','change');
  const askedBefore=requests.filter(r=>r.url.startsWith("/api/review")).length;
  await fire('own-run');
  assert.deepEqual(JSON.parse(JSON.stringify(planCalls().at(-1).body)),{session_id:'2025_bahrain_R',driver:'VER',as_of_lap:20,stops:[{lap:30,compound:'SOFT'}],hindsight:false});
  assert.equal(requests.filter(r=>r.url.startsWith('/api/review')).length,askedBefore,'simulating never asks for the real result');
  assert.equal(dom['own-answer'].textContent,'約第 3 名'); assert.match(dom['own-brief'].textContent,/只看第 20 圈為止/);
  // The recorded race goes on, and the simulated car joins it on the same clock from the moment of the decision.
  assert.equal(sceneConfig.field.historical,true); assert.equal(playback.playing,true); assert.equal(playback.time_s,2000,'played from the decision'); assert.match(dom['pit-marks'].innerHTML,/你的模擬：第 30 圈進站/);
  assert.deepEqual(sourceButtons(),['real:true','own:true'],'both at once'); assert.equal(mainName,'當年'); assert.deepEqual(Array.from(ghostCars,c=>c.name),['你的模擬']);
  assert.equal(ghostCars[0].segments[0].start_time_s,2000,'simulated time zero is the decision on the race clock'); assert.equal(ghostCars[0].segments.at(-1).end_time_s,5722,'nothing is taken out before the real result is known');
  assert.equal(ghostCars[0].positions[25],2); assert.equal(ghostCars[0].finish_position,3,'the place of the short answer');
  assert.match(dom['live-compare-body'].innerHTML,/當年紀錄.*你的模擬<\/td><td>第 3 名.*軟胎 3 圈.*快 4\.2 秒.*事前猜的/s); assert.doesNotMatch(dom['live-compare-body'].innerHTML,/差不多/,'no verdict while the error is still in the gap');
  playback.time_s=700; await fire('reveal');
  assert.match(requests.filter(r=>r.url.startsWith('/api/review')).at(-1).url,/&own=30-SOFT$/);
  assert.match(dom['real-strategy'].innerHTML,/<strong>你的和當年分不出誰快<\/strong>.*<th>你的<\/th><th>系統<\/th><th>當年<\/th>.*第 30 圈換軟胎.*事前猜名次<\/th><td>第 3 名<\/td><td>第 5 名<\/td><td>第 7 名.*和當年比<\/th><td>分不出誰快<\/td><td>快 10\.8 秒/s);
  // A set that runs longer than the model has seen on this track gets a reminder (2026 Hungary HAD, lap 18).
  {
    const html=vm.runInContext(`(()=>{const keep=[$('race').value,$('lap').value,state.rows,state.races,$('real-strategy').innerHTML];
      $('race').value='2026_hungary_R';$('lap').value='18';state.rows=[{lap:18,compound:'MEDIUM',tyre_age:18}];state.races=[{session_id:'2026_hungary_R',season:2026,race:'Hungary',total_laps:70}];
      const e={position:6};
      renderRealStrategy({available:true,basis:'decision_time',verdict:'system_faster',difference_s:-12.6,text:'建議比較快：x',reasons:[],
        own:{text:'第 19 圈換硬胎、第 47 圈換中性胎',stops:[{lap:19,compound:'HARD'},{lap:47,compound:'MEDIUM'}],conclusion:'你的和當年差不多：x',verdict:'about_equal',difference_s:-3,simulated_s:4508.6,position:6,expected:e},
        system:{text:'第 18 圈換軟胎、第 48 圈換軟胎',stops:[{lap:18,compound:'SOFT'},{lap:48,compound:'SOFT'}],simulated_s:4499,position:6,expected:e},
        actual:{text:'第 19 圈換硬胎、第 42 圈換硬胎',stops:[],simulated_s:4511.6,real_s:4500,position:6,real_position:6,retired_after_lap:null,expected:e}});
      const h=$('real-strategy').innerHTML; [$('race').value,$('lap').value,state.rows]=keep; state.races=keep[3]; $('real-strategy').innerHTML=keep[4]; return h;})()`,sandbox);
    const c=[...html.matchAll(/class="caution">(.*?)<\/p>/g)].map(m=>m[1]);
    assert.deepEqual(c,['系統的軟胎要跑 30 圈，模型在這條賽道只學過 18 圈，僅供參考。']); assert.doesNotMatch(html,/沒跑過/);
  }
  // After the reveal all three run together, with the simulator's own error taken out lap by lap.
  assert.deepEqual(planCalls().slice(-2).map(r=>[r.body.stops[0].lap,r.body.hindsight]),[[30,true],[27,true]],'the same reruns as the table'); assert.equal(playback.time_s,700,'at the same moment of the race');
  assert.deepEqual(sourceButtons(),['real:true','own:true','system:true']); assert.deepEqual(Array.from(ghostCars,c=>c.key),['own','system']);
  const endOf=(car,lap)=>car.segments.find(s=>s.kind==='lap'&&s.lap===lap).end_time_s;
  assert.equal(endOf(ghostCars[0],25),2499-10,'the rerun of the real plan was 10 s slow by lap 25'); assert.equal(endOf(ghostCars[0],57),5722-74);
  assert.equal(endOf(ghostCars[0],32),2000+1222-24,'the lap of the real stop uses the laps around it, not the clock inside the pit lane');
  assert.equal(ghostCars[0].segments.find(s=>s.kind==='pit').duration_s,22,'a stop keeps its length'); assert.equal(ghostCars[0].positions[25],1,'the place among the real cars, as drawn');
  assert.match(dom['live-compare-body'].innerHTML,/你的模擬.*系統模擬.*模擬誤差 [\d.]+ 秒，已扣掉/s);
  // Each button adds or removes one car; the last one stays. Without the recorded race the simulated field is shown.
  await pick('own'); assert.deepEqual(sourceButtons(),['real:true','own:false','system:true']); assert.deepEqual(Array.from(ghostCars,c=>c.key),['system']); assert.equal(playback.time_s,700,'the race does not jump');
  await pick('real'); assert.deepEqual(JSON.parse(JSON.stringify(sceneConfig.field.made_for.stops)),[{lap:27,compound:'HARD'}]); assert.equal(ghostCars.length,0); assert.equal(vm.runInContext('state.blindReplay',sandbox),false);
  await pick('system'); assert.deepEqual(sourceButtons(),['real:false','own:false','system:true'],'one car always stays');
  playback.time_s=300; const fetched=planCalls().length; await pick('own'); assert.equal(planCalls().length,fetched,'a finished simulation is kept'); assert.equal(sceneConfig.field.made_for.stops[0].lap,30); assert.deepEqual(Array.from(ghostCars,c=>c.key),['system']); assert.equal(mainName,'你的');
  assert.equal(ghostCars[0].segments[0].start_time_s,0,'two simulations share their own clock, nothing is taken out'); assert.match(dom['live-compare-body'].innerHTML,/和你的比.*其他車也是模擬的/s);
  await pick('real'); assert.equal(sceneConfig.field.historical,true); assert.equal(playback.time_s,2300,'the recorded race continues at the same race time'); assert.equal(ghostCars.length,2);
  dom['own-lap-1'].value='31'; await fire('own-lap-1','change'); assert.equal(dom['own-answer'].hidden,true); assert.deepEqual(Array.from(ghostCars,c=>c.key),['system'],'an edited plan drops the old simulation');
  dom['own-lap-1'].value='99'; dom['own-lap-1'].max='56'; await fire('own-run'); assert.match(lastToast().message,/換胎圈數請填 20 到 56/); dom['own-lap-1'].value='31';
  failPlan='illegal_strategy: two distinct dry compounds required, including history'; await fire('own-run'); assert.equal(lastToast().message,'一場比賽至少要用兩種輪胎，請換別種。'); assert.equal(dom['own-run'].disabled,false);
  failPlan='unsupported_tyre_age: HARD total age 37 exceeds model limit 30; 這套輪胎超過模型學過的使用圈數'; await fire('own-run'); assert.equal(lastToast().message,'硬胎要跑 37 圈，系統最多只能算 30 圈。請改圈數，或再加一次換胎。');
  await fire('reveal'); assert.doesNotMatch(requests.filter(r=>r.url.startsWith('/api/review')).at(-1).url,/own=/,'a refused plan is not compared'); assert.deepEqual(sourceButtons(),['real:true','system:true']);
  failPlan='unsupported_lapped_field: a car is more than one lap behind'; await fire('own-run'); assert.match(dom['own-brief'].textContent,/現在不能先模擬/); assert.equal(dom['replay-source'].hidden,true);
  await fire('reveal'); assert.match(requests.filter(r=>r.url.startsWith('/api/review')).at(-1).url,/&own=31-SOFT$/,'it can still be compared afterwards');
  dom['own-lap-1'].value='33'; holdNext='plan'; const slow=fire('own-run'); await flush(); assert.equal(dom['own-run'].disabled,true); assert.equal(dom.reveal.disabled,true);
  dom.lap.value='22'; await fire('lap','input'); held(); await slow; await flush();
  assert.equal(sceneConfig.field.historical,true,'a late simulation never replaces the newly chosen lap'); assert.equal(dom['own-answer'].hidden,true); assert.equal(Number(dom['own-lap-1'].value),23); assert.equal(dom['own-run'].disabled,false);
  dom['own-lap-1'].value='33'; dom['own-tyre-1'].value='SOFT'; dom['own-tyre-2'].value=''; await fire('own-run'); assert.equal(planCalls().at(-1).body.as_of_lap,22,'the late answer of another lap is not reused');
  holdNext='plan'; const first=fire('reveal'); await flush(); const sentNow=planCalls().length; await pick('own');
  assert.equal(planCalls().length,sentNow,'never two calculations at once'); assert.equal(dom['own-run'].disabled,true); held(); await first; await flush(); assert.equal(dom['own-run'].disabled,false); assert.deepEqual(sourceButtons(),['real:true','own:true','system:true']);
  // Leaving this lap and coming back brings the comparison and all three cars back without a new calculation.
  const table=dom['real-strategy'].innerHTML, askedNow=asked(), savedNow=saved.length;
  dom.lap.value='23'; await fire('lap','input'); assert.deepEqual(sourceButtons(),['real:true']); assert.equal(dom.reveal.hidden,false);
  dom.lap.value='22'; await fire('lap','input'); assert.deepEqual(sourceButtons(),['real:true','own:true','system:true']); assert.deepEqual(Array.from(ghostCars,c=>c.key),['own','system']);
  assert.equal(dom['real-strategy'].innerHTML,table); assert.equal(dom['own-lap-1'].value,30); assert.equal(asked(),askedNow); assert.equal(saved.length,savedNow); assert.equal(dom['own-run'].disabled,false);
  // A car the server cannot simulate is left out, the others stay.
  await pick('own'); await pick('system'); dom['own-lap-1'].value='34'; await fire('own-lap-1','change'); assert.deepEqual(sourceButtons(),['real:true','system:false']);
  const recalculated=planCalls().length;
  await openRecord(saved.find(r=>r.snapshot.data.review?.strategy?.own).id);
  assert.match(dom['real-strategy'].innerHTML,/<th>你的<\/th>/); assert.equal(dom['own-tyre-1'].value,'SOFT'); assert.equal(dom['own-answer'].textContent,'約第 3 名'); assert.deepEqual(sourceButtons(),['real:true','own:false','system:false'],'a restored record can be played again'); assert.equal(planCalls().length,recalculated,'opening a record calculates nothing'); await pick('own'); assert.deepEqual(Array.from(ghostCars,c=>c.key),['own']);
  // Forecasts of the short questions are settled by the recorded race while it plays, never earlier.
  dom.lap.value='20'; await fire('lap','input');
  const race20=historyData('x'), change=(driver,lap)=>{const l=race20.drivers.find(c=>c.driver===driver).laps;l[lap-1].pit_in=true;l.slice(lap).forEach((r,i)=>{r.compound='SOFT';r.tyre_age=i+1;});};
  change('VER',21); change('NOR',23); race20.drivers.find(c=>c.driver==='PIA').laps[21].lap_end_s-=5; sandbox.testRace=race20;
  const outlook=(ahead,behind,position)=>{const o=outlookData(20);o.rejoin.position=position;Object.assign(o.rival_stops.ahead,{driver:ahead,after_lap:20});Object.assign(o.rival_stops.behind,{driver:behind,after_lap:20});sandbox.testOutlook=o;vm.runInContext('state.history=testRace;state.outlook=testOutlook;window.pitwallCompare.clear()',sandbox);};
  const at=t=>{sceneConfig.onFrame({...playback,playing:false,historical:true,ghosts:[],time_s:t});return [...dom['live-compare-body'].innerHTML.matchAll(/<td class="(\w*)">([^<]+)<\/td><\/tr>/g)].map(m=>m.slice(1).join(':'));};
  outlook('NOR','ALO',2);
  assert.deepEqual(at(2001),[':還沒',':還沒',':還沒',':對答案後顯示']); assert.deepEqual({...carNotes},{NOR:'進站 36%',ALO:'進站 62%'});
  assert.deepEqual(at(2200).slice(0,3),['up:第 2 名 ✓',':還沒',':還沒'],'the place is known at the end of the lap out of the pits'); at(1900); assert.deepEqual({...carNotes},{},'nothing on the cars before the decision');
  assert.deepEqual(at(2300).slice(1,3),['down:第 23 圈進站 ✗',':還沒']); assert.equal(carNotes.NOR,'猜錯 ✗'); assert.deepEqual(at(2500).slice(1,3),['down:第 23 圈進站 ✗','down:沒進站 ✗']); assert.deepEqual({...carNotes},{ALO:'猜錯 ✗'},'the verdict leaves the car after a while');
  const tried=(won,status)=>{sandbox.testDuel={undercut:{attack:{status,won}}};vm.runInContext('state.outlook.undercut.attack.driver="NOR";window.pitwallCompare.review(testDuel)',sandbox);};
  tried(false,'scored'); assert.equal(at(2399)[3],':還沒','settled one lap after the rival stopped too'); assert.equal(at(2400)[3],':沒超過'); tried(null,'not_tried'); assert.deepEqual([at(2099)[3],at(2100)[3]],[':還沒',':當年沒先進站']);
  race20.race_control={periods:[{kind:'VSC',start_s:2050,end_s:2100}]}; outlook('NOR','ALO',2); assert.equal(at(2300)[0],':有 Virtual Safety Car，不算','a neutralised stop is not judged');
  dom.driver.value='ALO'; outlook('SAI','NOR',2); assert.equal(at(2300)[0],':當年沒在這時進站');

// During the race the panel only says who still has to stop; the verdict waits until both cars have finished.
{
  const v=(o)=>{sandbox.o=o;return vm.runInContext(`(()=>{
    const saved=state.history;
    const lap=(n,a,b)=>({kind:'lap',lap:n,progress_from:n-1,progress_to:n,start_time_s:a,end_time_s:b,duration_s:b-a});
    const pit=(n,a,b)=>({kind:'pit',lap:n,progress_from:n,progress_to:n,start_time_s:a,end_time_s:b,duration_s:b-a});
    const me=$('driver').value,cut=Number($('lap').value);
    const comp=n=>o.before&&n<cut?'MEDIUM':n<=cut+2?'HARD':'SOFT';
    const rows=[]; for(let n=1;n<=cut+3;n++){const e=100+(n-cut)*100; rows.push({lap:n,lap_start_s:e-100,lap_end_s:e,lap_time_s:100,compound:comp(n),stint:comp(n),tyre_age:n,position:4,pit_in:n===cut+2||(!!o.before&&n===cut-1),pit_in_time_s:n===cut+2?e-1:null,pit_out_time_s:n===cut+3?e-80:null,track_status:'1'});}
    state.history={drivers:[{driver:me,team:'x',status:'Finished',finished:true,final_position:4,grid_position:4,laps:rows}]};
    const T=-historyTimeline(me).t0;
    const field={selected_driver:me,race_elapsed_at_t0_s:0,cars:[{driver:me,finish_position:4,segments:[lap(cut,T,T+100),lap(cut+1,T+100,T+200),pit(cut+1,T+200,T+220),lap(cut+2,T+220,T+310),lap(cut+3,T+310,T+400)]}]};
    window.pitwallCompare.build({main:'real',others:['system'],runs:{system:field},strategy:{actual:{stops:[],simulated_by_lap_s:[0,100,200,300]}}});
    window.pitwallCompare.frame({historical:false,playing:false,time_s:T+o.t,position:4,selected:{progress:cut,finished:!!o.end},standings:null,ghosts:[{key:'system',name:'系統模擬',color:'#fff',position:4,compound:'HARD',tyre_age:1,phase:'track',gap_s:o.gap??-6.2,finished:!!o.end}]});
    const h=$('live-compare-body').innerHTML; state.history=saved;
    return (/<small>(.*?)<\\/small>/.exec(h)||[])[1]||'(none)';})()`,sandbox);};
  const got={before_any:v({t:150}),system_in:v({t:205}),system_in_had_stop:v({t:205,before:1}),both:v({t:350}),end_small:v({t:400,end:1}),end_big:v({t:400,end:1,gap:-12})};
  assert.deepEqual(got,{before_any:'(none)',system_in:'當年還沒進站',system_in_had_stop:'多進站 1 次',both:'(none)',end_small:'分不出誰快',end_big:'(none)'});
}
  // Per-lap times are missing in older saved results: the gap is shown as it is, and says so.
  dom.driver.value='TSU'; await fire('driver','change'); dom.driver.value='VER'; await fire('driver','change'); dom.lap.value='20'; await fire('lap','input'); await fire('reveal');
  assert.match(dom['live-compare-body'].innerHTML,/系統模擬.*已扣掉/s); sandbox.testField=planData({hindsight:true}).timeline;
  const raw=vm.runInContext("window.pitwallCompare.build({main:'real',others:['system'],runs:{system:testField},strategy:{actual:{stops:[]}}})",sandbox); sceneConfig.onFrame({...playback,playing:false});
  assert.equal(raw[0].finish_position,7); assert.match(dom['live-compare-body'].innerHTML,/差距裡有模擬誤差/); assert.doesNotMatch(dom['live-compare-body'].innerHTML,/差不多|已扣掉/);
  vm.runInContext("window.pitwallCompare.build({main:'real',others:[],runs:{},strategy:null})",sandbox); sceneConfig.onFrame({...playback,ghosts:[],playing:false,historical:false}); assert.equal(dom['live-compare'].hidden,true,'nothing to compare: no panel');
  console.log('App smoke passed: three short answers -> real result, own plan next to system and real, timing tower, playback, recovery, replay-only races, test records.');
})().catch(error=>{console.error(error);process.exitCode=1;});
