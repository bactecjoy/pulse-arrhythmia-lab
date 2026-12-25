const FEATURES = [
  {key:'heart_rate',fa:'ضربان قلب',en:'HEART RATE',min:70,max:170,step:1,value:120.86,unit:'bpm'},
  {key:'pr_interval',fa:'فاصله PR',en:'PR INTERVAL',min:130,max:210,step:1,value:168.86,unit:'ms'},
  {key:'qrs_duration',fa:'مدت QRS',en:'QRS DURATION',min:85,max:155,step:1,value:118.88,unit:'ms'},
  {key:'qt_interval',fa:'فاصله QT',en:'QT INTERVAL',min:370,max:480,step:1,value:422.21,unit:'ms'},
  {key:'rr_variability',fa:'تغییرپذیری RR',en:'RR VARIABILITY',min:25,max:125,step:1,value:82.04,unit:'ms'},
  {key:'st_elevation',fa:'ارتفاع قطعه ST',en:'ST ELEVATION',min:0,max:.32,step:.01,value:.106,unit:'mV'},
  {key:'t_wave_inversion',fa:'معکوس‌شدن موج T',en:'T-WAVE INVERSION',min:.2,max:.95,step:.01,value:.54,unit:'index'},
  {key:'lf_hf_ratio',fa:'نسبت LF/HF',en:'LF / HF RATIO',min:.8,max:2.8,step:.01,value:1.83,unit:'ratio'}
];
let model=null;
const $=id=>document.getElementById(id);
const faNum=n=>new Intl.NumberFormat('fa-IR',{maximumFractionDigits:2}).format(n);
function renderControls(){
  $('controlsGrid').innerHTML=FEATURES.map((f,i)=>`<div class="control"><div class="control-top"><div><label for="f${i}">${f.fa}</label><span class="en">${f.en}</span></div><output class="value" id="v${i}">${faNum(f.value)}</output></div><input id="f${i}" type="range" min="${f.min}" max="${f.max}" step="${f.step}" value="${f.value}" aria-label="${f.fa}"><div class="range-limits"><span>${f.min}</span><span>${f.unit}</span><span>${f.max}</span></div></div>`).join('');
  FEATURES.forEach((f,i)=>$('f'+i).addEventListener('input',()=>{$('v'+i).textContent=faNum(Number($('f'+i).value));predict();}));
}
function getInputs(){return FEATURES.map((f,i)=>Number($('f'+i).value));}
function treeProbability(tree,scaled){let node=0,guard=0;while(tree.feature[node]!==-2&&guard++<tree.feature.length){const feature=tree.feature[node];node=scaled[feature]<=tree.threshold[node]?tree.children_left[node]:tree.children_right[node];}return Number(tree.value[node*2+1]??0);}
function predict(){
  if(!model)return;
  const x=getInputs();
  const scaled=x.map((v,i)=>(v-model.mean[i])/(model.scale[i]||1));
  const score=model.estimators.reduce((sum,t)=>sum+treeProbability(t,scaled),0)/model.estimators.length;
  const pct=Math.max(0,Math.min(1,score))*100;
  const label=score>=.5;
  // آستانه‌های ۳۰ و ۷۰ فقط برای نمایش آموزشی رابط کاربری هستند؛ نه مرز پزشکی.
  let status,color,title,description;
  if(pct<30){
    status='همخوانی بیشتر با کلاس بدون آریتمی';
    color='#55d6a5';
    title='الگوی ورودی با کلاس بدون آریتمی همخوانی دارد';
    description='مدل این ورودی‌ها را به کلاس ۰ نسبت داده است. این خروجی به‌تنهایی سلامت قلب را تأیید نمی‌کند.';
  }else if(pct<70){
    status='نتیجه مرزی · نیازمند بررسی';
    color='#e8bd68';
    title=label?'الگوی ورودی با کلاس آریتمی همخوانی دارد':'الگوی ورودی با کلاس بدون آریتمی همخوانی دارد';
    description='امتیاز مدل در بازه میانی قرار دارد؛ نتیجه را با احتیاط و صرفاً به‌عنوان خروجی طبقه‌بندی آموزشی در نظر بگیرید.';
  }else{
    status='همخوانی بیشتر با کلاس آریتمی';
    color='#ff806d';
    title='الگوی ورودی با کلاس آریتمی همخوانی دارد';
    description='مدل این ورودی‌ها را به کلاس ۱ نسبت داده است. این نتیجه تشخیص پزشکی یا احتمال قطعی ابتلا نیست.';
  }
  $('probability').textContent=faNum(pct)+'٪';
  $('gaugeValue').style.strokeDashoffset=490.1*(1-pct/100);
  $('gaugeValue').style.stroke=color;
  $('probability').style.color=color;
  $('resultTitle').textContent=title;
  $('resultTitle').style.color=color;
  $('resultDescription').textContent=description;
  $('classValue').textContent=label?'CLASS 1 · آریتمی':'CLASS 0 · بدون آریتمی';
  const statusEl=$('resultStatus');
  statusEl.textContent=status;
  statusEl.style.setProperty('--status-color',color);
  statusEl.dataset.level=pct<30?'low':pct<70?'mid':'high';
  $('thresholdHint').textContent=pct<30?'کمتر از ۳۰٪ · سطح نمایشی پایین':pct<70?'۳۰ تا کمتر از ۷۰٪ · سطح نمایشی میانی':'۷۰٪ و بالاتر · سطح نمایشی بالا';
}
async function loadModel(data){if(!data||!Array.isArray(data.features)||!Array.isArray(data.estimators)||!Array.isArray(data.mean)||!Array.isArray(data.scale)||data.features.length!==8||data.estimators.length===0)throw new Error('ساختار فایل مدل معتبر نیست.');model=data;$('modelStatus').textContent=`مدل فعال است · ${data.n_estimators||data.estimators.length} درخت تصمیم`;$('treeCount').textContent=String(data.n_estimators||data.estimators.length);predict();}
async function init(){renderControls();try{const response=await fetch('./model/model.json');if(!response.ok)throw new Error('model missing');await loadModel(await response.json());}catch(e){$('modelStatus').textContent='مدل بارگذاری نشد؛ فایل model/model.json را بررسی کنید.';$('resultTitle').textContent='مدل در دسترس نیست';}}
$('modelFile').addEventListener('change',async e=>{const file=e.target.files[0];if(!file)return;try{await loadModel(JSON.parse(await file.text()));$('modelStatus').textContent='مدل سفارشی با موفقیت بارگذاری شد.';}catch(err){$('modelStatus').textContent=err.message;}});
$('resetBtn').addEventListener('click',()=>{FEATURES.forEach((f,i)=>{$('f'+i).value=f.value;$('v'+i).textContent=faNum(f.value);});predict();});
$('sampleBtn').addEventListener('click',()=>{const sample=[151,194,139,466,112,.25,.83,2.52];FEATURES.forEach((f,i)=>{$('f'+i).value=sample[i];$('v'+i).textContent=faNum(sample[i]);});predict();});
init();
