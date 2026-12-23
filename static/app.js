'use strict';
const form=document.querySelector('#prediction-form');
const result=document.querySelector('#result'), debug=document.querySelector('#api-debug');
function line(text,cls=''){ const p=document.createElement('p');p.textContent=text;if(cls)p.className=cls;return p; }
form.addEventListener('submit',async e=>{
 e.preventDefault();
 const payload=Object.fromEntries(Array.from(new FormData(form),([k,v])=>[k,Number(v)]));
 const button=form.querySelector('button');button.disabled=true;
 result.replaceChildren(line('Running simulation...'));
 try {
  const res=await fetch('/api/v1/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  const data=await res.json();
  debug.textContent='POST /api/v1/predict\nRequest: '+JSON.stringify(payload,null,2)+'\nHTTP '+res.status+'\nResponse: '+JSON.stringify(data,null,2);
  if(!res.ok) throw Error(data.error||'Request failed');
  result.replaceChildren(line(data.interpretation,'tag'),line(data.score+'%','score'),line('Model: '+data.model),line('Uncalibrated synthetic-model score, not a real-world probability.','muted'));
 } catch(err) {result.replaceChildren(line('Unable to complete simulation: '+err.message,'notice'));} finally {button.disabled=false;}
});
