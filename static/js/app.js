(()=>{
  const primary='#d4162b', dark='#a80b20', slate='#1e222b', grey='#abb0ba', pink='#f4a5b0';
  document.addEventListener('DOMContentLoaded',()=>{
    if(window.lucide){window.lucide.createIcons();}
    const menu=document.getElementById('menuButton'),side=document.getElementById('sidebar'),backdrop=document.getElementById('sidebarBackdrop');
    const close=()=>{side?.classList.remove('open');backdrop?.classList.remove('open');};
    menu?.addEventListener('click',()=>{side?.classList.toggle('open');backdrop?.classList.toggle('open');});backdrop?.addEventListener('click',close);
    document.querySelectorAll('.upload-zone input[type="file"]').forEach(input=>{
      const zone=input.closest('.upload-zone');
      input.addEventListener('change',()=>{if(input.files?.length){zone.querySelector('strong').textContent=input.files[0].name;}});
      ['dragenter','dragover'].forEach(event=>zone.addEventListener(event,()=>zone.classList.add('dragover')));
      ['dragleave','drop'].forEach(event=>zone.addEventListener(event,()=>zone.classList.remove('dragover')));
    });
    function showFallback(id){const c=document.getElementById(id);if(c){const p=document.createElement('p');p.className='form-help';p.textContent='Los gráficos interactivos requieren conexión a Internet para cargar Chart.js. Las tablas e indicadores siguen disponibles.';c.parentNode.appendChild(p);}}
    if(!window.Chart){['salesChart','alertChart','productChart','branchChart','comparisonChart','ratesChart','edaMonthlyChart','quantitiesChart','edaBranchesChart','stockBranchChart','rocChart','prChart','targetChart','channelChart'].forEach(showFallback);return;}
    Chart.defaults.font.family="'DM Sans',sans-serif";Chart.defaults.font.size=11;Chart.defaults.color='#8c919d';
    const fmt=(x)=>new Intl.NumberFormat('es-BO',{maximumFractionDigits:0}).format(x);
    function draw(id,type,labels,datasets,config={}){
      const el=document.getElementById(id);if(!el)return;
      new Chart(el,{type,data:{labels,datasets},options:{responsive:true,maintainAspectRatio:false,
        plugins:{legend:{display:datasets.length>1,position:'bottom',labels:{boxWidth:10,usePointStyle:true,padding:18}},tooltip:{backgroundColor:'#24262d',titleColor:'#fff',bodyColor:'#e8e8ef',padding:11,cornerRadius:7}},
        scales:type==='doughnut'?{}:type==='bar'&&config.horizontal?{x:{beginAtZero:true,grid:{color:'#f0f1f4'}},y:{grid:{display:false}}}:{x:{grid:{display:false},ticks:{maxRotation:45}},y:{beginAtZero:true,grid:{color:'#f0f1f4'}}},
        ...config.options}});
    }
    const d=window.mazaCharts||{};
    if(window.mazaPage==='analitica'){
      const mon=d.monthly||{labels:[],sales:[],alerts:[]};
      draw('salesChart','line',mon.labels,[{label:'Ventas (Bs)',data:mon.sales,borderColor:primary,backgroundColor:'rgba(216,22,42,.09)',fill:true,tension:.33,pointRadius:2,pointHoverRadius:5,borderWidth:2.5}]);
      draw('alertChart','bar',mon.labels,[{label:'Alertas',data:mon.alerts,backgroundColor:'#db263d',borderRadius:4,maxBarThickness:23}]);
      draw('productChart','bar',d.products?.labels||[],[{data:d.products?.values||[],backgroundColor:primary,borderRadius:5,maxBarThickness:19}],{horizontal:true,options:{indexAxis:'y',plugins:{legend:{display:false}}}});
      draw('branchChart','doughnut',d.branches?.labels||[],[{data:d.branches?.values||[],backgroundColor:[primary,slate,pink],borderColor:'#fff',borderWidth:3,hoverOffset:7}],{options:{cutout:'67%',plugins:{legend:{display:true,position:'bottom',labels:{boxWidth:10,padding:20}}}}});
    }
    if(window.mazaPage==='modelo'){
      draw('comparisonChart','bar',d.labels||[],[{label:'AP promedio CV (%)',data:d.values||[],backgroundColor:[primary,'#565b69','#9a9eac','#cbd0d9'],borderRadius:6,maxBarThickness:50}],{options:{plugins:{legend:{display:false}},scales:{y:{beginAtZero:true,max:100,grid:{color:'#f0f1f4'},title:{display:true,text:'Average Precision (%)'}},x:{grid:{display:false}}}}});
    }
    if(window.mazaPage==='modelo' && d.roc?.length){
      const axes=(x,y)=>({x:{type:'linear',min:0,max:1,title:{display:true,text:x}},y:{min:0,max:1,title:{display:true,text:y}}});
      draw('rocChart','scatter',[],[{label:'Modelo',data:d.roc,showLine:true,borderColor:primary,pointRadius:0,borderWidth:2},{label:'Azar',data:[{x:0,y:0},{x:1,y:1}],showLine:true,pointRadius:0,borderColor:grey,borderDash:[5,5]}],{options:{scales:axes('Tasa de falsos positivos','Tasa de verdaderos positivos')}});
      draw('prChart','scatter',[],[{label:'Modelo',data:d.pr,showLine:true,borderColor:primary,pointRadius:0,borderWidth:2},{label:'Proporción positiva',data:[{x:0,y:d.baseline},{x:1,y:d.baseline}],showLine:true,pointRadius:0,borderColor:grey,borderDash:[5,5]}],{options:{scales:axes('Recall','Precision')}});
    }
    if(window.mazaPage==='eda'){
      draw('targetChart','doughnut',d.target?.labels||[],[{data:d.target?.values||[],backgroundColor:[slate,primary],borderColor:'#fff',borderWidth:3}],{options:{cutout:'65%',plugins:{legend:{display:true,position:'bottom'}}}});
      draw('channelChart','bar',d.channels?.labels||[],[{label:'Tasa de alerta (%)',data:d.channels?.values||[],backgroundColor:[primary,slate,pink,grey,dark],borderRadius:6}],{options:{scales:{y:{beginAtZero:true,title:{display:true,text:'Ventas con alerta (%)'}}},plugins:{legend:{display:false},tooltip:{callbacks:{afterLabel:ctx=>'Ventas: '+fmt(d.channels.counts[ctx.dataIndex])}}}}});

      draw('ratesChart','bar',d.rates?.labels||[],[{label:'Tasa de alertas %',data:d.rates?.values||[],backgroundColor:primary,borderRadius:5,maxBarThickness:19}],{horizontal:true,options:{indexAxis:'y',plugins:{legend:{display:false}}}});
      draw('edaMonthlyChart','line',d.monthly?.labels||[],[{data:d.monthly?.values||[],label:'Unidades vendidas',borderColor:primary,backgroundColor:'rgba(223,22,40,.10)',fill:true,tension:.32,pointRadius:2,borderWidth:2.5}]);
      draw('quantitiesChart','scatter',[],[{label:'Frecuencia de ventas',data:(d.quantities?.labels||[]).map((x,i)=>({x:Number(x),y:d.quantities.values[i]})),showLine:true,borderColor:slate,backgroundColor:primary,pointBorderColor:'#fff',pointBorderWidth:2,pointRadius:6,pointHoverRadius:8,borderWidth:2,tension:0}],{options:{scales:{x:{type:'linear',beginAtZero:true,ticks:{precision:0},title:{display:true,text:'Unidades por venta'}},y:{beginAtZero:true,title:{display:true,text:'Número de ventas'}}},plugins:{legend:{display:false}}}});
      const branchUnits=d.branches?.units||[], branchAlerts=d.branches?.alerts||[];
      const branchColors=['#c81025','#20232b','#a3a8b3','#e99aa6','#7b2334'];
      draw('edaBranchesChart','doughnut',d.branches?.labels||[],[{label:'Unidades vendidas',data:branchUnits,backgroundColor:branchColors,borderColor:'#fff',borderWidth:4,hoverOffset:8}],{options:{cutout:'65%',plugins:{legend:{display:true,position:'bottom',labels:{usePointStyle:true,padding:15}},tooltip:{callbacks:{label:ctx=>{const total=branchUnits.reduce((a,b)=>a+b,0);return 'Unidades: '+fmt(ctx.raw)+' ('+(total?100*ctx.raw/total:0).toFixed(1)+'%)';},afterLabel:ctx=>'Alertas observadas: '+fmt(branchAlerts[ctx.dataIndex]||0)}}}}});
    }
    if(window.mazaPage==='stock'){
      draw('stockBranchChart','bar',d.map(r=>r.sucursal),[{label:'Códigos',data:d.map(r=>r.total),backgroundColor:slate,borderRadius:5},{label:'Con alerta',data:d.map(r=>r.alertas),backgroundColor:primary,borderRadius:5}]);
    }
  });
})();
