import Dashboard,{HistoryTable,keys,name,fmt,url} from './Dashboard'
import {Maximize, Minimize, LayoutDashboard, Columns2, History} from 'lucide-react'
import React, {useState, useEffect, useRef} from 'react'
import {createRoot} from 'react-dom/client'
import {Layers, UploadCloud, ScanLine, Download, Image as Photo, Cpu, ArrowRight, ChevronsLeftRight, LoaderCircle, RotateCcw} from 'lucide-react'
import './style.css'

const sample = '/static/contoh.png'
const modes = ['Bandingkan','Asli','Overlay','Mask']
async function decode(url){
  const im=new Image()
  im.src=url
  await im.decode()
  return im
}
async function prepare(src,mask,coverage){
  const [image,binary]=await Promise.all([decode(src),decode(mask)])
  const canvas=document.createElement('canvas')
  const scale=Math.min(1,1600/Math.max(image.width,image.height))
  const w=canvas.width=Math.max(1,Math.round(image.width*scale))
  const h=canvas.height=Math.max(1,Math.round(image.height*scale))
  const c=canvas.getContext('2d')
  c.imageSmoothingEnabled=false
  c.drawImage(binary,0,0,w,h)
  c.imageSmoothingEnabled=true
  const data=c.getImageData(0,0,w,h).data
  c.drawImage(image,0,0,w,h)
  const pixels=c.getImageData(0,0,w,h)
  let count=0
  for(let i=0;i<data.length;i+=4){
    if(!data[i])continue
    count++
    const a=(i/4)%w>0&&(i/4)%w<w-1&&data[i-4]&&data[i+4]&&data[i-4*w]&&data[i+4*w] ? .48 : .98
    ;[37,255,185].forEach((v,k)=>pixels.data[i+k]=pixels.data[i+k]*(1-a)+v*a)
  }
  c.putImageData(pixels,0,0)
  return {mask,overlay:canvas.toDataURL(),percent:coverage??count/(w*h)*100}
}

function Viewer({src,result,busy,ratio,selected}){
  const [mode,setMode]=useState(result?0:1)
  const [split,setSplit]=useState(45)
  const panel=useRef()
  const [full,setFull]=useState(false)
  useEffect(()=>{
    const sync=()=>setFull(document.fullscreenElement===panel.current)
    const escape=e=>{if(e.key==='Escape')setFull(false)}
    document.addEventListener('fullscreenchange',sync)
    document.addEventListener('keydown',escape)
    return ()=>{
      document.removeEventListener('fullscreenchange',sync)
      document.removeEventListener('keydown',escape)
    }
  },[])
  async function toggle(){
    if(document.fullscreenElement)await document.exitFullscreen()
    else if(full)setFull(false)
    else try{await panel.current.requestFullscreen()}catch{setFull(true)}
  }
  const label=full?'Keluar dari layar penuh':'Layar penuh'
  return <section ref={panel} className={'viewer'+(full?' expanded':'')}>
    <div className="bar"><h2><Layers/>Pratinjau</h2>
      <button className="expand" onClick={toggle} title={label} aria-label={label}>{full?<Minimize/>:<Maximize/>}</button>
      <div className="tabs">{modes.map((m,i)=><button key={m} disabled={!result&&i!==1} aria-pressed={mode===i} onClick={()=>setMode(i)}>{m}</button>)}</div>
    </div>
    <div className="stage">
      <div className="tile" style={{aspectRatio:ratio,width:full?'min(100cqw, calc(100cqh * '+ratio+'))':'min(100%, calc(clamp(470px, 58vh, 620px) * '+ratio+'))','--split':split+'%'}}>
        <img src={mode===3?result.mask:mode===2?result.overlay:src} alt={modes[mode]}/>
        {mode===0&&<>
          <img className="overlay" src={result.overlay} alt="Prediksi bangunan"/>
          <span className="left">Asli</span><span className="right">Overlay</span>
          <div className="divider"><ChevronsLeftRight/></div>
          <input aria-label="Geser batas perbandingan" type="range" min="0" max="100" value={split} onChange={e=>setSplit(e.target.value)}/>
        </>}
      </div>
      {busy&&<div className="busy"><LoaderCircle className="spin"/>Memproses citra…</div>}
    </div>
    <div className="bar foot"><span>{mode===0?'Geser garis untuk membandingkan':modes[mode]}</span>
     {result&&<a href={result.mask} download={`mask-${selected}.png`}><Download/>Unduh mask</a>}</div>
  </section>
}

const variant=k=>k==='resnet152_baseline'?'U-Net · Ablasi A · Epoch 48':k==='resnet152_fda_adaptif'?'FDA adaptif · Epoch 50':k==='resnet152_no_fda'?'BPN saja · Epoch 37':k==='resnet152'?'FDA saat training · Epoch 49':k==='resnet101_grid'?'U-Net V3 · Grid · Best 34':k==='resnet50'?'U-Net V4 · Final':k==='ref101'?'FDA + Entropy · Best':'U-Net V3 · Best'
function App(){
  const [page,go]=useState('dashboard')
  const [rows,setRows]=useState([])
  const [databaseError,warn]=useState('')
  const [results,update]=useState({})
  const [progress,report]=useState('')
  const [detail,setDetail]=useState(null)
  const dialog=useRef()
  async function refresh(){
    try{
      const res=await fetch('/api/history')
      if(!res.ok)throw Error()
      setRows(await res.json())
      warn('')
    }catch{warn('Riwayat gagal dimuat. Periksa server lokal.')}
  }
  useEffect(()=>{refresh()},[])
  async function view(r){
    try{
      const src=url(r,'image')
      const result=await prepare(src,url(r,'mask'),r.coverage)
      setDetail({r,src,result})
      dialog.current.showModal()
    }catch{warn('Gambar hasil gagal dimuat.')}
  }
  const [model,setModel]=useState(null), [item,setItem]=useState({src:sample}), [busy,setBusy]=useState(false)
  const [error,setError]=useState(''),[drag,setDrag]=useState(false)
  const [reference,setReference]=useState(null)
  function changeReference(f){
    if(f&&(!['image/jpeg','image/png'].includes(f.type)||f.size>10485760)){
      setError('Gunakan referensi JPG atau PNG hingga 10 MB.')
      return
    }
    setError('')
    setReference(f)
    if(selected==='ref101')setItem(old=>({...old,result:null}))
    update(old=>({...old,ref101:null}))
  }
  const refControl=<div className="reference">
    <b>ResNet101 FDA · Referensi BPN</b>
    <small>Opsional. Tanpa referensi mengikuti evaluasi asli. Dengan referensi, gaya warna disesuaikan sebelum prediksi (β = 0,01).</small>
    <label><UploadCloud/>{reference?'Ganti referensi':'Pilih referensi'}
      <input aria-label="Referensi BPN" disabled={busy} type="file" accept="image/jpeg,image/png" onChange={e=>{if(e.target.files[0])changeReference(e.target.files[0]);e.target.value=''}}/>
    </label>
    {reference&&<div className="bar"><small>{reference.name}</small><button disabled={busy} onClick={()=>changeReference(null)}>Lepas</button></div>}
  </div>
  const [selected,setSelected]=useState('resnet152')
  function changeModel(e){
    ++version.current
    setSelected(e.target.value)
    setItem(old=>({...old,result:null}))
    setError('')
  }
  const picker=useRef(), version=useRef(0)
  const {file,src,result}=item
  useEffect(()=>{fetch('/api/model').then(r=>r.json()).then(data=>{
    setModel(data)
    if(data.models.length&&!data.models.some(m=>m.id==='resnet152')){
      ++version.current
      setSelected(data.models[0].id)
      setItem({src:sample})
    }
  }).catch(()=>setModel(false));choose()},[])
  async function choose(f){
    if(busy)return
    const id=++version.current
    setError('')
    try{
      if(f){
        if(!['image/jpeg','image/png'].includes(f.type)||f.size>10485760)throw Error('Pilih JPG atau PNG hingga 10 MB.')
        const url=await new Promise((ok,fail)=>{
          const reader=new FileReader()
          reader.onload=()=>ok(reader.result)
          reader.onerror=fail
          reader.readAsDataURL(f)
        })
        const im=await decode(url)
        if(im.width*im.height>20000000)throw Error('Resolusi maksimal 20 megapiksel.')
        if(id===version.current){update({});setItem({src:url,file:f,w:im.width,h:im.height})}
      }else{
        const result=selected==='resnet152'?await prepare(sample,'/static/mask.png'):null
        if(id===version.current){update({});setItem({src:sample,result})}
      }
    }catch(e){if(id===version.current)setError(e instanceof DOMException?'Gambar gagal dibaca.':e.message)}
  }
  async function run(compare=false){
    ++version.current
    setBusy(true);setError('')
    if(compare)update({})
    try{
      const image=file||await (await fetch(sample)).blob()
      const available=keys.filter(k=>model?.models?.some(m=>m.id===k))
      for(const key of compare?available:[selected]){
        report(name(key)+(compare?' · '+(available.indexOf(key)+1)+'/'+available.length:''))
        const data=new FormData()
        data.append('image',image,file?.name||'contoh.png')
        data.append('model',key)
        if(key==='ref101'&&reference)data.append('reference',reference)
        const res=await fetch('/api/predict',{method:'POST',body:data})
        const json=await res.json().catch(()=>({}))
        if(!res.ok)throw Error(json.error||'Prediksi gagal. Periksa server API.')
        if(json.model!==key)throw Error('Model API tidak sesuai. Muat ulang halaman.')
        await refresh()
        const result=await prepare(src,json.mask,json.coverage)
        if(key===selected)setItem({...item,result})
        if(compare)update(old=>({...old,[key]:{...json,result}}))
      }
    }catch(e){setError(e instanceof TypeError?'API tidak dapat dihubungi.':e.message)}
    finally{setBusy(false);report('')}
  }
  return <>
    <header><nav><strong><ScanLine/>Vision Lab</strong>
      <div className="pages">
        {[['dashboard','Dashboard',LayoutDashboard],['segment','Segmentasi',ScanLine],['compare','Perbandingan',Columns2],['history','Riwayat',History]].map(([id,title,Icon])=>
          <button key={id} aria-pressed={page===id} onClick={()=>go(id)}><Icon/>{title}</button>)}
      </div>
      <label className="chooser"><span><Cpu/>Model segmentasi</span>
        <select value={selected} disabled={busy||!model?.models?.length} onChange={changeModel}>
          {(model?.models||[{id:'resnet152'}]).map(m=><option key={m.id} value={m.id}>{name(m.id)}</option>)}
        </select>
        <small>{variant(selected)}</small>
      </label>
      <span className="status"><i className={model?'online':''}/>{model?'API lokal aktif':model===null?'Menghubungkan…':'API tidak terhubung'}</span></nav></header>
    <main>
      {model?.models?.length<keys.length&&<p role="status">Bobot tersedia untuk {model.models.length} dari {keys.length} model. Lihat README untuk memasang bobot lokal.</p>}
      {databaseError&&<p role="alert">{databaseError}</p>}
      {busy&&<p role="status">Memproses {progress}…</p>}
      {page==='dashboard'&&<Dashboard rows={rows} selected={selected} count={model?.models?.length} go={go} view={view}/>}
      {page==='history'&&<>
        <div className="heading"><div><h1>Riwayat</h1><p>Gambar dan hasil prediksi tersimpan di perangkat ini.</p></div></div>
        <HistoryTable rows={rows} view={view} all/>
      </>}
      {page==='compare'&&<>
        <div className="heading"><div><h1>Perbandingan model</h1><p>Satu gambar diproses bergiliran oleh model yang tersedia. Cakupan menunjukkan luas piksel bangunan, bukan akurasi.</p></div></div>
        <section className="compareInput">
          <img src={src} alt="Citra masukan"/>
          <div><b>{file?.name||'Citra contoh'}</b><small>{item.w||512} × {item.h||512} px</small></div>
          <button disabled={busy} onClick={()=>picker.current.click()}><UploadCloud/>Pilih gambar</button>
          <button className="primary go" disabled={busy||!(model?.models?.length>=2)} onClick={()=>run(true)}><Columns2/>{busy?'Memproses…':'Bandingkan '+(model?.models?.length||0)+' model'}</button>
        </section>
        {error&&<p role="alert">{error}</p>}
        {refControl}
        <div className="comparisons">{keys.filter(k=>model?.models?.some(m=>m.id===k)).map(k=>{
          const r=results[k]
          return <section key={k}><h2>{name(k)}</h2><small>{variant(k)}</small>{k==='ref101'&&<small>{reference?'Ref. '+reference.name:'Tanpa referensi'}</small>}
            <button className="preview" disabled={!r} onClick={()=>view({...r,width:item.w||512,height:item.h||512,name:file?.name||'Citra contoh'})}>
              <img src={r?.result.overlay||src} alt={r?'Overlay '+name(k):'Citra asli'}/>
            </button>
            {r?<><div className="bar"><b>{fmt(r.coverage)}%</b><span>{fmt(r.seconds)} dtk</span></div>
              <small>Cakupan bangunan</small>
              <button onClick={()=>view({...r,width:item.w||512,height:item.h||512,name:file?.name||'Citra contoh'})}>Lihat detail <ArrowRight/></button></>:<small>{busy?'Menunggu hasil…':'Citra asli · belum diproses'}</small>}
          </section>
        })}</div>
      </>}
      <dialog ref={dialog} onClose={()=>setDetail(null)}>
        {detail&&<><div className="bar"><div><h2>{name(detail.r.model)} · {fmt(detail.r.coverage)}%</h2><small>{detail.r.reference&&"Ref. "+detail.r.reference+" · "}{detail.r.name} · {detail.r.width} × {detail.r.height} px · {fmt(detail.r.seconds)} dtk</small></div>
          <button onClick={()=>dialog.current.close()}>Tutup</button></div>
          <Viewer selected={detail.r.model} src={detail.src} result={detail.result} ratio={detail.r.width/detail.r.height}/></>}
      </dialog>
      <div hidden={page!=='segment'}>
      <div className="heading"><div><h1>Segmentasi bangunan</h1><p>Petakan area bangunan dari citra udara dengan U-Net.</p></div>
      <div className="model"><Cpu/>{model?.models?.find(m=>m.id===selected)?.label||'U-Net V3 · ResNet152'}</div></div>
      <div className="grid">
        <aside>
          <section><h2><Photo/>Citra masukan</h2>
            <input hidden ref={picker} type="file" accept="image/jpeg,image/png" onChange={e=>{if(e.target.files[0])choose(e.target.files[0]);e.target.value=''}}/>
            <button disabled={busy} className={'drop '+(drag?'hover':'')} onClick={()=>picker.current.click()} onDragOver={e=>{e.preventDefault();setDrag(true)}} onDragLeave={()=>setDrag(false)} onDrop={e=>{e.preventDefault();setDrag(false);if(e.dataTransfer.files.length)choose(e.dataTransfer.files[0])}}>
              <UploadCloud/><b>{file?'Ganti gambar':'Pilih atau seret gambar'}</b><small>JPG, PNG · Maks. 10 MB</small>
            </button>
            <div className="file"><img src={src} alt=""/><div><b>{file?.name||'Citra contoh'}</b><small>{file?'Citra unggahan':'img_grid001_tile002.png'}</small></div>
            {file&&<button disabled={busy} title="Gunakan citra contoh" onClick={()=>choose()}><RotateCcw/></button>}</div>
            {selected==='resnet152_baseline'&&<small className="reference">Decoder U-Net standar dengan skip connection. Tanpa FDA, Attention Gate, ASPP, Boundary Head, atau MixStyle.</small>}
            {selected==='ref101'&&refControl}
            {selected==='resnet50'&&<small className="reference">MSFA (Multi-Scale Feature Aggregation) menggabungkan fitur dari empat skala decoder sebelum menghasilkan mask bangunan.</small>}
            <button disabled={busy||!model?.models?.length} onClick={()=>run()} className="primary"><ScanLine/>{busy?'Memproses…':'Jalankan segmentasi'}<ArrowRight/></button>
            {!result&&!busy&&<small role="status">Jalankan segmentasi untuk melihat hasil model ini.</small>}
            {busy&&<small role="status">Gambar besar diproses per bagian. Ini bisa memakan waktu beberapa menit.</small>}
            {error&&<p role="alert">{error}</p>}
          </section>
          <section aria-live="polite"><h2>Cakupan bangunan</h2>
            <div className="number">{result?result.percent.toFixed(2).replace('.',',')+'%':'—'}</div>
            <div className="track"><div style={{width:(result?.percent||0)+'%'}}/></div>
            <div className="legend"><span><i/>Bangunan</span><span><i/>Latar</span></div>
            <div className="spec">{item.w||512} × {item.h||512} px <span>Ambang 0,50</span></div>
          </section>
        </aside>
        <Viewer selected={selected} ratio={(item.w||512)/(item.h||512)} key={src.slice(-60)+!!result} src={src} result={result} busy={busy}/>
      </div>
      </div>
      {['compare','segment'].includes(page)&&<small className="notice">Citra dan mask setiap prediksi disimpan di SQLite lokal pada perangkat ini.</small>}
    </main>
  </>
}
createRoot(document.getElementById('root')).render(<App/>)
