import React,{useState} from 'react'
import {ArrowRight,Layers,Timer,ScanLine,Cpu,ChartColumn,History} from 'lucide-react'
import metrics from './metrics.json'

export const keys=Object.keys(metrics)
export const name=k=>({resnet152_baseline:'ResNet152 Baseline',resnet152_fda_adaptif:'ResNet152 FDA Adaptif',resnet152:'ResNet152 FDA',resnet152_no_fda:'ResNet152 No FDA',resnet101_grid:'ResNet101 Grid',plain50:'ResNet50',ref101:'ResNet101 FDA',resnet50:'ResNet50 + MSFA'})[k]||k.replace('resnet','ResNet')
export const fmt=n=>n.toLocaleString('id-ID',{maximumFractionDigits:2})
const avg=a=>a.length?a.reduce((n,r)=>n+r.seconds,0)/a.length:null
const scores={IoU_building:'IoU',F1_building:'Dice / F1',Precision_building:'Precision',Recall_building:'Recall',Pixel_Accuracy:'Akurasi piksel',seconds:'Waktu proses'}
const date=r=>new Date(r.created.replace(' ','T')+'Z').toLocaleString('id-ID',{dateStyle:'medium',timeStyle:'short'})

export function HistoryTable({rows,view,all,more}){
  const [q,search]=useState(''),[key,filter]=useState(''),[limit,setLimit]=useState(15)
  const found=rows.filter(r=>(!key||key===r.model)&&r.name.toLowerCase().includes(q.toLowerCase()))
  return <section className="history">
    <div className="bar"><h2><History/>{all?'Semua prediksi':'Prediksi terbaru'}</h2>
      {!all&&<button onClick={more}>Lihat semua <ArrowRight/></button>}</div>
    {all&&<div className="filters"><input type="search" aria-label="Cari gambar" placeholder="Cari nama gambar…" value={q} onChange={e=>search(e.target.value)}/>
      <select aria-label="Filter model" value={key} onChange={e=>filter(e.target.value)}><option value="">Semua model</option>{keys.map(k=><option key={k} value={k}>{name(k)}</option>)}</select></div>}
    {!found.length?<p>{rows.length?'Tidak ada hasil yang cocok.':'Belum ada prediksi tersimpan. Jalankan segmentasi untuk memulai.'}</p>:
      <div className="scroll"><table><thead><tr>{['Gambar','Model','Cakupan','Waktu proses','Aksi'].map(t=><th key={t}>{t}</th>)}</tr></thead>
        <tbody>{found.slice(0,all?limit:5).map(r=><tr key={r.id}>
          <td><div className="file"><img loading="lazy" src={url(r,'image')} alt=""/><div><b title={r.name}>{r.name}</b><small>{date(r)}</small></div></div></td>
          <td>{name(r.model)}{r.model==='ref101'&&<small>{r.reference?'Ref. '+r.reference:'Tanpa referensi'}</small>}</td><td>{fmt(r.coverage)}%</td><td>{fmt(r.seconds)} dtk</td><td><button onClick={()=>view(r)}>Detail</button></td>
        </tr>)}</tbody></table></div>}
    {all&&found.length>limit&&<button onClick={()=>setLimit(limit+15)}>Tampilkan lagi</button>}
  </section>
}
export const url=(r,type)=>'/api/history/'+r.id+'/'+type
function Chart({rows}){
  const [key,set]=useState('IoU_building')
  const time=key==='seconds'
  const values=keys.map(k=>time?avg(rows.filter(r=>r.model===k)):100*metrics[k][key])
  const max=time?Math.max(...values,1):100
  return <section className="chart">
    <div className="bar"><h2><ChartColumn/>Performa model</h2>
      <select aria-label="Metrik" value={key} onChange={e=>set(e.target.value)}>{Object.entries(scores).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select></div>
    <p>{time?'Rata-rata dari riwayat lokal':'Evaluasi BPN Test · '+scores[key]}</p>
    {keys.map((k,i)=><div className="score" key={k}>
      <div className="bar"><span>{name(k)}</span><b>{values[i]==null?'Belum diuji':fmt(values[i])+(time?' dtk':'%')}</b></div>
      <div className="track"><div style={{width:(values[i]||0)/max*100+'%'}}/></div>
    </div>)}
    <small>{time?'Durasi mencakup pemrosesan citra per bagian, tanpa pemuatan model. Ukuran gambar dapat berbeda.':'ResNet101 Grid memakai pembagian data uji berbeda, sehingga skor tidak bisa dibandingkan langsung. Skor BPN memakai checkpoint best tanpa referensi saat inferensi. Aplikasi memakai checkpoint final untuk ResNet50 + MSFA, sehingga skornya hanya sebagai referensi.'}</small>
  </section>
}

export default function Dashboard({rows,selected,go,view,count}){
  const last=rows[0]
  return <>
    <div className="heading"><div><h1>Dashboard</h1><p>Ringkasan prediksi lokal dan evaluasi model.</p></div>
      <button className="primary go" onClick={()=>go('compare')}>Bandingkan model<ArrowRight/></button></div>
    <div className="stats">
      {[[ScanLine,'Total prediksi',rows.length],[Cpu,'Model aktif',name(selected)],[Timer,'Rata-rata proses',rows.length?fmt(avg(rows))+' dtk':'—'],[Layers,'Model tersedia',count??'—']].map(([Icon,label,value])=>
        <section key={label}><Icon/><span>{label}</span><b>{value}</b></section>)}
    </div>
    <div className="summary">
      <Chart rows={rows}/>
      <section className="recent"><h2>Hasil terakhir</h2>
        {last?<><div className="last"><button onClick={()=>view(last)}><img src={url(last,'image')} alt="Lihat hasil terakhir"/></button>
          <div className="ring" style={{'--p':last.coverage+'%'}}><b>{fmt(last.coverage)}%</b></div></div>
          <div className="legend"><span><i/>Bangunan</span><span><i/>Latar {fmt(100-last.coverage)}%</span></div>
          <b>{name(last.model)}</b>{last.reference&&<small>Ref. {last.reference}</small>}<small>{last.width} × {last.height} px · {fmt(last.seconds)} dtk</small>
          <button onClick={()=>view(last)}>Lihat overlay <ArrowRight/></button></>:<div className="empty"><ScanLine/><b>Belum ada hasil</b><button onClick={()=>go('segment')}>Mulai segmentasi <ArrowRight/></button></div>}
      </section>
    </div>
    <HistoryTable rows={rows} view={view} more={()=>go('history')}/>
  </>
}
