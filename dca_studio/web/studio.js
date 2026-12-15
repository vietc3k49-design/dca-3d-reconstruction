'use strict'
const $ = selector => document.querySelector(selector)
const all = selector => [...document.querySelectorAll(selector)]
const paths = {
  cube:'M12 2 21 7V17L12 22 3 17V7L12 2ZM3 7L12 12 21 7M12 12V22',
  folder:'M3 19V5Q3 4 4 4H10L12 7H20Q21 7 21 8V19Q21 20 20 20H4Q3 20 3 19ZM3 10H21',
  help:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M9 9a3 3 0 1 1 4.8 2.4Q12 12.5 12 14M12 17h.01',
  trash:'M3 6H21M9 6V3H15V6M6 6L7 21H17L18 6M10 10V17M14 10V17',
  plus:'M12 4V20M4 12H20',x:'M5 5 19 19M5 19 19 5',
  bulb:'M9 18H15M10 21H14M9 15C9 12 5.5 12 5.5 8.5a6.5 6.5 0 0 1 13 0C18.5 12 15 12 15 15Z',
  arrow:'M6 18 18 6M6 6H18V18',left:'M20 12H4M10 6 4 12 10 18',
  bolt:'M13 2 4 14H11L10 22 20 9H12Z',layers:'M2 7 12 2 22 7 12 12ZM2 12 12 17 22 12M2 17 12 22 22 17',
  shield:'M12 2 21 5C21 16 19 18 12 22 5 18 3 16 3 5ZM8 12 11 15 16 9',
  download:'M12 2V16M6 10 12 16 18 10M3 16V21H21V16'
}
function icon(name){
  const node = document.createElementNS('http://www.w3.org/2000/svg','svg')
  for(const [key,val] of Object.entries({class:'ico',viewBox:'0 0 24 24',fill:'none',stroke:'currentColor','stroke-linejoin':'round','stroke-linecap':'round','stroke-width':1.8,'aria-hidden':true}))node.setAttribute(key,val)
  const path = document.createElementNS(node.namespaceURI,'path')
  path.setAttribute('d',paths[name])
  node.append(path)
  return node
}
all('[data-icon]').forEach(i=>i.replaceWith(icon(i.dataset.icon)))
let files = [], pending = false, poll, submitted, current, routeToken = 0
const statusNames = {running:'Đang dựng mô hình',cancelled:'Đã dừng',done:'Đã hoàn tất',failed:'Dựng chưa thành công'}
const api = '/api/jobs'
const preset = j => j.quality === 'quick' ? 'Nhanh' : 'Tiêu chuẩn'
const artifact = (j,file) => api + '/' + j.id + '/files/' + file
const create = tag => document.createElement(tag)
function notice(text=''){
  $('#notice').textContent = text
  $('#notice').hidden = !text
  if(text) $('#notice').scrollIntoView({block:'nearest'})
}
async function request(url, body){
  const r = await fetch(url,body ? {method:'POST',headers:{'X-DCA-Studio':'1'},body} : {})
    .catch(()=>{throw Error('Mất kết nối. Hãy mở lại DCA Studio trên máy này.')})
  if(!r.ok)throw Object.assign(Error((await r.json().catch(()=>({}))).error || 'Chưa thực hiện được yêu cầu. Hãy thử lại.'),{status:r.status})
  return r.json()
}
const background = () => $('input[name=background]:checked').value
let point = null
const clamp = n=>Math.max(0,Math.min(1,n))
function backgroundUI(){
  const mode=background(), img=$('#firstPhoto'), url=files[0]?.url
  if(img.getAttribute('src')!==(url || null)){
    point=null
    if(url)img.src=url
    else img.removeAttribute('src')
  }
  $('#pickPoint').hidden = mode!=='point' || !url
  $('#pin').hidden = !point
  if(point){
    $('#pin').style.left=100*point[0]+'%'
    $('#pin').style.top=100*point[1]+'%'
  }
  $('#bgHint').textContent = {
    auto:'Dùng AI để tìm và tách vật thể nổi bật.',
    gpu:'Tách nhanh trên GPU NVIDIA cho vật ở giữa ảnh. Nếu GPU hoặc góc chụp không phù hợp, Studio chuyển sang Tự động.',
    template:'Không AI. Dùng lại hình dáng và độ sáng từ ảnh đầu đã ghép. Hợp với vật ở giữa, ít đổi hình dáng khi xoay.',
    fast:'Tách nhanh theo màu và góc chụp. Giữ vật ở giữa mỗi ảnh, chọn nền tương phản.',
    keep:'Giữ toàn bộ khung cảnh, phù hợp với phòng hoặc phong cảnh.',
    point:!url?'Thêm ảnh để chọn vật cần giữ.':point?'Đã chọn vật trên ảnh đầu tiên. Chạm lại để đổi điểm.':'Chạm vào giữa vật cần giữ trên ảnh đầu tiên.'
  }[mode]
  busy()
}
$('#background').onchange=backgroundUI
$('#pickPoint').onclick=e=>{
  const rect=$('#firstPhoto').getBoundingClientRect()
  if(!$('#firstPhoto').naturalWidth || !rect.width || !rect.height)return
  point=e.detail===0 ? point || [.5,.5] : [clamp((e.clientX-rect.left)/rect.width),clamp((e.clientY-rect.top)/rect.height)]
  backgroundUI()
}
$('#pickPoint').onkeydown=e=>{
  const delta={ArrowUp:[0,-1],ArrowDown:[0,1],ArrowLeft:[-1,0],ArrowRight:[1,0]}[e.key]
  if(!delta)return
  e.preventDefault()
  point=(point || [.5,.5]).map((v,i)=>clamp(v+delta[i]*.01))
  backgroundUI()
}
function selection(){
  const n = files.length
  $('#empty').hidden = n>0
  $('#filled').hidden = $('#clear').hidden = !n
  $('#count').textContent = n+' / 50'
  $('#weight').textContent = (files.reduce((s,x)=>s+x.file.size,0)/1048576).toLocaleString('vi-VN',{maximumFractionDigits:1})+' MB'
  $('#tip').textContent = n>0 && n<12 ? 'Ít góc chụp có thể khiến mô hình thiếu chi tiết.' : 'Nên dùng 12–36 ảnh rõ nét, có vùng chồng lấp.'
  $('#grid').replaceChildren(...files.map((item,i)=>{
    const fig = create('figure'), image = create('img'), button = create('button')
    image.src = item.url
    image.loading = 'lazy'
    image.alt = item.file.name
    fig.title = (i+1)+'. '+item.file.name
    button.type = 'button'
    button.append(icon('x'))
    button.setAttribute('aria-label','Bỏ ảnh '+fig.title)
    button.onclick=()=>{
      URL.revokeObjectURL(item.url)
      files.splice(i,1)
      notice()
      selection()
      const buttons = all('#grid button')
      ;(buttons[Math.min(i,buttons.length-1)] || $('#empty button')).focus()
    }
    fig.append(image,button)
    return fig
  }))
  backgroundUI()
}
function busy(){
  const needsPoint=background()==='point' && !point
  $('#start').disabled = pending || files.length<2 || needsPoint
  $('#setup').inert = pending
  $('#filled [data-pick]').disabled = files.length>=50
  $('#hint').textContent = pending?'Đang kiểm tra và chuẩn bị ảnh…':files.length<2?'Chọn ít nhất 2 ảnh để bắt đầu':needsPoint?'Hãy chọn vật trên ảnh đầu tiên':'Sẵn sàng dựng từ '+files.length+' ảnh'
}
function clearFiles(){
  files.forEach(f=>URL.revokeObjectURL(f.url))
  files=[]
  notice()
  selection()
}
function add(items){
  if(pending)return
  const arr = [...items]
  if(files.length+arr.length>50)return notice(files.length===50?'Đã đủ 50 ảnh. Bỏ bớt ảnh trước khi thêm ảnh mới.':'Tối đa 50 ảnh. Lượt này bạn có thể thêm '+(50-files.length)+' ảnh.')
  const seen = new Set(files.map(x=>x.key)), additions=[]
  for(const f of arr){
    if(!/^image\/(jpeg|png|webp)$/i.test(f.type) && !/\.(jpe?g|png|webp)$/i.test(f.name))
      return notice('Vui lòng chọn ảnh JPG, PNG hoặc WebP. Không thể đọc '+f.name+'.')
    if(f.size>25*1024*1024 || !f.size)return notice('Tệp '+f.name+' rỗng hoặc vượt quá 25 MB.')
    const key=[f.name,f.size,f.lastModified].join('/')
    if(seen.has(key))return notice('Bạn đã chọn trùng tệp '+f.name+'. Hãy chọn các góc chụp khác nhau.')
    seen.add(key)
    additions.push({key,file:f})
  }
  files.push(...additions.map(x=>({...x,url:URL.createObjectURL(x.file)})))
  notice()
  selection()
}
$('#clear').onclick = clearFiles
$('#photos').onchange = e=>{add(e.target.files);e.target.value=''}
$('#empty').onclick = ()=>$('#photos').click()
$('#filled [data-pick]').onclick = ()=>$('#photos').click()
for(const type of ['dragover','drop'])window.addEventListener(type,e=>e.preventDefault())
$('#drop').ondragover = e=>{e.preventDefault();$('#drop').classList.add('drag')}
$('#drop').ondragleave = e=>{if(!$('#drop').contains(e.relatedTarget))$('#drop').classList.remove('drag')}
$('#drop').ondrop = e=>{
  e.preventDefault()
  $('#drop').classList.remove('drag')
  add(e.dataTransfer.files)
}
$('#setup').onsubmit = async e=>{
  e.preventDefault()
  if(pending || files.length<2 || (background()==='point' && !point))return
  pending=true
  busy()
  notice()
  const form = new FormData()
  form.append('name',$('#name').value.trim())
  form.append('quality',$('input[name=quality]:checked').value)
  form.append('background',background())
  if(background()==='point')form.append('point',JSON.stringify(point))
  for(const {file} of files)form.append('photos',file)
  // Local validation can take several seconds on large batches.
  const preparing = setInterval(async()=>{
    try{
      const [row]=await request(api)
      if(pending && row?.status==='running' && row.percent<=10 && row.count===files.length)
        $('#hint').textContent=row.message+'…'
    }catch{} // The form request below reports network errors.
  },1000)
  try{
    const job = await request(api,form)
    submitted = {id:job.id,files:files.slice(),name:$('#name').value,quality:job.quality,mode:background(),point}
    location.hash='job/'+job.id
  }catch(err){notice(err.message)}
  finally{clearInterval(preparing);pending=false;busy()}
}
all('[data-help]').forEach(button=>button.onclick=async()=>{
  try{
    if(!$('#article').childElementCount){
      const r=await fetch('/web/help.html')
      if(!r.ok)throw Error()
      $('#article').innerHTML=await r.text()
    }
    $('#help').showModal()
  }catch{notice('Chưa mở được hướng dẫn. Hãy kiểm tra DCA Studio đang chạy.')}
})
$('#closeHelp').onclick=()=>$('#help').close()
$('#stop').onclick=()=>$('#confirm').showModal()
$('#keep').onclick=()=>$('#confirm').close()
$('#cancel').onclick=async()=>{
  $('#confirm').close()
  $('#stop').disabled=true
  try{await request(api+'/'+current+'/cancel',new FormData())}
  catch(err){notice(err.message);$('#stop').disabled=false}
}
function renderJob(j){
  const done = j.status==='done', running = j.status==='running'
  $('#title').textContent = j.name
  const elapsed = Math.max(0,Math.floor((j.ended||Date.now()/1000)-j.started))
  const time = Math.floor(elapsed/60)+' phút '+elapsed%60+' giây'
  const matched = j.registered?'Ghép được '+j.registered+'/'+j.count+' ảnh':j.count+' ảnh'
  $('#info').textContent = matched+' · '+preset(j)+(done?' · '+time:'')
  $('#working').hidden = done
  $('#ready').hidden = !done
  $('#other').hidden = running
  if(done){
    $('#maskCount').hidden = !Number.isInteger(j.masked) || !Number.isInteger(j.mask_total)
    $('#maskCount').textContent = $('#maskCount').hidden ? '' : 'Đã tách nền '+j.masked+'/'+j.mask_total+' ảnh'
    if(j.background==='template' && Number.isFinite(j.mask_compute_ms)){
      const avg = Number.isFinite(j.mask_next_ms) ? ' · Các ảnh sau trung bình '+j.mask_next_ms+' ms/ảnh' : ''
      $('#maskCount').textContent += ' · Tính mặt nạ thu nhỏ '+j.mask_compute_ms+' ms (chưa tính đọc/ghi)'+avg
    }
    if(j.segmentation==='gpu288'){
      $('#maskCount').textContent += ' · AI GPU 288 · Tính mặt nạ '+j.mask_compute_ms+' ms ('+j.mask_average_ms+' ms/ảnh theo lô) · Cả bước '+j.segmentation_seconds+' giây'
    }else if(j.gpu_fallback){
      $('#maskCount').textContent += ' · Đã chuyển từ AI GPU 288 sang Tự động'
    }
    $('#masks').hidden = !(j.masked>0)
    if(j.masked>0)$('#masks a').href=$('#masks img').src=artifact(j,'masks.jpg')
    else{
      $('#masks a').removeAttribute('href')
      $('#masks img').removeAttribute('src')
    }
    const skipped = j.count-j.registered
    $('#partial').hidden=!skipped
    $('#partial').textContent=skipped+' ảnh chưa ghép được. Để phủ kín hơn, hãy bổ sung góc chụp trung gian khi dựng lại.'
    if(submitted?.id===j.id){
      if(submitted.files.length===files.length && files.every((f,i)=>submitted.files[i]===f) &&
         submitted.name===$('#name').value && submitted.quality===$('input[name=quality]:checked').value &&
         submitted.mode===background() && submitted.point===point){
        $('#setup').reset()
        clearFiles()
      }
      submitted=null
    }
    const frame = create('iframe')
    frame.title = 'Mô hình 3D · '+j.name
    frame.src = artifact(j,'viewer.html')
    $('#viewport').replaceChildren(frame)
    all('[data-download]').forEach(a=>{
      a.href=artifact(j,a.dataset.download)+'?download=1'
      a.download=a.dataset.download
    })
  }else{
    if(j.percent>=10)$('#cover').style.backgroundImage='url("'+artifact(j,'cover.jpg')+'")'
    $('#status').textContent=statusNames[j.status]
    $('#time').textContent=time
    $('#message').textContent=j.message
    $('#log').href=artifact(j,'run.log')
    $('#track').hidden=$('#stop').hidden=!running
    $('#retry').hidden=running
    $('progress').value=j.percent
    $('#pct').textContent=j.percent+'%'
    all('#steps li').forEach((li,i)=>li.classList.toggle('current',j.percent>=[0,12,51,94][i] && j.percent<[12,51,94,100][i]))
  }
  if(!running)$('#confirm').close()
}
function renderHistory(rows){
  const list=$('#list')
  list.replaceChildren()
  if(!rows.length){
    const p=create('p')
    p.className='panel'
    p.textContent='Chưa có dự án. Chọn “Dựng mô hình” để bắt đầu từ bộ ảnh của bạn.'
    list.append(p)
  }
  for(const j of rows){
    const link=create('a'), img=create('img'), content=create('div'), name=create('b'), status=create('small')
    link.className='card'
    link.href='#job/'+j.id
    img.loading='lazy'
    img.alt=''
    if(j.percent>=10)img.src=artifact(j,'cover.jpg')
    name.textContent=j.name
    status.textContent=statusNames[j.status]+(j.status==='running'?' · '+j.percent+'%':'')
    content.append(name,status,j.count+' ảnh · '+preset(j)+' · '+new Date(j.started*1000).toLocaleDateString('vi-VN'))
    link.append(img,content)
    list.append(link)
  }
}
async function route(){
  const version=++routeToken
  clearTimeout(poll)
  notice()
  $('#confirm').close()
  $('#viewport').replaceChildren()
  $('#cover').style.backgroundImage=''
  $('#stop').disabled=false
  const match=location.hash.match(/^#job\/([a-f0-9]{32})$/)
  current=match?.[1]
  const page=current?'job':location.hash==='#projects'?'projects':'create'
  for(const section of ['job','projects','create'])$('#'+section).hidden=section!==page || page==='job'
  $('#navNew').toggleAttribute('aria-current',page==='create')
  $('#navProjects').toggleAttribute('aria-current',page!=='create')
  window.scrollTo(0,0)
  if(page==='create')return
  async function update(){
    try{
      const data=await request(current?api+'/'+current:api)
      if(version!==routeToken)return
      notice()
      if(current){
        renderJob(data)
        $('#job').hidden=false
        if(data.status==='running')poll=setTimeout(update,1100)
      }else{
        renderHistory(data)
        if(data.some(j=>j.status==='running'))poll=setTimeout(update,3200)
      }
    }catch(err){
      if(version!==routeToken)return
      notice(err.message)
      if(!(err.status>=400 && err.status<500 && err.status!==408 && err.status!==429))poll=setTimeout(update,4000)
    }
  }
  await update()
}
$('#other').onclick=()=>{$('#setup').reset();clearFiles()}
window.addEventListener('hashchange',route)
selection()
route()
// Older processes serve the newest static files but reject the new form fields.
if(location.port==='8765'){
  fetch('/',{cache:'no-store'}).then(r=>{
    if(r.ok && !r.headers.has('X-DCA-Background')){
      $('#upgrade').hidden=false
      $('#setup').hidden=true
    }
  }).catch(()=>{})
}
