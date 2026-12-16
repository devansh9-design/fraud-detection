const $ = (id) => document.getElementById(id)
const euro = (n) => n.toLocaleString('en-IE', { style: 'currency', currency: 'EUR' })
const pct = (n) => (100 * n).toFixed(2) + '%'
const track = (p, high = false) =>
  `<span class="track"><i class="${high ? 'high' : ''}" style="width:${100 * p}%"></i></span>`
const badge = (r) =>
  `<span class="pill ${r.decision}">${r.decision === 'review' ? 'Review' : 'Approve'}</span>`
let batch,
  filter = 'all',
  page = 0,
  selected,
  historyData = [],
  comparison = -1
const pageSize = 8
async function request(path, options) {
  const response = await fetch(path, options)
  if (!response.ok) {
    const msg = await response.json().catch(() => ({}))
    throw Error(typeof msg.detail === 'string' ? msg.detail : 'Could not complete request. Please retry.')
  }
  return response
}
function error(id, message = '') {
  $(id).textContent = message
  $(id).hidden = !message
}
async function historyList() {
  try {
    const result = await (await request('/history')).json()
    historyData = result.batches
    $('saveLabel').hidden = !result.enabled
    $('historyNote').textContent = result.enabled
      ? 'Select a saved batch to compare scores. Up to ten batches from this browser are available for 30 days.'
      : 'History is off. Connect PostgreSQL to save score comparisons.'
  } catch {
    error('error', 'Saved history unavailable. You can still score files without saving.')
  }
}
async function load(file) {
  error('error')
  error('fileError')
  $('submit').disabled = $('sample').disabled = $('import').disabled = true
  $('submit').textContent = 'Scoring…'
  try {
    if (file?.size > 1000000) throw Error('Use a CSV of 1 MB or less.')
    const csv = file || (await (await request('/sample.csv')).blob())
    const save = Boolean(file && $('remember').checked)
    const result = await request('/batch?remember=' + save, {
      method: 'POST',
      headers: { 'Content-Type': 'text/csv' },
      body: csv,
    })
    batch = await result.json()
    $('source').textContent = file
      ? file.name + ' · ' + batch.rows.length + ' rows' + (save ? ' · Scores saved' : ' · Unsaved')
      : 'Sample batch · Fraud-enriched research data · Not representative of live traffic'
    $('version').textContent = 'LightGBM · ' + batch.model_version
    $('upload').close()
    $('uploadForm').reset()
    $('export').disabled = false
    const reviews = batch.rows.filter((r) => r.decision === 'review')
    const n = batch.rows.length,
      k = reviews.length
    $('metrics').innerHTML = [
      ['Transactions', n.toLocaleString(), 'Current batch', ''],
      ['For review', k, pct(k / n) + ' of batch', 'warn'],
      ['Approved', n - k, pct(1 - k / n) + ' of batch', 'ok'],
      ['Flagged amount', euro(reviews.reduce((s, r) => s + r.amount, 0)), 'Value sent for review', ''],
    ]
      .map(
        ([label, value, note, cls]) =>
          `<div class="card ${cls}">${label}<strong>${value}</strong><small>${note}</small></div>`,
      )
      .join('')
    filter = 'all'
    page = 0
    selected = null
    comparison = -1
    $('sort').value = 'risk'
    tab(false)
    render()
    await historyList()
    if (!$('monitor').hidden) monitor()
  } catch (e) {
    error($('upload').open ? 'fileError' : 'error', e.message)
  } finally {
    $('submit').disabled = $('sample').disabled = $('import').disabled = false
    $('submit').textContent = 'Score batch'
  }
}
function tab(m) {
  $('title').textContent = m ? 'Score monitoring' : 'Transaction review'
  $('queue').hidden = m || !batch
  $('monitor').hidden = !m || !batch
  $('queueTab').classList.toggle('active', !m)
  $('monitorTab').classList.toggle('active', m)
  if (m && batch) monitor()
}
function render() {
  const order = $('sort').value
  const rows = batch.rows
    .filter((r) => filter === 'all' || r.decision === filter)
    .sort((a, b) =>
      order === 'row'
        ? a.row - b.row
        : order === 'amount'
          ? b.amount - a.amount
          : b.probability - a.probability,
    )
  const start = page * pageSize,
    list = rows.slice(start, start + pageSize)
  if (!list.includes(selected)) selected = list[0]
  for (const b of $('filters').children) {
    b.classList.toggle('chosen', b.dataset.filter === filter)
    b.setAttribute('aria-pressed', b.dataset.filter === filter)
  }
  $('rows').innerHTML =
    list
      .map(
        (r) =>
          `<tr class="${selected === r ? 'selected' : ''}"><td><button aria-label="Inspect row ${r.row}">#${r.row}</button></td><td>${euro(r.amount)}</td><td>${track(r.probability, r.decision === 'review')}${pct(r.probability)}</td><td>${badge(r)}</td></tr>`,
      )
      .join('') || '<tr><td colspan="4">No transactions match this filter.</td></tr>'
  Array.from($('rows').children).forEach(
    (el, i) =>
      (el.onclick = () => {
        if (!list[i]) return
        selected = list[i]
        render()
        $('details').focus({ preventScroll: true })
        if (matchMedia('(max-width:920px)').matches) $('details').scrollIntoView()
      }),
  )
  $('prev').disabled = !page
  $('next').disabled = start + pageSize >= rows.length
  $('count').textContent = rows.length
    ? start + 1 + '–' + (start + list.length) + ' of ' + rows.length
    : '0 transactions'
  detail(selected)
}
function detail(r) {
  if (!r) {
    $('details').textContent = 'No row selected.'
    return
  }
  const max = Math.max(0.00001, ...r.reasons.map((x) => Math.abs(x.shap)))
  $('details').innerHTML = `<div class="row"><h2>Transaction #${r.row}</h2>${badge(r)}</div>
 <div class="risk"><small>Calibrated fraud probability</small><div class="row"><strong>${pct(r.probability)}</strong><span>${euro(r.amount)}</span></div>
 ${track(r.probability, r.decision === 'review').replace('</span>', '<b style="left:' + 100 * batch.threshold + '%"></b></span>')}
 <div class="row"><small>Review threshold ${pct(batch.threshold)}</small><small>100%</small></div></div>
 <h3>What drove this score?</h3>
 <div class="row"><small class="down">← Lowers risk</small><small class="up">Raises risk →</small></div>
 ${r.reasons.map((x) => `<div class="feature"><b>${x.feature}</b><div class="axis"><i style="${x.shap > 0 ? 'left:50%;background:#e68145' : 'right:50%;background:#119780'};width:${(50 * Math.abs(x.shap)) / max}%"></i></div><span>${x.shap > 0 ? '+' : ''}${x.shap.toFixed(3)}</span></div>`).join('')}
 <p>Top five SHAP contributions to the model’s log-odds before calibration. V1–V28 are anonymized inputs.</p>
 <h3>Estimated loss if approved</h3><strong>${euro(r.probability * r.amount)}</strong><p>Probability × transaction amount. The decision uses the fixed review threshold.</p>
 <button class="back">↑ Back to transactions</button>`
  $('details').querySelector('.back').onclick = () => $('queue').scrollIntoView()
}
function distribution(scores) {
  const bins = Array(10).fill(0)
  for (const p of scores) bins[Math.min(9, Math.floor(p * 10))]++
  return bins.map((n) => n / scores.length)
}
function monitor() {
  const ref = historyData[comparison],
    current = distribution(batch.rows.map((r) => r.probability)),
    prev = ref && distribution(ref.probabilities)
  $('plot').innerHTML = current
    .map(
      (value, i) =>
        `<div><div class="row"><small>${10 * i}–${10 * (i + 1)}%</small><small>${pct(value)}${prev ? ' · prior ' + pct(prev[i]) : ''}</small></div>${track(value)}</div>`,
    )
    .join('')
  $('drift').textContent = prev
    ? 'Score shift: ' +
      pct(current.reduce((s, v, i) => s + Math.abs(v - prev[i]), 0) / 2) +
      ' total variation across ten bins. Changes in sample mix can move this measure without a loss of accuracy.'
    : 'Choose a saved batch to measure how the score distribution changed.'
  $('history').replaceChildren()
  historyData.forEach((item, i) => {
    const button = document.createElement('button')
    button.textContent =
      new Date(item.created).toLocaleString() +
      ' · ' +
      item.probabilities.length +
      ' rows · ' +
      item.model_version
    button.setAttribute('aria-pressed', comparison === i)
    button.onclick = () => {
      comparison = i === comparison ? -1 : i
      monitor()
    }
    $('history').append(button)
  })
  $('clear').hidden = !historyData.length
}
$('clear').onclick = async () => {
  if (!confirm('Delete saved scores for this browser?')) return
  try {
    await request('/history', { method: 'DELETE' })
    historyData = []
    comparison = -1
    monitor()
  } catch (e) {
    error('error', e.message)
  }
}
$('export').onclick = () => {
  const rows = batch.rows.map((r) =>
    [r.row, r.amount, r.probability, r.decision, batch.threshold, ...r.reasons.map((x) => x.feature)].join(
      ',',
    ),
  )
  const link = document.createElement('a')
  link.href = URL.createObjectURL(
    new Blob(
      [
        'row,amount,probability,decision,threshold,reason_1,reason_2,reason_3,reason_4,reason_5\n' +
          rows.join('\n'),
      ],
      { type: 'text/csv' },
    ),
  )
  link.download = 'cardwatch-results.csv'
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}
$('filters').onclick = (e) => {
  if (e.target.dataset.filter) {
    filter = e.target.dataset.filter
    page = 0
    render()
  }
}
$('sort').onchange = () => {
  page = 0
  selected = null
  render()
}
$('prev').onclick = () => {
  page--
  render()
}
$('next').onclick = () => {
  page++
  render()
}
$('queueTab').onclick = () => tab(false)
$('monitorTab').onclick = () => tab(true)
$('import').onclick = () => {
  $('upload').showModal()
  error('fileError')
}
$('close').onclick = () => $('upload').close()
$('uploadForm').onsubmit = (e) => {
  e.preventDefault()
  load($('file').files[0])
}
$('sample').onclick = () => load()
load()
