/* iHIT 交互三视图 · 前端
 * 三个视图：① 速度 ② 位置（共享时间轴）③ 实景轨迹叠加 + 时间轴拖拽。
 * 全部用 Canvas 2D 绘制，无外部依赖。
 */
(function () {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const SANS = '-apple-system, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif';

  const COL = {
    head: '#d97706', eyeL: '#16a34a', eyeR: '#dc2626',
    sacc: '#facc15', mean: '#6b7280',
    grid: '#e5e7eb', spine: '#d1d5db', tick: '#4b5563', ink: '#1f2937', axis: '#9ca3af',
  };
  const CANAL_CN = {
    LL: '左水平半规管', RL: '右水平半规管', LA: '左前半规管',
    RA: '右前半规管', LP: '左后半规管', RP: '右后半规管',
  };

  // 画布直接按 **CSS 像素** 坐标绘制（文字/线宽/边距不随画布缩放变糊或变小），
  // 仅用 dpr 做高分屏放大；高度由宽度按比例推算并设上下限。
  const OV_AR = 760 / 980;                 // ③ 实景面板 高/宽（与原图 980×760 一致）
  const PLOT_H_FACTOR = 0.53;              // 折线面板 高/宽
  const PLOT_H_MIN = 232, PLOT_H_MAX = 336;
  const EYE_W = 480, EYE_H = 300;          // ④ 双眼稳定视图（与后端 patch 尺寸一致）
  const EYE_CACHE_MAX = 90;

  function emptyEye() {
    return {
      meta: null, cache: new Map(), loading: new Set(), bad: new Set(),
      last: null, ctx: null, blobTrack: null, blobLoading: false,
      arcTrack: null, arcLoading: false, arcInfo: null,
    };
  }

  const S = {
    jobId: null, res: null, summary: null, series: null, ov: null,
    n: 0, fps: 190, t: [], tMax: 0, xAxis: null, y1: null, y2: null,
    frame: 0, playing: false, playPos: 0, playLast: 0, speed: 0.1,
    showTraj: true, showLandmarks: true, showEyeMarks: true, showEyeSmooth: true, showEyeEnh: false, showEyeArc: false,
    eyes: null, eye: { l: emptyEye(), r: emptyEye() },
    modes: null, eyeModeKey: 'orbit', quality: null,
    cache: new Map(), loading: new Map(), lastImg: null, staticLayer: null,
    ctxV: null, ctxP: null, ctxOv: null, mapV: null, mapP: null,
    ovW: 0, ovH: 0,
    pollTimer: null,
    libClips: [], marks: {}, libFilter: 'all', libQuery: '', libActive: '',
    libPatient: 'all', libCanal: 'all', libShown: 0, libLastDir: null,
    sourcePath: null,
  };

  // ══════════════════════════════════════════════════════════════
  // 小工具
  // ══════════════════════════════════════════════════════════════
  function detectCanal(name) {
    const up = String(name || '').toUpperCase();
    for (const c of ['LL', 'RL', 'LA', 'RA', 'LP', 'RP']) {
      if (up.startsWith(c + '_') || up.startsWith(c + '-') || up.startsWith(c + ' ') ||
          up.startsWith(c + '.')) return c;
    }
    const m = up.match(/_(LL|RL|LA|RA|LP|RP)_/);
    return m ? m[1] : null;
  }

  function niceStep(raw) {
    if (!(raw > 0)) return 1;
    const exp = Math.floor(Math.log10(raw));
    const f = raw / Math.pow(10, exp);
    let nf;
    if (f <= 1) nf = 1; else if (f <= 2) nf = 2; else if (f <= 2.5) nf = 2.5;
    else if (f <= 5) nf = 5; else nf = 10;
    return nf * Math.pow(10, exp);
  }

  function decimalsForStep(step) {
    let d = 0;
    while (d < 4 && Math.abs(Math.round(step * Math.pow(10, d)) - step * Math.pow(10, d)) > 1e-6) d++;
    return d;
  }

  function makeYAxis(lo, hi, target) {
    target = target || 5;
    if (!isFinite(lo) || !isFinite(hi) || hi - lo < 1e-9) { lo = -1; hi = 1; }
    const pad = (hi - lo) * 0.075;
    lo -= pad; hi += pad;
    const step = niceStep((hi - lo) / target);
    const nlo = Math.floor(lo / step) * step;
    const nhi = Math.ceil(hi / step) * step;
    const ticks = [];
    for (let v = nlo; v <= nhi + step * 1e-6; v += step) ticks.push(+v.toFixed(10));
    return { lo: nlo, hi: nhi, step, ticks, dec: decimalsForStep(step) };
  }

  function yAxisOf(arrs) {
    let lo = Infinity, hi = -Infinity;
    for (const a of arrs) {
      if (!a) continue;
      for (let i = 0; i < a.length; i++) {
        const v = a[i];
        if (v != null && isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; }
      }
    }
    return makeYAxis(lo, hi, 5);
  }

  function bandOf(curve, sig) {
    const n = curve.length;
    const lo = new Array(n), hi = new Array(n);
    for (let i = 0; i < n; i++) {
      const c = curve[i], s = sig ? sig[i] : null;
      if (c == null || s == null || !isFinite(c) || !isFinite(s)) { lo[i] = null; hi[i] = null; }
      else { lo[i] = c - 1.96 * s; hi[i] = c + 1.96 * s; }
    }
    return { lo, hi };
  }

  function fmtNum(v, d) {
    if (v == null || !isFinite(v)) return '—';
    return Number(v).toFixed(d == null ? 1 : d);
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  function debounce(fn, ms) {
    let tm = null;
    return function () { clearTimeout(tm); tm = setTimeout(fn, ms); };
  }

  // ══════════════════════════════════════════════════════════════
  // 视图切换
  // ══════════════════════════════════════════════════════════════
  function showView(name) {
    for (const v of ['upload', 'processing', 'result']) {
      $('view-' + v).classList.toggle('hidden', v !== name);
    }
    $('btn-reset').classList.toggle('hidden', name === 'upload');
    syncMarkBadBtn();
  }

  // ★ 标记 / ⚠ 异常 标记（2026-12-28 加）：marks[path] = {star:0/1, bad:0/1}（兼容旧 true/false）
  function markOf(path) {
    const m = path ? S.marks[path] : null;
    if (!m) return { star: 0, bad: 0 };
    if (m === true) return { star: 1, bad: 0 };
    return { star: m.star ? 1 : 0, bad: m.bad ? 1 : 0 };
  }

  function syncMarkBadBtn() {
    const b = $('btn-mark-bad');
    if (!b) return;
    const onResult = !$('view-result').classList.contains('hidden');
    const p = S.sourcePath;
    const show = !!(onResult && p);
    b.classList.toggle('hidden', !show);
    if (!show) return;
    const m = markOf(p);
    b.classList.toggle('on', !!m.bad);
    b.textContent = m.bad ? '已标异常 ⚠' : '标记异常';
    b.title = m.bad ? '已标为异常数据（点击取消）' : '把当前片段标为异常数据（只做标记，不改数值）';
  }

  function updateLibRowMark(path) {
    const mk = markOf(path);
    for (const row of document.querySelectorAll('.sb-item')) {
      if (row.dataset.path !== path) continue;
      row.classList.toggle('is-bad', !!mk.bad);
      const st = row.querySelector('.sb-star');
      if (st) {
        st.classList.toggle('on', !!mk.star);
        st.textContent = mk.star ? '★' : '☆';
        st.title = mk.star ? '取消标记' : '标记该片段';
      }
      const bd = row.querySelector('.sb-bad');
      if (bd) {
        bd.classList.toggle('on', !!mk.bad);
        bd.title = mk.bad ? '取消异常标记' : '标记为异常（我认为不正常）';
      }
      const meta = row.querySelector('.sb-meta');
      if (meta) {
        let tag = meta.querySelector('.sb-bad-tag');
        if (mk.bad && !tag) {
          tag = document.createElement('span');
          tag.className = 'sb-bad-tag';
          tag.textContent = '异常';
          meta.appendChild(tag);
        } else if (!mk.bad && tag) {
          tag.remove();
        }
      }
    }
  }

  // ══════════════════════════════════════════════════════════════
  // 上传 / 任务轮询
  // ══════════════════════════════════════════════════════════════
  function showDzError(msg) {
    const el = $('dz-error');
    el.textContent = msg;
    el.classList.remove('hidden');
  }

  function resetProcUI(name) {
    const card = document.querySelector('.proc-card');
    card.classList.remove('is-error');
    $('proc-file').textContent = name || '';
    $('proc-bar').style.width = '0%';
    $('proc-pct').textContent = '0%';
    $('proc-stage').textContent = '上传中…';
    $('proc-detail').textContent = '';
    $('proc-note').classList.remove('hidden');
    $('proc-actions').classList.add('hidden');
  }

  function promptError(msg) {
    const card = document.querySelector('.proc-card');
    card.classList.remove('is-error');
    $('proc-stage').textContent = '无法分析';
    $('proc-detail').textContent = msg;
    $('proc-actions').classList.remove('hidden');
    $('proc-actions').querySelector('button').textContent = '返回重新选择';
  }

  function procError(msg) {
    const card = document.querySelector('.proc-card');
    card.classList.add('is-error');
    $('proc-bar').style.width = '100%';
    $('proc-pct').textContent = '失败';
    $('proc-stage').textContent = '处理失败';
    $('proc-detail').textContent = msg || '未知错误';
    $('proc-note').classList.add('hidden');
    $('proc-actions').classList.remove('hidden');
  }

  async function handleFile(file) {
    if (!file) return;
    $('dz-error').classList.add('hidden');
    const name = file.name || 'clip.mp4';
    const extIdx = name.lastIndexOf('.');
    const ext = extIdx >= 0 ? name.slice(extIdx).toLowerCase() : '';
    if (!['.mp4', '.avi', '.mkv', '.mov'].includes(ext)) {
      showDzError('不支持的格式「' + (ext || '无扩展名') + '」。请投入 .mp4 / .avi / .mkv / .mov 视频片段。');
      return;
    }
    if (file.size === 0) { showDzError('文件为空，请重新选择。'); return; }
    const sel = $('canal-select').value;
    let canalParam = 'auto';
    if (sel !== 'auto') {
      canalParam = sel;
    } else if (!detectCanal(name)) {
      showDzError('无法从文件名识别半规管方向（文件名应以 LL_ / RL_ / LA_ / RA_ / LP_ / RP_ 开头）。请在上方手动选择方向后重新投入。');
      $('canal-select').focus();
      return;
    }
    if (S.playing) stopPlay();
    showView('processing');
    resetProcUI(name);
    const method = ($('method-select') && $('method-select').value) || 'locotrack';
    const preproc = ($('preproc-select') && $('preproc-select').value) || 'none';
    let resp, data;
    try {
      resp = await fetch('/api/analyze?name=' + encodeURIComponent(name) +
        '&canal=' + canalParam + '&method=' + encodeURIComponent(method) +
        '&preproc=' + encodeURIComponent(preproc), {
        method: 'POST', body: file, headers: { 'Content-Type': 'application/octet-stream' },
      });
      data = await resp.json().catch(() => ({ error: '服务器响应异常' }));
    } catch (err) {
      procError('上传失败：' + (err && err.message ? err.message : err));
      return;
    }
    if (!resp.ok) { procError(data.error || ('上传失败 HTTP ' + resp.status)); return; }
    attachJob(data.job_id, true);
  }

  function attachJob(jobId, updateUrl) {
    S.jobId = jobId;
    if (updateUrl) history.replaceState(null, '', location.pathname + '?job=' + jobId);
    if (S.pollTimer) { clearTimeout(S.pollTimer); S.pollTimer = null; }
    const tick = async () => {
      let j;
      try {
        const r = await fetch('/api/job/' + jobId);
        if (!r.ok) throw new Error('HTTP ' + r.status);
        j = await r.json();
      } catch (err) {
        procError('无法连接本地服务：' + err.message);
        return;
      }
      if (j.id !== S.jobId) return;
      S.sourcePath = j.source_path || null;
      if (j.status === 'done') {
        await loadResult(jobId);
        return;
      }
      if (j.status === 'error') {
        showView('processing');
        resetProcUI(j.display_name || '');
        procError(j.error || '处理失败');
        return;
      }
      if ($('view-processing').classList.contains('hidden')) {
        showView('processing');
        resetProcUI(j.display_name || '');
      }
      const frac = Math.max(0, Math.min(1, j.frac || 0));
      $('proc-bar').style.width = (frac * 100).toFixed(1) + '%';
      $('proc-pct').textContent = Math.round(frac * 100) + '%';
      $('proc-stage').textContent = j.stage || '处理中…';
      $('proc-detail').textContent = j.detail || '';
      S.pollTimer = setTimeout(tick, j.status === 'running' ? 320 : 600);
    };
    tick();
  }

  async function loadResult(jobId) {
    let res;
    try {
      const r = await fetch('/api/job/' + jobId + '/result');
      if (!r.ok) throw new Error('HTTP ' + r.status);
      res = await r.json();
    } catch (err) {
      procError('读取结果失败：' + err.message);
      return;
    }
    if (S.jobId !== jobId) return;
    initResult(res);
  }

  // ══════════════════════════════════════════════════════════════
  // 结果初始化
  // ══════════════════════════════════════════════════════════════
  function prepareSeries(sr) {
    sr.vhBand = bandOf(sr.vh_curve, sr.vh_sig);
    sr.thBand = bandOf(sr.th_plot, sr.th_sig);
    for (const sd of ['l', 'r']) {
      sr.eye[sd].velBand = bandOf(sr.eye[sd].vel, sr.eye[sd].vel_sig);
      sr.eye[sd].posBand = bandOf(sr.eye[sd].pos, sr.eye[sd].pos_sig);
    }
    const tMax = sr.t_ms[sr.t_ms.length - 1];
    const xstep = niceStep(tMax / 6);
    const xticks = [];
    for (let v = 0; v <= tMax + xstep * 1e-6; v += xstep) {
      xticks.push(+v.toFixed(6));
      if (xticks.length > 24) break;
    }
    S.xAxis = { lo: 0, hi: tMax, step: xstep, ticks: xticks };

    S.y1 = yAxisOf([
      sr.vhBand.lo, sr.vhBand.hi, sr.vh_curve,
      sr.eye.l.velBand.lo, sr.eye.l.velBand.hi, sr.eye.l.vel,
      sr.eye.r.velBand.lo, sr.eye.r.velBand.hi, sr.eye.r.vel,
      sr.mean_vel, [0],
    ]);
    S.y2 = yAxisOf([
      sr.thBand.lo, sr.thBand.hi, sr.th_plot,
      sr.eye.l.posBand.lo, sr.eye.l.posBand.hi, sr.eye.l.pos,
      sr.eye.r.posBand.lo, sr.eye.r.posBand.hi, sr.eye.r.pos,
      sr.mean_pos, [0],
    ]);
  }

  // 双眼眼位一致性：两眼曲线反向（corr<0）提示单眼/低信噪比，数据低可信（例 p17_7: -0.79）
  function eyePairCorr(series) {
    try {
      const L = (series.eye.l || {}).pos || [], R = (series.eye.r || {}).pos || [];
      const n = Math.min(L.length, R.length);
      const a = [], b = [];
      for (let i = 0; i < n; i++) {
        const x = L[i], y = R[i];
        if (Number.isFinite(x) && Number.isFinite(y)) { a.push(x); b.push(y); }
      }
      if (a.length < 10) return null;
      let ma = 0, mb = 0;
      for (let i = 0; i < a.length; i++) { ma += a[i]; mb += b[i]; }
      ma /= a.length; mb /= b.length;
      let sab = 0, saa = 0, sbb = 0;
      for (let i = 0; i < a.length; i++) {
        const da = a[i] - ma, db = b[i] - mb;
        sab += da * db; saa += da * da; sbb += db * db;
      }
      return (saa > 0 && sbb > 0) ? sab / Math.sqrt(saa * sbb) : null;
    } catch (e) { return null; }
  }

  // 双眼共轭性闸门（后端 summary.low_conf / rev_eyes / lr_corr；旧缓存无字段时前端回退计算）
  function lowConfInfo(summary, series) {
    const sm = summary || {};
    let lr = (typeof sm.lr_corr === 'number') ? sm.lr_corr : null;
    if (lr == null && series) lr = eyePairCorr(series);
    const rev = Array.isArray(sm.rev_eyes) ? sm.rev_eyes.slice() : [];
    if (!rev.length && typeof sm.eye_r_l === 'number' && typeof sm.eye_r_r === 'number') {
      if (sm.eye_r_l < -0.5) rev.push('l');
      if (sm.eye_r_r < -0.5) rev.push('r');
    }
    const bad = (typeof sm.low_conf === 'boolean') ? sm.low_conf : ((lr != null && lr < 0) || rev.length > 0);
    return { bad, rev, lr };
  }

  function resSubText(summary, series) {
    const base = (summary && summary.headline && summary.headline.sub) || '';
    if (base.indexOf('低可信') >= 0) return base;
    const lo = lowConfInfo(summary, series);
    if (lo.bad) {
      const t = (lo.lr != null) ? '（r_lr=' + lo.lr.toFixed(2) + '）' : '';
      return base + '  ·  ⚠ 双眼眼位反向' + t + ' → 必有一眼参考系/跟踪不可靠，本段眼位与增益低可信';
    }
    return base;
  }

  function initResult(res) {
    if (S.playing) stopPlay();
    S.res = res;
    S.summary = res.summary;
    S.series = res.series;
    S.modes = res.eye_modes || null;
    S.eyeModeKey = 'orbit';
    S.quality = res.quality || null;
    S.ov = res.overlay;
    S.n = res.n_frames;
    S.fps = res.fps || 190;
    S.t = res.series.t_ms;
    S.tMax = S.t[S.n - 1];
    S.cache.clear();
    S.loading.clear();
    S.lastImg = null;
    S.staticLayer = null;
    prepareSeries(S.series);

    $('res-clip').textContent = res.clip;
    $('res-canal').textContent = res.canal_cn || CANAL_CN[res.canal] || res.canal;
    syncMarkBadBtn();
    $('res-method').textContent = '[' + res.method
      + ((res.preproc && res.preproc !== 'none') ? ' · 预处理:' + res.preproc : '')
      + ((res.track_smooth && res.track_smooth !== 'off') ? ' · 平滑:' + res.track_smooth : '')
      + ']';
    $('res-sub').textContent = resSubText(res.summary, res.series);
    buildLegend(res.summary.legend);
    setupEyeModeSelect();
    setupQuality(res);
    setupEyePanel(res);

    const sl = $('time-slider');
    sl.min = '0';
    sl.max = String(S.n - 1);
    sl.value = '0';

    showView('result');
    layoutCanvases();
    S.playing = false;
    updatePlayIcon();
    const start = (res.series.peaks && res.series.peaks.head != null) ? res.series.peaks.head : 0;
    setFrame(start);
  }

  function setupEyeModeSelect() {
    const sel = $('eye-mode-select'), field = $('eye-mode-field');
    if (!sel || !field) return;
    const modes = S.modes || {};
    const has3d = !!(modes.rect3d && modes.rect3d.series);
    const opt = sel.querySelector('option[value="rect3d"]');
    if (opt) {
      opt.disabled = !has3d;
      opt.textContent = has3d ? '3D 正脸校正' : '3D 正脸校正（不可用）';
    }
    const opt0 = sel.querySelector('option[value="orbit"]');
    if (opt0) opt0.disabled = !!(modes.orbit && !modes.orbit.series);
    sel.value = 'orbit';
    field.classList.toggle('hidden', !has3d);
  }

  function applyEyeMode(key) {
    const modes = S.modes || {};
    const md = modes[key];
    if (!md || !md.series) return;
    S.eyeModeKey = key;
    S.summary = md.summary;
    S.series = md.series;
    prepareSeries(S.series);
    $('res-sub').textContent = resSubText(md.summary, md.series);
    buildLegend(md.summary.legend);
    const sel = $('eye-mode-select');
    if (sel && sel.value !== key) sel.value = key;
  }

  function qualityVisible() {
    const p = $('quality-panel');
    return !!(p && !p.classList.contains('hidden'));
  }

  function setupQuality(res) {
    const field = $('quality-field'), chk = $('chk-quality'), panel = $('quality-panel');
    if (!field || !chk || !panel) return;
    const q = res.quality;
    if (!q || !q.series) {
      field.classList.add('hidden');
      panel.classList.add('hidden');
      chk.checked = false;
      S.quality = null;
      return;
    }
    S.quality = q;
    field.classList.remove('hidden');
    chk.checked = false;
    panel.classList.add('hidden');
    const vcol = q.verdict === '正向错' ? '#dc2626'
      : (q.verdict === '中间态' ? '#d97706' : '#16a34a');
    const vtxt = (q.verdict === '正常' && q.anchors) ? '正常 · 已重锚定修复' : q.verdict;
    const bs = [];
    bs.push('<span class="q-badge" style="color:' + vcol + ';font-weight:700">判定：' + vtxt + '</span>');
    bs.push('<span class="q-badge">frac5 = ' + fmtNum(q.frac5, 3) + '</span>');
    bs.push('<span class="q-badge">frac20 = ' + fmtNum(q.frac20, 3) + '</span>');
    if (q.anchors) bs.push('<span class="q-badge" style="color:#d97706;font-weight:600">已重锚定 ' + q.anchors + ' 次</span>');
    if (q.seed_snap) bs.push('<span class="q-badge" style="color:#2563eb;font-weight:600">种子吸附 ' + q.seed_snap + ' 点</span>');
    if (q.lr_corr != null) {
      const rev = (Array.isArray(q.rev_eyes) && q.rev_eyes.length)
        ? '（' + q.rev_eyes.map((s) => (s === 'l' ? '左眼' : '右眼')).join('、') + '反向）' : '';
      const bad = !!q.low_conf || q.lr_corr < 0;
      bs.push('<span class="q-badge" style="color:' + (bad ? '#b91c1c' : '#334155') + ';font-weight:600">'
        + '双眼一致性 r_lr = ' + fmtNum(q.lr_corr, 2) + rev + (bad ? ' ⚠低可信' : '') + '</span>');
    }
    for (const sd of ['l', 'r']) {
      const e = (q.eyes || {})[sd];
      if (!e) continue;
      const nm = sd === 'l' ? '病人左眼' : '病人右眼';
      bs.push('<span class="q-badge">' + nm + '：FB 中位 ' + fmtNum(e.fb_med, 2)
        + ' px · MP 偏差中位 ' + fmtNum(e.d_med, 1) + ' px · maxdx ' + fmtNum(e.maxdx, 1) + '</span>');
    }
    $('q-badges').innerHTML = bs.join('');
    $('q-note').textContent = 'FB = ||正向 − 反向||（px；反向 = 帧序倒置、以正向末帧位置为查询再跑一遍）。'
      + 'MPdist = ||LocoTrack 正向 − MediaPipe 逐帧关键点||（px）。横虚线 5 px（FB）/ 20 px（MPdist）阈值。'
      + '判定：frac20 = ok 帧里 MPdist>20px 的占比，>0.1 判「正向错」。';
  }

  function drawQualityPlot() {
    const q = S.quality;
    if (!q || !q.series || !qualityVisible()) return;
    const cv = $('plot-q');
    if (!cv) return;
    const f = fitCanvas(cv, 'p');
    const ctx = f.ctx;
    const ser = q.series;
    const t = S.series.t_ms;
    const arrs = [];
    for (const k of ['fb_l', 'fb_r', 'd_l', 'd_r']) if (ser[k]) arrs.push(ser[k]);
    const yAxis = yAxisOf(arrs.length ? arrs : [[0, 10]]);
    const map = makeMap(f.vw, f.vh, f.m, [S.xAxis.lo, S.xAxis.hi], [yAxis.lo, yAxis.hi]);
    drawAxes(ctx, map, S.xAxis, yAxis,
      '⑤ 新方案 · 跟踪质检：FB 误差（实线）与 MediaPipe 逐帧偏差（虚线）(px)',
      'px', '时间 (ms)');
    const drawH = (v, dash) => {
      if (v < yAxis.lo || v > yAxis.hi) return;
      const y = map.Y(v);
      ctx.save();
      ctx.strokeStyle = '#111827';
      ctx.globalAlpha = 0.5;
      ctx.lineWidth = 1;
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(map.m.l, y);
      ctx.lineTo(map.vw - map.m.r, y);
      ctx.stroke();
      ctx.restore();
    };
    drawH(5, [4, 3]);
    drawH(20, [2, 3]);
    if (ser.fb_l) strokePath(ctx, map, t, ser.fb_l, COL.eyeL, 1.5);
    if (ser.fb_r) strokePath(ctx, map, t, ser.fb_r, COL.eyeR, 1.5);
    if (ser.d_l) strokePath(ctx, map, t, ser.d_l, COL.eyeL, 1.2, [5, 4]);
    if (ser.d_r) strokePath(ctx, map, t, ser.d_r, COL.eyeR, 1.2, [5, 4]);
    drawCursor(ctx, map, [
      { arr: ser.fb_l, color: COL.eyeL },
      { arr: ser.fb_r, color: COL.eyeR },
    ]);
  }

  // ── ④ 追踪点显示平滑（仅显示层，不改任何数值） ──────────────
  // 小眼球 + 数字放大（例 p2_56：640×480 眼角距 54–70 px → 放大 4.3–5.6×）会把
  // 亚像素级抖动放大到 ~1 px；按 ~20 ms 窗口做「中值 + 均值」可把帧间位移中位
  // 1.1 px → 0.23 px（480 fps）。窗口按 fps 取：win ≈ 0.02·fps（奇数帧）。
  function _smoothVec(v, win) {
    const n = v.length, half = win >> 1;
    const tmp = new Float64Array(n), out = new Float64Array(n);
    const buf = [];
    for (let i = 0; i < n; i++) {
      if (!Number.isFinite(v[i])) { tmp[i] = NaN; continue; }
      buf.length = 0;
      for (let k = Math.max(0, i - half); k <= Math.min(n - 1, i + half); k++) {
        if (Number.isFinite(v[k])) buf.push(v[k]);
      }
      buf.sort((a, b) => a - b);
      tmp[i] = buf.length ? buf[buf.length >> 1] : NaN;
    }
    for (let i = 0; i < n; i++) {
      if (!Number.isFinite(tmp[i])) { out[i] = NaN; continue; }
      let sum = 0, cnt = 0;
      for (let k = Math.max(0, i - half); k <= Math.min(n - 1, i + half); k++) {
        if (Number.isFinite(tmp[k])) { sum += tmp[k]; cnt++; }
      }
      out[i] = cnt ? sum / cnt : NaN;
    }
    return out;
  }

  function buildSmoothIris(iris, fps) {
    if (!Array.isArray(iris) || iris.length < 3) return null;
    const n = iris.length;
    const xs = new Float64Array(n), ys = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const p = iris[i];
      xs[i] = (p && Number.isFinite(p[0])) ? p[0] : NaN;
      ys[i] = (p && Number.isFinite(p[1])) ? p[1] : NaN;
    }
    let win = Math.max(3, Math.round((fps || 190) * 0.02));
    if (win % 2 === 0) win += 1;
    const sx = _smoothVec(xs, win), sy = _smoothVec(ys, win);
    const out = new Array(n);
    for (let i = 0; i < n; i++) {
      out[i] = (Number.isFinite(sx[i]) && Number.isFinite(sy[i])) ? [sx[i], sy[i]] : null;
    }
    return out;
  }

  function setupEyePanel(res) {
    const eyes = res.eyes || {};
    S.eyes = eyes;
    for (const sd of ['l', 'r']) {
      const st = emptyEye();
      S.eye[sd] = st;
      const cv = $('eye-' + sd), empty = $('eye-' + sd + '-empty');
      const meta = $('eye-' + sd + '-meta'), save = $('eye-' + sd + '-save');
      const frame = $('eye-' + sd + '-frame');
      const info = eyes[sd];
      cv.classList.add('hidden');
      empty.classList.remove('hidden');
      meta.textContent = '';
      save.classList.add('hidden');
      frame.style.aspectRatio = EYE_W + ' / ' + EYE_H;
      if (info && info.ok && S.jobId) {
        st.meta = info;
        try { st.smoothIris = buildSmoothIris(info.iris, S.fps); } catch (err) { st.smoothIris = null; }
        for (const k of (info.missing || [])) st.bad.add(k);
        frame.style.aspectRatio = (info.width || EYE_W) + ' / ' + (info.height || EYE_H);
        cv.classList.remove('hidden');
        empty.classList.add('hidden');
        let txt = '有效 ' + (info.rendered || 0) + '/' + (info.n_frames || S.n) + ' 帧';
        if ((info.rectified || 0) > 0) {
          txt += ' · 3D正脸' + ((info.fallback || 0) > 0
            ? ('（' + info.fallback + ' 帧 2D 回退）') : '');
        } else {
          txt += ' · 2D 对齐（未校正）';
        }
        if (info.n_missing) txt += ' · 缺测 ' + info.n_missing + ' 帧';
        if (S.showEyeArc && st.arcInfo) txt += ' · 弧拟合' + (st.arcInfo.reliable ? '✓' : '低可信');
        meta.textContent = txt;
        cv.title = (info.width || EYE_W) + '×' + (info.height || EYE_H) +
          ' · 3D 正脸透视校正（6DoF 头姿）';
        save.classList.remove('hidden');
        ensureBlobTrack(sd);
        if (S.showEyeArc) ensureArcTrack(sd);
      } else {
        empty.textContent = (info && info.reason)
          ? ('未生成：' + info.reason) : '未生成（眼角或虹膜数据不足）';
      }
    }
  }

  // ══════════════════════════════════════════════════════════════
  // ④ 双眼稳定视图：随当前帧切换（Canvas，高清逐帧图 + 可开关标注）
  // ══════════════════════════════════════════════════════════════
  function layoutEyeCanvases() {
    const dpr = window.devicePixelRatio || 1;
    for (const sd of ['l', 'r']) {
      const st = S.eye[sd], cv = $('eye-' + sd);
      if (!st.meta || !st.meta.ok) { st.ctx = null; continue; }
      const frame = $('eye-' + sd + '-frame');
      const cssW = Math.max(120, Math.floor(cv.clientWidth || frame.clientWidth));
      const cssH = Math.round(cssW * EYE_H / EYE_W);
      cv.width = Math.max(1, Math.round(cssW * dpr));
      cv.height = Math.max(1, Math.round(cssH * dpr));
      const ctx = cv.getContext('2d');
      ctx.setTransform(cv.width / EYE_W, 0, 0, cv.height / EYE_H, 0, 0);
      st.ctx = ctx;
    }
  }

  function eyeBadge(ctx, text, cx, cy) {
    ctx.save();
    ctx.font = '600 12.5px ' + SANS;
    const w = ctx.measureText(text).width + 22;
    const h = 27;
    ctx.fillStyle = 'rgba(17,24,39,.70)';
    roundRect(ctx, cx - w / 2, cy - h / 2, w, h, 8);
    ctx.fill();
    ctx.fillStyle = '#ffffff';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, cx, cy + 0.5);
    ctx.restore();
  }

  // ④ 稳定视图：环内暗区二次定位（ROI = 原提示环）
  //   正式数据来自服务端整段轨道 /api/job/<id>/blobtrack/<side>（Otsu + 前后帧 Viterbi，
  //   见 ihit_eye_view.pupil_blob_track）；下方 eyePupilBlob 仅为接口不可用时的单帧回退。
  //   回退版：以追踪点为心、环半径 R 作 ROI，环内 Otsu 阈值，全连通域取“质心在 0.9R 内
  //   且面积最大”的暗块 → 等效圆（patch 坐标）。
  const eyeOff = document.createElement('canvas');
  eyeOff.width = EYE_W; eyeOff.height = EYE_H;
  const eyeOffCtx = eyeOff.getContext('2d', { willReadFrequently: true });

  // 2026-12-29 改：单帧回退版也换成 Otsu 阈值 + 全连通域里选“面积大且质心不远离追踪点”
  // 的块（旧版阈值偏低会把瞳孔切碎，再按“离中心最近”的种子泛洪 → 锁到碎片小圆）。
  function eyePupilBlob(img, cx0, cy0, R) {
    try {
      eyeOffCtx.clearRect(0, 0, EYE_W, EYE_H);
      eyeOffCtx.drawImage(img, 0, 0, EYE_W, EYE_H);
      const x0 = Math.max(0, Math.floor(cx0 - R)), x1 = Math.min(EYE_W - 1, Math.floor(cx0 + R));
      const y0 = Math.max(0, Math.floor(cy0 - R)), y1 = Math.min(EYE_H - 1, Math.floor(cy0 + R));
      const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
      if (bw < 8 || bh < 8) return null;
      const d = eyeOffCtx.getImageData(x0, y0, bw, bh).data;
      const n = bw * bh;
      const gray = new Float32Array(n);
      const hist = new Uint32Array(256);
      const cx = cx0 - x0, cy = cy0 - y0;
      const rr = R * R;
      let cnt = 0, sumAll = 0;
      for (let y = 0; y < bh; y++) {
        const dy = y - cy;
        for (let x = 0; x < bw; x++) {
          const dx = x - cx;
          const i = y * bw + x;
          const g = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
          gray[i] = g;
          if (dx * dx + dy * dy <= rr) {
            hist[Math.min(255, Math.max(0, Math.round(g)))]++;
            cnt++; sumAll += g;
          }
        }
      }
      if (cnt < 200) return null;
      const pct = (q) => {
        let acc = 0;
        const target = q * cnt;
        for (let i = 0; i < 256; i++) { acc += hist[i]; if (acc >= target) return i; }
        return 255;
      };
      const p5 = pct(0.05), p50 = pct(0.5);
      // Otsu（环内双峰），夹到 [p5+4, p50−2]
      let w0 = 0, s0 = 0, bestVar = -1, otsu = 128;
      for (let k = 0; k < 256; k++) {
        w0 += hist[k]; s0 += k * hist[k];
        if (w0 === 0 || w0 === cnt) continue;
        const w1 = cnt - w0, m0 = s0 / w0, m1 = (sumAll - s0) / w1;
        const v = w0 * w1 * (m0 - m1) * (m0 - m1);
        if (v > bestVar) { bestVar = v; otsu = k; }
      }
      let thr = Math.min(otsu, p50 - 2);
      thr = Math.max(thr, p5 + 4);
      const mask = new Uint8Array(n);
      for (let i = 0; i < n; i++) {
        const x = i % bw, y = (i / bw) | 0;
        const dx = x - cx, dy = y - cy;
        if (dx * dx + dy * dy <= rr && gray[i] < thr) mask[i] = 1;
      }
      const lab = new Int32Array(n);
      let nl = 0;
      const comps = [];
      for (let s = 0; s < n; s++) {
        if (!mask[s] || lab[s]) continue;
        nl++;
        const stack = [s]; lab[s] = nl;
        let area = 0, sx = 0, sy = 0;
        while (stack.length) {
          const i = stack.pop();
          const x = i % bw, y = (i / bw) | 0;
          area++; sx += x; sy += y;
          if (x > 0 && mask[i - 1] && !lab[i - 1]) { lab[i - 1] = nl; stack.push(i - 1); }
          if (x < bw - 1 && mask[i + 1] && !lab[i + 1]) { lab[i + 1] = nl; stack.push(i + 1); }
          if (y > 0 && mask[i - bw] && !lab[i - bw]) { lab[i - bw] = nl; stack.push(i - bw); }
          if (y < bh - 1 && mask[i + bw] && !lab[i + bw]) { lab[i + bw] = nl; stack.push(i + bw); }
        }
        if (area >= 60) {
          const mx = sx / area - cx, my = sy / area - cy;
          comps.push({ area, mx, my, d: Math.sqrt(mx * mx + my * my) });
        }
      }
      if (!comps.length) return null;
      // 优先：质心在 0.9R 内且面积最大；否则退而取全局面积最大
      let pick = null;
      for (const c of comps) {
        if (c.d <= 0.9 * R && (!pick || c.area > pick.area)) pick = c;
      }
      if (!pick) {
        for (const c of comps) if (!pick || c.area > pick.area) pick = c;
      }
      if (!pick || pick.area < 40) return null;
      return { cx: x0 + cx + pick.mx, cy: y0 + cy + pick.my, r: Math.sqrt(pick.area / Math.PI) };
    } catch (err) {
      return null;
    }
  }

  function drawEyeMarks(ctx, meta, i, col, img, ipDisp, blobTrack, arcTrack, showArc) {
    // 眼角基准点（固定在两处，提示「这两点被钉死」）
    const cs = meta.corners;
    if (cs) {
      for (const p of cs) {
        ctx.beginPath();
        ctx.arc(p[0], p[1], 5.2, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(255,255,255,.90)';
        ctx.fill();
        ctx.lineWidth = 1.6;
        ctx.strokeStyle = col;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(p[0], p[1], 1.6, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();
      }
    }
    // 环 1 · 追踪点提示环（原 52.5px，兼作 ROI 范围）
    const ip = ipDisp || (meta.iris && meta.iris[i]);
    if (ip) {
      const r = meta.ring_r || 42;
      ctx.beginPath();
      ctx.arc(ip[0], ip[1], r, 0, Math.PI * 2);
      ctx.lineWidth = 4.4;
      ctx.strokeStyle = 'rgba(255,255,255,.68)';
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(ip[0], ip[1], r, 0, Math.PI * 2);
      ctx.lineWidth = 2.0;
      ctx.strokeStyle = col;
      ctx.stroke();

      // 环 2 · 实验（开启「弧拟合」时）：部分弧几何拟合瞳孔圆（青色实线）
      //       数据来自 /api/job/<id>/arctrack/<side>（3 类暗核 + 约束 RANSAC 部分弧圆 + 时域）；
      //       某帧不可靠/未覆盖时回退到下方黄色虚线「暗瞳等效圆」。
      let arcB = null;
      if (showArc && arcTrack) {
        const a = arcTrack[i];
        if (a && isFinite(a[0]) && isFinite(a[1]) && isFinite(a[2])) {
          arcB = { cx: a[0], cy: a[1], r: a[2] };
        }
      }
      if (arcB) {
        ctx.save();
        ctx.beginPath();
        ctx.arc(arcB.cx, arcB.cy, arcB.r, 0, Math.PI * 2);
        ctx.lineWidth = 3.6;
        ctx.strokeStyle = 'rgba(255,255,255,.9)';
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(arcB.cx, arcB.cy, arcB.r, 0, Math.PI * 2);
        ctx.lineWidth = 2.1;
        ctx.strokeStyle = '#0e7490';
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(arcB.cx, arcB.cy, 2.4, 0, Math.PI * 2);
        ctx.fillStyle = '#0e7490';
        ctx.fill();
        ctx.restore();
        return;
      }

      // 环 2 · 环内暗区二次定位（暗瞳等效圆，黄色虚线圈）
      // 2026-12-29：优先用服务端按“前后帧 Viterbi”算好的整段轨道（blobTrack），
      // 逐帧独立估算仅作接口不可用时的回退 —— 旧逻辑在低对比/反光分裂帧会把圆
      // 塌成 6–16px 的小圆再跳回，形成闪烁。
      let b = null;
      if (blobTrack) {
        const t = blobTrack[i];
        if (t && isFinite(t[0]) && isFinite(t[1]) && isFinite(t[2])) {
          b = { cx: t[0], cy: t[1], r: t[2] };
        }
      } else if (img) {
        try { b = eyePupilBlob(img, ip[0], ip[1], r); } catch (err) { b = null; }
      }
      if (b) {
        ctx.save();
        ctx.beginPath();
        ctx.arc(b.cx, b.cy, b.r, 0, Math.PI * 2);
        ctx.lineWidth = 3.8;
        ctx.strokeStyle = 'rgba(255,255,255,.88)';
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(b.cx, b.cy, b.r, 0, Math.PI * 2);
        ctx.lineWidth = 1.9;
        ctx.strokeStyle = '#eab308';
        ctx.setLineDash([5, 4]);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.arc(b.cx, b.cy, 2.2, 0, Math.PI * 2);
        ctx.fillStyle = '#eab308';
        ctx.fill();
        ctx.restore();
      }
    }
  }

  // ══════════════════════════════════════════════════════════════
  // ⑥ 3D 眼球模型：球体 + 瞳孔按眼位角绕测试轴转动（仅显示层）
  //    数据 = S.series.eye[side].pos（与 ② 眼位同一条曲线；随口径切换）
  // ══════════════════════════════════════════════════════════════
  function drawEye3D() {
    if (!S.series || !S.series.eye || !S.n) return;
    const cvL = $('eye3d-l'), cvR = $('eye3d-r');
    if (!cvL || !cvR) return;
    const lc = lowConfInfo(S.summary, S.series);
    const wn = $('eye3d-warn');
    if (wn) {
      if (lc.bad) {
        const who = lc.rev.length
          ? lc.rev.map((s) => (s === 'l' ? '左眼' : '右眼')).join('、') + '反向' : '双眼反向';
        wn.textContent = '  ⚠ 低可信：' + who + (lc.lr != null ? '（r_lr=' + lc.lr.toFixed(2) + '）' : '')
          + ' → 必有一眼参考系/跟踪不可靠' + (lc.rev.length ? '，已淡化该眼' : '，两眼均淡化')
          + '，勿据此读眼球运动。';
        wn.hidden = false;
      } else {
        wn.textContent = '';
        wn.hidden = true;
      }
    }
    const axis = (S.summary && S.summary.axis) || 'yaw';
    const yaw = axis === 'yaw';
    const name = yaw ? '水平' : '垂直';
    const axEl = $('eye3d-axis');
    if (axEl) axEl.textContent = '测试轴：' + name + '（' + axis + '） · 帧 ' + S.frame + ' / ' + (S.n - 1);
    const anEl = $('eye3d-axis-name'); if (anEl) anEl.textContent = name;
    const dpr = window.devicePixelRatio || 1;
    for (const sd of ['l', 'r']) {
      const cv = sd === 'l' ? cvL : cvR;
      const cssW = Math.max(220, cv.clientWidth || 360);
      const cssH = Math.max(140, Math.round(cssW * 9 / 16));
      const tw = Math.round(cssW * dpr), th = Math.round(cssH * dpr);
      if (cv.width !== tw || cv.height !== th) { cv.width = tw; cv.height = th; }
      const ctx = cv.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cssW, cssH);
      const untrusted = lc.bad && (lc.rev.length ? lc.rev.indexOf(sd) >= 0 : true);
      if (untrusted) ctx.globalAlpha = 0.36;   // 反向/低可信眼淡化，避免误读为生理运动
      const cx = cssW * 0.5, cy = cssH * 0.5;
      const R = Math.min(cssW * 0.23, cssH * 0.37);
      // 球体
      const grd = ctx.createRadialGradient(cx - R * 0.35, cy - R * 0.4, R * 0.15, cx, cy, R * 1.05);
      grd.addColorStop(0, '#ffffff'); grd.addColorStop(0.62, '#e9eef5'); grd.addColorStop(1, '#c7d2e0');
      ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.fillStyle = grd; ctx.fill();
      ctx.lineWidth = 1.2; ctx.strokeStyle = '#94a3b8'; ctx.stroke();
      // 经纬网（给 3D 感；也提示转动轴）
      ctx.save(); ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.clip();
      ctx.strokeStyle = 'rgba(100,116,139,.28)'; ctx.lineWidth = 0.9;
      if (yaw) {
        for (const s of [0.38, 0.70, 0.93]) {
          ctx.beginPath(); ctx.ellipse(cx, cy, R * s, R, 0, 0, Math.PI * 2); ctx.stroke();
        }
        ctx.strokeStyle = 'rgba(100,116,139,.55)';
        ctx.beginPath(); ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R); ctx.stroke();
      } else {
        for (const s of [0.38, 0.70, 0.93]) {
          ctx.beginPath(); ctx.ellipse(cx, cy, R, R * s, 0, 0, Math.PI * 2); ctx.stroke();
        }
        ctx.strokeStyle = 'rgba(100,116,139,.55)';
        ctx.beginPath(); ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy); ctx.stroke();
      }
      ctx.restore();
      // 眼位 → 瞳孔
      const arr = (S.series.eye[sd] || {}).pos || [];
      const raw = arr[S.frame];
      const deg = Number.isFinite(raw) ? raw : 0;
      const a = Math.max(-80, Math.min(80, deg)) * Math.PI / 180;
      const off = Math.sin(a) * R;
      const px = yaw ? cx + off : cx;
      const py = yaw ? cy : cy - off;
      const cs = Math.max(0.2, Math.cos(a));
      const rIris = R * 0.36, rPup = R * 0.19;
      ctx.save();
      ctx.translate(px, py);
      if (yaw) ctx.scale(cs, 1); else ctx.scale(1, cs);
      ctx.beginPath(); ctx.arc(0, 0, rIris, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(245,158,11,.32)'; ctx.fill();
      ctx.lineWidth = 1.3; ctx.strokeStyle = '#d97706'; ctx.stroke();
      ctx.beginPath(); ctx.arc(0, 0, rPup, 0, Math.PI * 2);
      ctx.fillStyle = '#111827'; ctx.fill();
      ctx.beginPath(); ctx.arc(-rPup * 0.32, -rPup * 0.32, Math.max(1.1, rPup * 0.20), 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(255,255,255,.85)'; ctx.fill();
      ctx.restore();
      // 0° 参考十字
      const tick = R * 0.055;
      ctx.strokeStyle = 'rgba(220,38,38,.5)'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(cx - tick, cy); ctx.lineTo(cx + tick, cy);
      ctx.moveTo(cx, cy - tick); ctx.lineTo(cx, cy + tick); ctx.stroke();
      ctx.globalAlpha = 1;
      const ve = $('eye3d-val-' + sd);
      if (ve) {
        ve.textContent = name + ' ' + (deg >= 0 ? '+' : '') + deg.toFixed(1) + '°' + (untrusted ? ' · ⚠低可信' : '');
        ve.style.color = untrusted ? '#b91c1c' : '';
        ve.style.fontWeight = untrusted ? '700' : '';
      }
    }
  }

  function drawEyes() {
    if (!S.eyes) return;
    for (const sd of ['l', 'r']) {
      const st = S.eye[sd], m = st.meta, ctx = st.ctx;
      if (!ctx || !m || !m.ok) continue;
      const col = sd === 'l' ? COL.eyeL : COL.eyeR;
      ctx.fillStyle = '#1f2937';
      ctx.fillRect(0, 0, EYE_W, EYE_H);
      const img = st.cache.get(S.frame);
      if (img) {
        ctx.drawImage(img, 0, 0, EYE_W, EYE_H);
        st.last = img;
        if (S.showEyeMarks) {
          const ipS = (S.showEyeSmooth && st.smoothIris && st.smoothIris[S.frame])
            ? st.smoothIris[S.frame] : null;
          drawEyeMarks(ctx, m, S.frame, col, img, ipS, st.blobTrack, st.arcTrack, S.showEyeArc);
        }
      } else if (st.bad.has(S.frame)) {
        if (st.last) {
          ctx.save();
          ctx.globalAlpha = 0.20;
          ctx.drawImage(st.last, 0, 0, EYE_W, EYE_H);
          ctx.restore();
        }
        eyeBadge(ctx, '本帧眼角不可用', EYE_W / 2, EYE_H / 2);
      } else if (st.last) {
        ctx.save();
        ctx.globalAlpha = 0.35;
        ctx.drawImage(st.last, 0, 0, EYE_W, EYE_H);
        ctx.restore();
        eyeBadge(ctx, '载入帧…', EYE_W - 48, EYE_H - 24);
      } else {
        eyeBadge(ctx, '正在载入…', EYE_W / 2, EYE_H / 2);
      }
    }
  }

  function ensureEye(side, i) {
    const st = S.eye[side];
    if (!st.meta || !st.meta.ok || i < 0 || i >= S.n) return;
    if (st.cache.has(i) || st.bad.has(i) || st.loading.has(i)) return;
    const job = S.jobId;
    st.loading.add(i);
    const img = new Image();
    img.onload = () => {
      if (S.jobId !== job || S.eye[side] !== st) return;
      st.loading.delete(i);
      st.cache.set(i, img);
      if (st.cache.size > EYE_CACHE_MAX) {
        let farKey = null, farDist = -1;
        for (const k of st.cache.keys()) {
          const d = Math.abs(k - S.frame);
          if (d > farDist) { farDist = d; farKey = k; }
        }
        if (farKey != null && farKey !== i) st.cache.delete(farKey);
      }
      if (S.frame === i) drawEyes();
    };
    img.onerror = () => {
      if (S.jobId !== job || S.eye[side] !== st) return;
      st.loading.delete(i);
      st.bad.add(i);
      if (S.frame === i) drawEyes();
    };
    img.src = '/api/job/' + job + '/eye/' + side + '/' + i + '.jpg' + (S.showEyeEnh ? '?enh=1' : '');
  }

  function prefetchEye(i) {
    for (const sd of ['l', 'r']) {
      const st = S.eye[sd];
      if (!st.meta || !st.meta.ok) continue;
      for (let k = 1; k <= 3; k++) ensureEye(sd, i + k);
      ensureEye(sd, i - 1);
    }
  }

  // 2026-12-29：环内暗区二次定位（暗瞳等效圆）整段轨道 —— 服务端按 Otsu+连通域+
  // 前后帧 Viterbi 一次算完并缓存到 job 的 eyes/pupil_blob_<side>.json；前端只取一次。
  function ensureBlobTrack(side) {
    const st = S.eye[side];
    if (!st.meta || !st.meta.ok || !S.jobId) return;
    if (st.blobTrack || st.blobLoading) return;
    st.blobLoading = true;
    const job = S.jobId;
    fetch('/api/job/' + job + '/blobtrack/' + side)
      .then((r) => (r.ok ? r.json() : null))
      .then((j) => {
        if (S.jobId !== job || S.eye[side] !== st) return;
        st.blobLoading = false;
        if (j && Array.isArray(j.track)) {
          st.blobTrack = j.track;
          if (st.meta) st.meta.blob_track = true;
          drawEyes();
        }
      })
      .catch(() => { st.blobLoading = false; });
  }

  // 2026-12-29 实验：部分弧几何拟合瞳孔圆（3 类暗核 + 约束 RANSAC 部分弧圆 + 时域），
  // 服务端缓存到 eyes/pupil_arc_<side>.json；仅在实验开关开启时取一次，失败静默回退旧暗区圆。
  function ensureArcTrack(side) {
    const st = S.eye[side];
    if (!st.meta || !st.meta.ok || !S.jobId) return;
    if (st.arcTrack || st.arcLoading) return;
    st.arcLoading = true;
    const job = S.jobId;
    fetch('/api/job/' + job + '/arctrack/' + side)
      .then((r) => (r.ok ? r.json() : null))
      .then((j) => {
        if (S.jobId !== job || S.eye[side] !== st) return;
        st.arcLoading = false;
        if (j && Array.isArray(j.track)) {
          st.arcTrack = j.track;
          st.arcInfo = j;
          const meta = $('eye-' + side + '-meta');
          if (meta && meta.textContent.indexOf('弧拟合') < 0) {
            meta.textContent += ' · 弧拟合' + (j.reliable ? '✓' : '低可信');
          }
          drawEyes();
        }
      })
      .catch(() => { st.arcLoading = false; });
  }

  function saveEyeFrame(sd) {
    const st = S.eye[sd], cv = $('eye-' + sd);
    if (!st.meta || !st.meta.ok || !cv || cv.classList.contains('hidden')) return;
    const clip = (S.res && S.res.clip) || 'clip';
    const tag = sd === 'l' ? 'left' : 'right';
    cv.toBlob((blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = clip + '_' + tag + '_eye_f' + String(S.frame).padStart(4, '0') + '.png';
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 2000);
    }, 'image/png');
  }

  function buildLegend(lg) {
    const el = $('legend');
    el.innerHTML = '';
    const items = [
      { cls: 'w2', color: COL.head, text: lg.head },
      { cls: 'w2', color: COL.eyeL, text: lg.eye_peak.l },
      { cls: 'w2', color: COL.eyeR, text: lg.eye_peak.r },
      { cls: 'dash', color: COL.mean, text: lg.mean },
      { cls: 'band', color: 'rgba(107,114,128,.32)', text: lg.band },
      { cls: 'sacc', color: '', text: lg.sacc },
      { cls: 'w2', color: COL.eyeL, text: lg.eye_gain.l },
      { cls: 'w2', color: COL.eyeR, text: lg.eye_gain.r },
    ];
    for (const it of items) {
      const div = document.createElement('div');
      div.className = 'leg-item';
      const sw = document.createElement('span');
      sw.className = 'leg-sw ' + it.cls;
      if (it.cls === 'band') sw.style.background = it.color;
      else if (it.color) sw.style.borderTopColor = it.color;
      const sp = document.createElement('span');
      sp.textContent = it.text;
      div.appendChild(sw);
      div.appendChild(sp);
      el.appendChild(div);
    }
  }

  // ══════════════════════════════════════════════════════════════
  // 画布尺寸 / 坐标映射
  // ══════════════════════════════════════════════════════════════
  function fitCanvas(canvas, kind) {
    const dpr = window.devicePixelRatio || 1;
    const cssW = Math.max(220, Math.floor(canvas.clientWidth));
    let cssH, m;
    if (kind === 'ov') {
      cssH = Math.round(cssW * OV_AR);
      m = { l: 0, r: 0, t: 0, b: 0 };
    } else {
      cssH = Math.round(Math.min(PLOT_H_MAX, Math.max(PLOT_H_MIN, cssW * PLOT_H_FACTOR)));
      // ① 无 x 轴名 → 底部留白小；② 有「时间 (ms)」→ 留白稍大；左右边距两图一致，时间轴对齐
      m = kind === 'v' ? { l: 56, r: 14, t: 30, b: 26 } : { l: 56, r: 14, t: 30, b: 40 };
      if (cssW < 430) m.l = 46;
    }
    canvas.style.height = cssH + 'px';
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, vw: cssW, vh: cssH, m };
  }

  function makeMap(vw, vh, m, xdom, ydom) {
    return {
      vw, vh, m, xdom, ydom,
      X: (t) => m.l + (t - xdom[0]) / (xdom[1] - xdom[0]) * (vw - m.l - m.r),
      Y: (v) => vh - m.b - (v - ydom[0]) / (ydom[1] - ydom[0]) * (vh - m.t - m.b),
    };
  }

  function layoutCanvases() {
    const fv = fitCanvas($('plot-v'), 'v');
    const fp = fitCanvas($('plot-p'), 'p');
    const fo = fitCanvas($('plot-o'), 'ov');
    S.ctxV = fv.ctx; S.ctxP = fp.ctx; S.ctxOv = fo.ctx;
    S.mapV = makeMap(fv.vw, fv.vh, fv.m, [S.xAxis.lo, S.xAxis.hi], [S.y1.lo, S.y1.hi]);
    S.mapP = makeMap(fp.vw, fp.vh, fp.m, [S.xAxis.lo, S.xAxis.hi], [S.y2.lo, S.y2.hi]);
    S.ovW = fo.vw; S.ovH = fo.vh;
    buildOverlayStatic();
    layoutEyeCanvases();
  }

  // ══════════════════════════════════════════════════════════════
  // 折线面板绘制
  // ══════════════════════════════════════════════════════════════
  function fitTitleFont(ctx, text, maxW, start, min) {
    let size = start;
    ctx.font = '600 ' + size + 'px ' + SANS;
    while (size > min && ctx.measureText(text).width > maxW) {
      size -= 0.5;
      ctx.font = '600 ' + size + 'px ' + SANS;
    }
    return size;
  }

  function drawAxes(ctx, map, axisX, axisY, title, ylabel, xlabel) {
    ctx.save();
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, map.vw, map.vh);
    const m = map.m;
    const pw = map.vw - m.l - m.r, ph = map.vh - m.t - m.b;
    const narrow = map.vw < 430;
    const tickSize = narrow ? 10.5 : 11.5;
    // 网格
    ctx.strokeStyle = COL.grid;
    ctx.lineWidth = 1;
    ctx.setLineDash([]);
    for (const yv of axisY.ticks) {
      const y = map.Y(yv);
      if (y < m.t - 0.5 || y > map.vh - m.b + 0.5) continue;
      ctx.beginPath(); ctx.moveTo(m.l, y); ctx.lineTo(map.vw - m.r, y); ctx.stroke();
    }
    for (const xv of axisX.ticks) {
      if (xv < axisX.lo - 1e-9 || xv > axisX.hi + 1e-9) continue;
      const x = map.X(xv);
      ctx.beginPath(); ctx.moveTo(x, m.t); ctx.lineTo(x, map.vh - m.b); ctx.stroke();
    }
    // 外框
    ctx.strokeStyle = COL.spine;
    ctx.lineWidth = 1;
    ctx.strokeRect(m.l, m.t, pw, ph);
    // 刻度
    ctx.fillStyle = COL.tick;
    ctx.font = tickSize + 'px ' + SANS;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const yv of axisY.ticks) {
      const y = map.Y(yv);
      if (y < m.t - 1 || y > map.vh - m.b + 1) continue;
      ctx.fillText(yv.toFixed(axisY.dec), m.l - 7, y);
    }
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const xv of axisX.ticks) {
      if (xv < axisX.lo - 1e-9 || xv > axisX.hi + 1e-9) continue;
      ctx.fillText(String(Math.round(xv)), map.X(xv), map.vh - m.b + 6);
    }
    // 标题（过长时自动缩字号，保证不超出画布）
    if (title) {
      fitTitleFont(ctx, title, pw, 13, 10.5);
      ctx.fillStyle = COL.ink;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(title, m.l, 15);
    }
    // 轴名：窄屏放不下竖排轴名时省略（标题里已带单位）
    if (ylabel && !narrow) {
      ctx.save();
      ctx.translate(14, m.t + ph / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillStyle = COL.tick;
      ctx.font = '12px ' + SANS;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(ylabel, 0, 0);
      ctx.restore();
    }
    if (xlabel) {
      ctx.fillStyle = COL.tick;
      ctx.font = '12px ' + SANS;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(xlabel, m.l + pw / 2, map.vh - 10);
    }
    ctx.restore();
  }

  function strokePath(ctx, map, xs, ys, color, lw, dash) {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    if (dash) ctx.setLineDash(dash);
    let pen = false;
    ctx.beginPath();
    for (let i = 0; i < ys.length; i++) {
      const v = ys[i];
      if (v == null || !isFinite(v)) { pen = false; continue; }
      const x = map.X(xs[i]), y = map.Y(v);
      if (!pen) { ctx.moveTo(x, y); pen = true; } else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  }

  function fillBand(ctx, map, xs, lo, hi, color, alpha) {
    const n = xs.length;
    ctx.save();
    ctx.fillStyle = color;
    ctx.globalAlpha = alpha;
    let i = 0;
    while (i < n) {
      while (i < n && (lo[i] == null || hi[i] == null || !isFinite(lo[i]) || !isFinite(hi[i]))) i++;
      let j = i;
      while (j < n && lo[j] != null && hi[j] != null && isFinite(lo[j]) && isFinite(hi[j])) j++;
      if (j - i >= 2) {
        ctx.beginPath();
        for (let k = i; k < j; k++) {
          const x = map.X(xs[k]), y = map.Y(hi[k]);
          if (k === i) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        for (let k = j - 1; k >= i; k--) ctx.lineTo(map.X(xs[k]), map.Y(lo[k]));
        ctx.closePath();
        ctx.fill();
      }
      i = j;
    }
    ctx.restore();
  }

  function drawSaccades(ctx, map, xs, curve, segs, lw) {
    if (!segs || !segs.length) return;
    ctx.save();
    ctx.strokeStyle = COL.sacc;
    ctx.lineWidth = lw;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    for (const [x0, x1] of segs) {
      let pen = false;
      ctx.beginPath();
      for (let i = 0; i < xs.length; i++) {
        const t = xs[i];
        if (t < x0 - 1e-6 || t > x1 + 1e-6) { pen = false; continue; }
        const v = curve[i];
        if (v == null || !isFinite(v)) { pen = false; continue; }
        const x = map.X(t), y = map.Y(v);
        if (!pen) { ctx.moveTo(x, y); pen = true; } else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawPeakLine(ctx, map, x, v, color) {
    if (x == null || v == null || !isFinite(x) || !isFinite(v)) return;
    if (Math.abs(v) < 1e-9) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(map.X(x), map.Y(0));
    ctx.lineTo(map.X(x), map.Y(v));
    ctx.stroke();
    ctx.restore();
  }

  function drawZeroLine(ctx, map) {
    ctx.save();
    ctx.strokeStyle = COL.axis;
    ctx.lineWidth = 1;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(map.m.l, map.Y(0));
    ctx.lineTo(map.vw - map.m.r, map.Y(0));
    ctx.stroke();
    ctx.restore();
  }

  function drawCursor(ctx, map, dots) {
    const i = S.frame;
    if (i < 0 || i >= S.n) return;
    const x = map.X(S.t[i]);
    if (!isFinite(x)) return;
    ctx.save();
    // 竖线
    ctx.strokeStyle = 'rgba(17,24,39,.60)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(x, map.m.t);
    ctx.lineTo(x, map.vh - map.m.b);
    ctx.stroke();
    // 顶部小三角
    ctx.fillStyle = '#1f2937';
    ctx.beginPath();
    ctx.moveTo(x - 5, map.m.t - 9);
    ctx.lineTo(x + 5, map.m.t - 9);
    ctx.lineTo(x, map.m.t);
    ctx.closePath();
    ctx.fill();
    // 各曲线上的当前点
    for (const d of dots) {
      const arr = d.arr;
      if (!arr) continue;
      const v = arr[i];
      if (v == null || !isFinite(v)) continue;
      const y = map.Y(v);
      ctx.beginPath();
      ctx.arc(x, y, 4.6, 0, Math.PI * 2);
      ctx.fillStyle = d.color;
      ctx.fill();
      ctx.lineWidth = 1.8;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();
    }
    ctx.restore();
  }

  // 头动结束帧下标：从 |vh| 峰值向后，首次 |vh| < max(10%峰值, 30°/s)
  // 且持续 ≥15 ms。与 ihit_engine.VF.head_motion_end_idx 同口径。
  function headEndIdx(t, vh) {
    if (!t || !vh) return null;
    const n = Math.min(t.length, vh.length);
    let i_pk = -1, pk = 0;
    for (let i = 0; i < n; i++) {
      const v = Math.abs(vh[i]);
      if (Number.isFinite(v) && v > pk) { pk = v; i_pk = i; }
    }
    if (i_pk < 0 || !(pk > 0)) return null;
    const thr = Math.max(0.10 * pk, 30);
    let i = i_pk;
    while (i < n) {
      const vi = Math.abs(vh[i]);
      if (!(Number.isFinite(vi) && vi < thr)) { i++; continue; }
      let j = i;
      while (j < n && Number.isFinite(vh[j]) && Math.abs(vh[j]) < thr) j++;
      if (j >= n || (t[j - 1] - t[i]) >= 15) return i;
      i = j;
    }
    return null;
  }

  function drawVelocityPlot() {
    const ctx = S.ctxV, map = S.mapV;
    if (!ctx || !map) return;
    const sr = S.series;
    const narrow = map.vw < 460;
    drawAxes(ctx, map, S.xAxis, S.y1,
      narrow ? '① 速度（°/s，头速 vs 眼在眶内）'
             : '① 速度（°/s，头速 vs 眼在眶内；各自方向为正）',
      '角速度 (°/s)', null);
    const t = sr.t_ms;
    fillBand(ctx, map, t, sr.vhBand.lo, sr.vhBand.hi, COL.head, 0.20);
    for (const sd of ['l', 'r']) {
      fillBand(ctx, map, t, sr.eye[sd].velBand.lo, sr.eye[sd].velBand.hi,
        sd === 'l' ? COL.eyeL : COL.eyeR, 0.20);
    }
    if (sr.mean_vel) strokePath(ctx, map, t, sr.mean_vel, COL.mean, 1.8, [6, 4]);
    strokePath(ctx, map, t, sr.vh_curve, COL.head, 2.1);
    strokePath(ctx, map, t, sr.eye.l.vel, COL.eyeL, 1.8);
    strokePath(ctx, map, t, sr.eye.r.vel, COL.eyeR, 1.8);
    drawSaccades(ctx, map, t, sr.eye.l.vel, sr.saccades.l, 3.8);
    drawSaccades(ctx, map, t, sr.eye.r.vel, sr.saccades.r, 3.8);

    const pk = sr.peaks || {};
    if (pk.head != null) drawPeakLine(ctx, map, t[pk.head], sr.vh_curve[pk.head], COL.head);
    for (const sd of ['l', 'r']) {
      if (pk[sd] != null) drawPeakLine(ctx, map, t[pk[sd]], sr.eye[sd].vel[pk[sd]],
        sd === 'l' ? COL.eyeL : COL.eyeR);
    }
    // 头动结束竖线（贯穿面板）：从峰值向后首次 |vh| < max(10%峰值, 30°/s) 且持续≥15ms
    // （旧实现是全局 argmin(vh) —— 会被脉冲前基线漂移带走，如 LL_negative_p1_7）
    const ke = headEndIdx(t, sr.vh_curve);
    if (ke != null) {
      const tm = t[ke];
      ctx.save();
      ctx.strokeStyle = COL.head;
      ctx.globalAlpha = 0.9;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(map.X(tm), map.m.t);
      ctx.lineTo(map.X(tm), map.vh - map.m.b);
      ctx.stroke();
      ctx.restore();
    }
    drawZeroLine(ctx, map);
    drawCursor(ctx, map, [
      { arr: sr.vh_curve, color: COL.head },
      { arr: sr.eye.l.vel, color: COL.eyeL },
      { arr: sr.eye.r.vel, color: COL.eyeR },
    ]);
  }

  function drawPositionPlot() {
    const ctx = S.ctxP, map = S.mapP;
    if (!ctx || !map) return;
    const sr = S.series;
    const narrow = map.vw < 460;
    drawAxes(ctx, map, S.xAxis, S.y2,
      narrow ? '② 位置（°，眶内位移口径）'
             : '② 位置（°，眶内位移口径 + 平面校正；各自运动方向为正）',
      '角度 (°)', '时间 (ms)');
    const t = sr.t_ms;
    fillBand(ctx, map, t, sr.thBand.lo, sr.thBand.hi, COL.head, 0.20);
    for (const sd of ['l', 'r']) {
      fillBand(ctx, map, t, sr.eye[sd].posBand.lo, sr.eye[sd].posBand.hi,
        sd === 'l' ? COL.eyeL : COL.eyeR, 0.20);
    }
    if (sr.mean_pos) strokePath(ctx, map, t, sr.mean_pos, COL.mean, 1.8, [6, 4]);
    strokePath(ctx, map, t, sr.th_plot, COL.head, 2.1);
    strokePath(ctx, map, t, sr.eye.l.pos, COL.eyeL, 1.8);
    strokePath(ctx, map, t, sr.eye.r.pos, COL.eyeR, 1.8);
    drawSaccades(ctx, map, t, sr.eye.l.pos, sr.saccades.l, 3.4);
    drawSaccades(ctx, map, t, sr.eye.r.pos, sr.saccades.r, 3.4);

    const pk = sr.peaks || {};
    if (pk.head != null) drawPeakLine(ctx, map, t[pk.head], sr.th_plot[pk.head], COL.head);
    for (const sd of ['l', 'r']) {
      if (pk[sd] != null) drawPeakLine(ctx, map, t[pk[sd]], sr.eye[sd].pos[pk[sd]],
        sd === 'l' ? COL.eyeL : COL.eyeR);
    }
    drawZeroLine(ctx, map);
    drawCursor(ctx, map, [
      { arr: sr.th_plot, color: COL.head },
      { arr: sr.eye.l.pos, color: COL.eyeL },
      { arr: sr.eye.r.pos, color: COL.eyeR },
    ]);
  }

  function drawPlots() {
    drawVelocityPlot();
    drawPositionPlot();
  }

  // ══════════════════════════════════════════════════════════════
  // ③ 实景轨迹面板
  // ══════════════════════════════════════════════════════════════
  function overlayMap() {
    const c = S.ov.crop, w = S.ovW, h = S.ovH;
    return {
      X: (px) => (px - c[0]) * w / (c[2] - c[0]),
      Y: (py) => (py - c[1]) * h / (c[3] - c[1]),
    };
  }

  function buildOverlayStatic() {
    if (!S.ov || !S.ovW) { S.staticLayer = null; return; }
    const main = $('plot-o');
    const cv = document.createElement('canvas');
    cv.width = main.width;
    cv.height = main.height;
    const ctx = cv.getContext('2d');
    ctx.setTransform(cv.width / S.ovW, 0, 0, cv.height / S.ovH, 0, 0);
    const mp = overlayMap();
    const ov = S.ov;
    const n = S.n;
    const k = Math.max(0.78, Math.min(1.15, S.ovW / 620));   // 小屏略收线宽/标记
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    const tracks = [
      { pts: ov.nose, g: 160, lw: 2.0 * k, eye: null },
      { pts: ov.l_iris, g: 180, lw: (ov.primary === 'l' ? 5.6 : 4.2) * k, eye: 'l' },
      { pts: ov.r_iris, g: 100, lw: (ov.primary === 'r' ? 5.6 : 4.2) * k, eye: 'r' },
    ];
    for (const tr of tracks) {
      const pts = tr.pts || [];
      for (let i = 1; i < pts.length && i < n; i++) {
        const p1 = pts[i - 1], p2 = pts[i];
        if (!p1 || !p2) continue;
        const tf = i / Math.max(1, n - 1);
        ctx.strokeStyle = 'rgb(' + Math.round(255 * tf) + ',' + tr.g + ',' + Math.round(255 * (1 - tf)) + ')';
        ctx.lineWidth = tr.lw;
        ctx.beginPath();
        ctx.moveTo(mp.X(p1[0]), mp.Y(p1[1]));
        ctx.lineTo(mp.X(p2[0]), mp.Y(p2[1]));
        ctx.stroke();
      }
    }
    // 起点（×，蓝）与终点（●，黄/橙）
    for (const tr of tracks) {
      if (!tr.eye) continue;
      const pts = tr.pts || [];
      let first = -1, last = -1;
      for (let i = 0; i < pts.length; i++) if (pts[i]) { if (first < 0) first = i; last = i; }
      if (first < 0) continue;
      const a = { x: mp.X(pts[first][0]), y: mp.Y(pts[first][1]) };
      const b = { x: mp.X(pts[last][0]), y: mp.Y(pts[last][1]) };
      const s = 7.5 * k;
      ctx.strokeStyle = 'rgb(0,' + tr.g + ',255)';
      ctx.lineWidth = 2.2 * k;
      ctx.beginPath();
      ctx.moveTo(a.x - s, a.y - s); ctx.lineTo(a.x + s, a.y + s);
      ctx.moveTo(a.x + s, a.y - s); ctx.lineTo(a.x - s, a.y + s);
      ctx.stroke();
      ctx.fillStyle = 'rgb(255,' + tr.g + ',0)';
      ctx.beginPath();
      ctx.arc(b.x, b.y, 5.0 * k, 0, Math.PI * 2);
      ctx.fill();
    }
    S.staticLayer = cv;
  }

  function drawLandmarks(ctx) {
    const ov = S.ov, i = S.frame;
    const mp = overlayMap();
    const k = Math.max(0.78, Math.min(1.15, S.ovW / 620));
    const P = (arr) => {
      if (!arr) return null;
      const p = arr[i];
      return p ? { x: mp.X(p[0]), y: mp.Y(p[1]) } : null;
    };
    for (const sd of ['l', 'r']) {
      const col = sd === 'l' ? COL.eyeL : COL.eyeR;
      const po = P(ov[sd + '_out']), pi = P(ov[sd + '_in']);
      if (po && pi) {
        ctx.save();
        ctx.strokeStyle = 'rgba(255,255,255,.80)';
        ctx.lineWidth = 1.3 * k;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(po.x, po.y);
        ctx.lineTo(pi.x, pi.y);
        ctx.stroke();
        ctx.restore();
      }
      for (const q of [po, pi]) {
        if (!q) continue;
        ctx.beginPath();
        ctx.arc(q.x, q.y, 3.2 * k, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(255,255,255,.92)';
        ctx.fill();
        ctx.lineWidth = 1.5 * k;
        ctx.strokeStyle = col;
        ctx.stroke();
      }
      const pc = P(ov[sd + '_iris']);
      if (pc) {
        if (sd === ov.primary) {
          ctx.beginPath();
          ctx.arc(pc.x, pc.y, 14.5 * k, 0, Math.PI * 2);
          ctx.strokeStyle = 'rgba(255,255,255,.55)';
          ctx.lineWidth = 1.5 * k;
          ctx.stroke();
        }
        ctx.beginPath();
        ctx.arc(pc.x, pc.y, 8.2 * k, 0, Math.PI * 2);
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 3.0 * k;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(pc.x, pc.y, 8.2 * k, 0, Math.PI * 2);
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.6 * k;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(pc.x, pc.y, 2.5 * k, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();
      }
    }
    const pn = P(ov.nose);
    if (pn) {
      const s = 6.5 * k;
      ctx.save();
      ctx.lineCap = 'round';
      ctx.strokeStyle = 'rgba(255,255,255,.92)';
      ctx.lineWidth = 2.6 * k;
      ctx.beginPath();
      ctx.moveTo(pn.x - s, pn.y); ctx.lineTo(pn.x + s, pn.y);
      ctx.moveTo(pn.x, pn.y - s); ctx.lineTo(pn.x, pn.y + s);
      ctx.stroke();
      ctx.strokeStyle = COL.head;
      ctx.lineWidth = 1.4 * k;
      ctx.beginPath();
      ctx.moveTo(pn.x - s * 0.88, pn.y); ctx.lineTo(pn.x + s * 0.88, pn.y);
      ctx.moveTo(pn.x, pn.y - s * 0.88); ctx.lineTo(pn.x, pn.y + s * 0.88);
      ctx.stroke();
      ctx.restore();
    }
  }

  function drawOverlay() {
    const ctx = S.ctxOv;
    if (!ctx || !S.ov || !S.ovW) return;
    const c = S.ov.crop, W = S.ovW, H = S.ovH;
    const img = S.cache.get(S.frame);
    ctx.fillStyle = '#e9edf2';
    ctx.fillRect(0, 0, W, H);
    if (img) {
      ctx.drawImage(img, c[0], c[1], c[2] - c[0], c[3] - c[1], 0, 0, W, H);
      S.lastImg = img;
    } else if (S.lastImg) {
      ctx.save();
      ctx.globalAlpha = 0.30;
      ctx.drawImage(S.lastImg, c[0], c[1], c[2] - c[0], c[3] - c[1], 0, 0, W, H);
      ctx.restore();
    } else {
      ctx.fillStyle = '#8b95a3';
      ctx.font = '600 14px ' + SANS;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('正在载入当前帧…', W / 2, H / 2);
    }
    if (S.showTraj && S.staticLayer) ctx.drawImage(S.staticLayer, 0, 0, W, H);
    if (S.showLandmarks) drawLandmarks(ctx);
    if (!img) {
      ctx.fillStyle = 'rgba(17,24,39,.62)';
      roundRect(ctx, W - 88, H - 32, 76, 22, 7);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.font = '11.5px ' + SANS;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('载入帧…', W - 50, H - 21);
    }
  }

  // ══════════════════════════════════════════════════════════════
  // 帧图加载（带 LRU 与邻近预取）
  // ══════════════════════════════════════════════════════════════
  const FRAME_CACHE_MAX = 110;

  function ensureFrame(i, cb) {
    if (i < 0 || i >= S.n) return;
    if (S.cache.has(i)) { if (cb) cb(S.cache.get(i)); return; }
    if (S.loading.has(i)) { if (cb) S.loading.get(i).push(cb); return; }
    S.loading.set(i, cb ? [cb] : []);
    const job = S.jobId;
    const img = new Image();
    img.onload = () => {
      if (S.jobId !== job) return;
      S.cache.set(i, img);
      if (S.cache.size > FRAME_CACHE_MAX) {
        let farKey = null, farDist = -1;
        for (const k of S.cache.keys()) {
          const d = Math.abs(k - S.frame);
          if (d > farDist) { farDist = d; farKey = k; }
        }
        if (farKey != null && farKey !== i) S.cache.delete(farKey);
      }
      const cbs = S.loading.get(i) || [];
      S.loading.delete(i);
      for (const f of cbs) { try { if (f) f(img); } catch (_) { /* ignore */ } }
    };
    img.onerror = () => { S.loading.delete(i); };
    img.src = '/api/job/' + job + '/frame/' + i + '.jpg';
  }

  function prefetch(i) {
    for (let k = 1; k <= 6; k++) ensureFrame(i + k, null);
    ensureFrame(i - 1, null);
  }

  // ══════════════════════════════════════════════════════════════
  // 当前帧 / 读数 / 播放
  // ══════════════════════════════════════════════════════════════
  function updateHud() {
    const i = S.frame, sr = S.series;
    const tc = S.t[i];
    const v = (a) => (a && a[i] != null && isFinite(a[i])) ? a[i].toFixed(1) : '—';
    const chip = (col, label, val, unit) =>
      '<span class="hud-chip"><i class="sw" style="background:' + col + '"></i>' +
      label + ' <b>' + val + '</b> ' + unit + '</span>';
    let html = '';
    html += chip(COL.head, '头速', v(sr.vh_curve), '°/s');
    html += chip(COL.eyeL, '左眼速', v(sr.eye.l.vel), '°/s');
    html += chip(COL.eyeR, '右眼速', v(sr.eye.r.vel), '°/s');
    html += chip(COL.head, '头角', v(sr.th_plot), '°');
    html += chip(COL.eyeL, '左眼位', v(sr.eye.l.pos), '°');
    html += chip(COL.eyeR, '右眼位', v(sr.eye.r.pos), '°');
    let sL = false, sR = false;
    for (const s of (sr.saccades.l || [])) if (tc >= s[0] - 1e-6 && tc <= s[1] + 1e-6) sL = true;
    for (const s of (sr.saccades.r || [])) if (tc >= s[0] - 1e-6 && tc <= s[1] + 1e-6) sR = true;
    if (sL) html += '<span class="hud-chip sacc"><b>扫视</b>左眼</span>';
    if (sR) html += '<span class="hud-chip sacc"><b>扫视</b>右眼</span>';
    if (!sL && !sR) html += '<span class="hud-chip idle">当前帧：<b>非扫视段</b></span>';
    $('hud').innerHTML = html;
  }

  function setFrame(i) {
    if (!S.n) return;
    i = Math.max(0, Math.min(S.n - 1, Math.round(i)));
    S.frame = i;
    const sl = $('time-slider');
    if (+sl.value !== i) sl.value = String(i);
    $('tl-time').textContent = (S.t[i] != null ? Number(S.t[i]).toFixed(1) : '—') + ' ms';
    $('tl-frame').textContent = '帧 ' + i + ' / ' + (S.n - 1);
    drawPlots();
    drawQualityPlot();
    updateHud();
    drawOverlay();
    drawEyes();
    drawEye3D();
    ensureEye('l', i);
    ensureEye('r', i);
    prefetchEye(i);
    ensureFrame(i, (img) => {
      if (S.frame === i) { S.lastImg = img; drawOverlay(); }
    });
    prefetch(i);
  }

  function updatePlayIcon() {
    $('ico-play').classList.toggle('hidden', S.playing);
    $('ico-pause').classList.toggle('hidden', !S.playing);
  }

  function togglePlay() {
    if (!S.res) return;
    if (S.playing) { stopPlay(); return; }
    if (S.frame >= S.n - 1) setFrame(0);
    S.playing = true;
    S.playPos = S.frame;
    S.playLast = 0;
    updatePlayIcon();
    requestAnimationFrame(playTick);
  }

  function stopPlay() {
    S.playing = false;
    updatePlayIcon();
  }

  function playTick(ts) {
    if (!S.playing) return;
    if (!S.playLast) S.playLast = ts;
    const dt = Math.min(0.12, Math.max(0, (ts - S.playLast) / 1000));
    S.playLast = ts;
    S.playPos += dt * S.fps * S.speed;
    if (S.playPos >= S.n - 1) {
      setFrame(S.n - 1);
      stopPlay();
      return;
    }
    const nf = Math.floor(S.playPos);
    if (nf !== S.frame) setFrame(nf);
    requestAnimationFrame(playTick);
  }

  // ══════════════════════════════════════════════════════════════
  // 交互绑定
  // ══════════════════════════════════════════════════════════════
  function attachScrub(canvas) {
    let dragging = false;
    const toFrame = (ev) => {
      if (!S.res || !S.mapV) return 0;
      const rect = canvas.getBoundingClientRect();
      const xCss = ev.clientX - rect.left;
      const m = S.mapV.m;
      const innerW = Math.max(1, S.mapV.vw - m.l - m.r);
      const frac = (xCss - m.l) / innerW;
      const t = S.xAxis.lo + frac * (S.xAxis.hi - S.xAxis.lo);
      return Math.round(t / 1000 * S.fps);
    };
    canvas.addEventListener('pointerdown', (e) => {
      if (!S.res) return;
      dragging = true;
      try { canvas.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ }
      if (S.playing) stopPlay();
      setFrame(toFrame(e));
      e.preventDefault();
    });
    canvas.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      setFrame(toFrame(e));
    });
    const up = (e) => {
      if (!dragging) return;
      dragging = false;
      try { canvas.releasePointerCapture(e.pointerId); } catch (_) { /* ignore */ }
    };
    canvas.addEventListener('pointerup', up);
    canvas.addEventListener('pointercancel', up);
  }

  // ══════════════════════════════════════════════════════════════
  // 片段库：把片段预先放进文件夹，页面里选一个直接分析
  // ══════════════════════════════════════════════════════════════
  function fmtSize(b) {
    if (!(b >= 0)) return '';
    if (b >= 1024 * 1024 * 1024) return (b / 1024 / 1024 / 1024).toFixed(2) + ' GB';
    if (b >= 1024 * 1024) return (b / 1024 / 1024).toFixed(1) + ' MB';
    return Math.max(1, Math.round(b / 1024)) + ' KB';
  }

  function libPass(c) {
    const q = (S.libQuery || '').trim().toLowerCase();
    if (q) {
      const hay = (c.rel || c.name || '').toLowerCase();
      if (hay.indexOf(q) < 0) return false;
    }
    if (S.libPatient !== 'all' && String(c.patient) !== String(S.libPatient)) return false;
    if (S.libCanal !== 'all' && (c.canal || '') !== S.libCanal) return false;
    const mk = markOf(c.path);
    if (S.libFilter === 'star' && !mk.star) return false;
    if (S.libFilter === 'unstar' && mk.star) return false;
    if (S.libFilter === 'bad' && !mk.bad) return false;
    return true;
  }

  function renderLibFilterOptions() {
    const psel = $('lib-patient'), csel = $('lib-canal');
    if (!psel || !csel) return;
    const pats = {};
    for (const c of S.libClips) {
      if (c.patient != null) pats[c.patient] = (pats[c.patient] || 0) + 1;
    }
    const keys = Object.keys(pats).sort((a, b) => (+a) - (+b));
    let h1 = '<option value="all">全部病号</option>';
    for (const k of keys) {
      h1 += '<option value="' + k + '">' + String(k).padStart(2, '0') + ' 号（' + pats[k] + '）</option>';
    }
    psel.innerHTML = h1;
    if (S.libPatient !== 'all' && !pats[S.libPatient]) S.libPatient = 'all';
    psel.value = S.libPatient;
    const cans = {};
    for (const c of S.libClips) {
      if (c.canal) cans[c.canal] = (cans[c.canal] || 0) + 1;
    }
    let h2 = '<option value="all">全部方向</option>';
    for (const k of ['LL', 'RL', 'LA', 'RA', 'LP', 'RP']) {
      h2 += '<option value="' + k + '">' + k + '（' + (cans[k] || 0) + '）</option>';
    }
    csel.innerHTML = h2;
    csel.value = S.libCanal;
  }

  const LIB_CHUNK = 120;

  function escHtml(v) {
    return String(v).replace(/[&<>"']/g, (m) => (
      { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[m]));
  }

  function libRowsHtml(arr, from, to, lastDir) {
    const parts = [];
    for (let k = from; k < to; k++) {
      const c = arr[k];
      const rel = c.rel || c.name || '';
      const i = rel.lastIndexOf('/');
      const dir = i >= 0 ? rel.slice(0, i) : '';
      const base = i >= 0 ? rel.slice(i + 1) : rel;
      if (dir !== lastDir) {
        parts.push('<div class="sb-group-h">' + escHtml(dir || '/') + '</div>');
        lastDir = dir;
      }
      const mk = markOf(c.path);
      parts.push(
        '<div class="sb-item' + (S.libActive && c.path === S.libActive ? ' active' : '') +
        (mk.bad ? ' is-bad' : '') +
        '" data-path="' + escHtml(c.path || '') + '" title="' + escHtml(rel) + ' — 点击开始分析">' +
        '<button type="button" class="sb-star' + (mk.star ? ' on' : '') + '" title="' +
        (mk.star ? '取消标记' : '标记该片段') + '">' + (mk.star ? '★' : '☆') + '</button>' +
        '<button type="button" class="sb-bad' + (mk.bad ? ' on' : '') + '" title="' +
        (mk.bad ? '取消异常标记' : '标记为异常（我认为不正常）') + '">⚠</button>' +
        '<div class="sb-main"><span class="sb-name">' + escHtml(base) + '</span>' +
        '<span class="sb-meta"' + (c.canal ? '' : ' style="color:#dc2626"') + '>' +
        escHtml((c.canal || '方向?') + ' · ' + fmtSize(c.size)) +
        (mk.bad ? '<span class="sb-bad-tag">异常</span>' : '') + '</span></div></div>');
    }
    return { html: parts.join(''), lastDir: lastDir };
  }

  // 分段渲染 + 事件委托：一次只铺 120 条 DOM（1107 条全量渲染 + 每条一个监听器会卡）
  function renderLibrary(reset) {
    const list = $('lib-list'), cnt = $('lib-count');
    if (!list) return;
    if (reset || !S.libShown) S.libShown = LIB_CHUNK;
    const all = S.libClips || [];
    const arr = all.filter(libPass);
    if (cnt) {
      cnt.textContent = (!all.length) ? '' : (arr.length === all.length
        ? all.length + ' 个' : arr.length + ' / ' + all.length);
    }
    if (!arr.length) {
      list.innerHTML = '<div class="sb-empty">' + (all.length ? '没有匹配的片段' : '（空）') + '</div>';
      S.libLastDir = null;
      return;
    }
    const shown = Math.min(arr.length, S.libShown);
    const r = libRowsHtml(arr, 0, shown, null);
    S.libLastDir = r.lastDir;
    list.innerHTML = r.html + (arr.length > shown
      ? '<div class="sb-more" id="sb-more">已显示 ' + shown + ' / ' + arr.length + ' · 继续向下滚动加载</div>' : '');
  }

  async function toggleMark(clip, btn, kind) {
    if (!clip.path) return;
    kind = (kind === 'bad') ? 'bad' : 'star';
    const cur = markOf(clip.path);
    cur[kind] = cur[kind] ? 0 : 1;
    if (cur.star || cur.bad) S.marks[clip.path] = { star: cur.star, bad: cur.bad };
    else delete S.marks[clip.path];
    updateLibRowMark(clip.path);
    if (S.libFilter !== 'all') renderLibrary(true);   // 标记/异常筛选下成员会变 → 重列
    try {
      const q = (kind === 'star') ? ('&star=' + cur.star) : ('&bad=' + cur.bad);
      await fetch('/api/mark?path=' + encodeURIComponent(clip.path) + q, { method: 'POST' });
    } catch (err) { /* 网络失败不影响本地状态显示 */ }
  }

  async function loadLibrary() {
    const inp = $('lib-dir'), msg = $('lib-msg');
    if (!inp || !$('lib-list')) return;
    const dir = inp.value.trim();
    msg.textContent = '读取中…';
    let data;
    try {
      const r = await fetch('/api/clips?dir=' + encodeURIComponent(dir));
      data = await r.json().catch(() => ({ error: '服务器响应异常' }));
      if (!r.ok) throw new Error(data.error || ('HTTP ' + r.status));
    } catch (err) {
      msg.textContent = '读取失败：' + (err && err.message ? err.message : err);
      S.libClips = [];
      renderLibrary(true);
      return;
    }
    if (data.dir) {
      inp.value = data.dir;
      try { localStorage.setItem('ihit_lib_dir', data.dir); } catch (e) {}
    }
    if (data.marks) S.marks = data.marks;
    S.libClips = data.clips || [];
    if (!data.exists) {
      msg.textContent = '目录不存在：' + data.dir + '（请先创建该文件夹并把视频片段放进去）';
      renderLibrary(true);
      return;
    }
    if (!data.n) {
      msg.textContent = '目录里还没有视频片段（支持 .mp4 .avi .mkv .mov）';
      renderLibrary(true);
      return;
    }
    msg.textContent = data.dir;
    renderLibFilterOptions();
    renderLibrary(true);
  }

  async function chooseLibraryFolder() {
    const msg = $('lib-msg');
    if (!(window.pywebview && window.pywebview.api &&
          window.pywebview.api.choose_clips_folder)) return;
    try {
      const cur = ($('lib-dir') && $('lib-dir').value.trim()) || '';
      const dir = await window.pywebview.api.choose_clips_folder(cur);
      if (dir) {
        $('lib-dir').value = dir;
        await loadLibrary();
      }
    } catch (err) {
      if (msg) msg.textContent = '选择文件夹失败：' + (err && err.message ? err.message : err);
    }
  }

  function enableDesktopPicker() {
    const btn = $('lib-browse');
    if (btn && window.pywebview && window.pywebview.api &&
        window.pywebview.api.choose_clips_folder) btn.classList.remove('hidden');
  }

  async function startLocalClip(clip) {
    const dir = ($('lib-dir') && $('lib-dir').value.trim()) || '';
    const sel = $('canal-select') ? $('canal-select').value : 'auto';
    if (sel === 'auto' && !clip.canal) {
      showDzError('无法从文件名识别半规管方向（' + clip.rel + '），请在上方手动选择方向后再点片段。');
      $('canal-select').focus();
      return;
    }
    $('dz-error').classList.add('hidden');
    S.libActive = clip.path || '';
    renderLibrary(false);
    if (S.playing) stopPlay();
    showView('processing');
    resetProcUI(clip.rel || clip.name || '');
    const method = ($('method-select') && $('method-select').value) || 'locotrack';
    const preproc = ($('preproc-select') && $('preproc-select').value) || 'none';
    let resp, data;
    try {
      resp = await fetch('/api/analyze_local?dir=' + encodeURIComponent(dir) +
        '&name=' + encodeURIComponent(clip.rel || clip.name || '') +
        '&canal=' + encodeURIComponent(sel) +
        '&method=' + encodeURIComponent(method) +
        '&preproc=' + encodeURIComponent(preproc), { method: 'POST' });
      data = await resp.json().catch(() => ({ error: '服务器响应异常' }));
    } catch (err) {
      procError('启动失败：' + (err && err.message ? err.message : err));
      return;
    }
    if (!resp.ok) { procError(data.error || ('启动失败 HTTP ' + resp.status)); return; }
    attachJob(data.job_id, true);
  }

  function bindEvents() {
    // 上传
    const dz = $('dropzone'), fi = $('file-input');
    dz.addEventListener('click', (e) => {
      if (e.target.closest('select, option, label')) return;
      fi.click();
    });
    dz.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fi.click(); }
    });
    fi.addEventListener('change', () => {
      const f = fi.files && fi.files[0];
      fi.value = '';
      if (f) handleFile(f);
    });
    ['dragenter', 'dragover'].forEach((ev) => {
      dz.addEventListener(ev, (e) => { e.preventDefault(); e.stopPropagation(); dz.classList.add('dragover'); });
    });
    ['dragleave', 'dragend'].forEach((ev) => {
      dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove('dragover'); });
    });
    dz.addEventListener('drop', (e) => {
      e.preventDefault(); e.stopPropagation();
      dz.classList.remove('dragover');
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) handleFile(f);
    });
    window.addEventListener('dragover', (e) => e.preventDefault());
    window.addEventListener('drop', (e) => e.preventDefault());
    if ($('lib-browse')) $('lib-browse').addEventListener('click', chooseLibraryFolder);
    window.addEventListener('pywebviewready', enableDesktopPicker);
    if ($('lib-load')) $('lib-load').addEventListener('click', loadLibrary);
    if ($('lib-dir')) $('lib-dir').addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { e.preventDefault(); loadLibrary(); }
    });
    const lsearch = $('lib-search');
    const runSearch = debounce(() => renderLibrary(true), 120);
    if (lsearch) lsearch.addEventListener('input', (e) => {
      S.libQuery = e.target.value || '';
      if ($('lib-search-clear')) $('lib-search-clear').classList.toggle('hidden', !S.libQuery);
      runSearch();
    });
    if ($('lib-search-clear')) $('lib-search-clear').addEventListener('click', () => {
      const el = $('lib-search');
      S.libQuery = '';
      if (el) { el.value = ''; el.focus(); }
      $('lib-search-clear').classList.add('hidden');
      renderLibrary(true);
    });
    if ($('lib-patient')) $('lib-patient').addEventListener('change', (e) => {
      S.libPatient = e.target.value || 'all';
      renderLibrary(true);
    });
    if ($('lib-canal')) $('lib-canal').addEventListener('change', (e) => {
      S.libCanal = e.target.value || 'all';
      renderLibrary(true);
    });
    if ($('lib-filters')) $('lib-filters').addEventListener('click', (e) => {
      const b = e.target.closest('.sb-chip');
      if (!b) return;
      S.libFilter = b.dataset.f || 'all';
      for (const el of $('lib-filters').querySelectorAll('.sb-chip')) {
        el.classList.toggle('active', el === b);
      }
      renderLibrary(true);
    });
    const llist = $('lib-list');
    if (llist) {
      llist.addEventListener('click', (e) => {
        const st = e.target.closest('.sb-star');
        const bd = e.target.closest('.sb-bad');
        const row = (st || bd) ? (st || bd).closest('.sb-item') : e.target.closest('.sb-item');
        if (!row) return;
        const path = row.dataset.path;
        const clip = (S.libClips || []).find((c) => c.path === path);
        if (!clip) return;
        if (st) { e.stopPropagation(); toggleMark(clip, st, 'star'); return; }
        if (bd) { e.stopPropagation(); toggleMark(clip, bd, 'bad'); return; }
        startLocalClip(clip);
      });
      llist.addEventListener('scroll', () => {
        if (llist.scrollTop + llist.clientHeight < llist.scrollHeight - 320) return;
        const arr = (S.libClips || []).filter(libPass);
        if (S.libShown >= arr.length) return;
        const from = S.libShown;
        const to = Math.min(arr.length, from + LIB_CHUNK);
        const r = libRowsHtml(arr, from, to, S.libLastDir);
        S.libLastDir = r.lastDir;
        S.libShown = to;
        const more = $('sb-more');
        if (more) {
          more.insertAdjacentHTML('beforebegin', r.html);
          if (to >= arr.length) more.remove();
          else more.textContent = '已显示 ' + to + ' / ' + arr.length + ' · 继续向下滚动加载';
        } else {
          llist.insertAdjacentHTML('beforeend', r.html);
        }
      });
    }

    // 结果页控件
    $('btn-play').addEventListener('click', togglePlay);
    $('btn-prev').addEventListener('click', () => { if (S.playing) stopPlay(); setFrame(S.frame - 1); });
    $('btn-next').addEventListener('click', () => { if (S.playing) stopPlay(); setFrame(S.frame + 1); });
    $('speed-select').addEventListener('change', (e) => { S.speed = parseFloat(e.target.value) || 0.1; });
    $('chk-landmarks').addEventListener('change', (e) => { S.showLandmarks = e.target.checked; drawOverlay(); });
    if ($('chk-quality')) $('chk-quality').addEventListener('change', (e) => {
      const p = $('quality-panel');
      if (!p) return;
      p.classList.toggle('hidden', !e.target.checked);
      if (e.target.checked) drawQualityPlot();
    });
    $('chk-traj').addEventListener('change', (e) => { S.showTraj = e.target.checked; drawOverlay(); });
    $('chk-eye-marks').addEventListener('change', (e) => { S.showEyeMarks = e.target.checked; drawEyes(); });
    if ($('chk-eye-smooth')) $('chk-eye-smooth').addEventListener('change', (e) => { S.showEyeSmooth = e.target.checked; drawEyes(); });
    if ($('chk-eye-arc')) $('chk-eye-arc').addEventListener('change', (e) => {
      S.showEyeArc = e.target.checked;
      if (S.showEyeArc) { ensureArcTrack('l'); ensureArcTrack('r'); }
      drawEyes();
    });
    if ($('chk-eye-enh')) $('chk-eye-enh').addEventListener('change', (e) => {
      S.showEyeEnh = e.target.checked;
      for (const sd of ['l', 'r']) {
        const st = S.eye[sd];
        if (st) { st.cache.clear(); st.loading.clear(); st.bad.clear(); }
      }
      drawEyes();
      ensureEye('l', S.frame); ensureEye('r', S.frame); prefetchEye(S.frame);
    });
    $('eye-mode-select').addEventListener('change', (e) => {
      if (S.playing) stopPlay();
      applyEyeMode(e.target.value);
      setFrame(S.frame);
    });
    for (const sd of ['l', 'r']) {
      $('eye-' + sd + '-save').addEventListener('click', () => saveEyeFrame(sd));
    }
    $('time-slider').addEventListener('input', (e) => {
      if (S.playing) stopPlay();
      setFrame(+e.target.value);
    });

    const resetAll = () => {
      if (S.playing) stopPlay();
      if (S.pollTimer) { clearTimeout(S.pollTimer); S.pollTimer = null; }
      S.jobId = null; S.res = null; S.series = null; S.summary = null; S.ov = null;
      S.eyes = null; S.eye = { l: emptyEye(), r: emptyEye() };
      S.modes = null; S.eyeModeKey = 'orbit';
      S.cache.clear(); S.loading.clear(); S.lastImg = null; S.staticLayer = null;
      history.replaceState(null, '', location.pathname);
      $('dz-error').classList.add('hidden');
      $('dropzone').classList.remove('dragover');
      showView('upload');
      loadLibrary();
    };
    if ($('btn-mark-bad')) $('btn-mark-bad').addEventListener('click', async () => {
      const p = S.sourcePath;
      if (!p) return;
      const cur = markOf(p);
      cur.bad = cur.bad ? 0 : 1;
      if (cur.star || cur.bad) S.marks[p] = { star: cur.star, bad: cur.bad };
      else delete S.marks[p];
      syncMarkBadBtn();
      updateLibRowMark(p);
      if (S.libFilter !== 'all') renderLibrary(true);
      try {
        await fetch('/api/mark?path=' + encodeURIComponent(p) + '&bad=' + cur.bad, { method: 'POST' });
      } catch (err) { /* 网络失败不影响本地显示 */ }
    });
    $('btn-reset').addEventListener('click', resetAll);
    $('btn-proc-back').addEventListener('click', resetAll);

    attachScrub($('plot-v'));
    attachScrub($('plot-p'));

    // 键盘
    document.addEventListener('keydown', (e) => {
      if (!S.res || $('view-result').classList.contains('hidden')) return;
      const tag = (e.target && e.target.tagName || '').toLowerCase();
      if (tag === 'select' || tag === 'textarea' || tag === 'input') return;
      if (e.key === ' ') {
        if (tag === 'button') return;
        e.preventDefault(); togglePlay();
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault(); if (S.playing) stopPlay();
        setFrame(S.frame - (e.shiftKey ? 10 : 1));
      } else if (e.key === 'ArrowRight') {
        e.preventDefault(); if (S.playing) stopPlay();
        setFrame(S.frame + (e.shiftKey ? 10 : 1));
      } else if (e.key === 'Home') {
        e.preventDefault(); if (S.playing) stopPlay(); setFrame(0);
      } else if (e.key === 'End') {
        e.preventDefault(); if (S.playing) stopPlay(); setFrame(S.n - 1);
      }
    });

    // 尺寸变化
    window.addEventListener('resize', debounce(() => {
      if (!S.res || $('view-result').classList.contains('hidden')) return;
      layoutCanvases();
      drawPlots();
      if (qualityVisible()) drawQualityPlot();
      drawOverlay();
      drawEyes();
      drawEye3D();
    }, 120));
  }

  // ══════════════════════════════════════════════════════════════
  // 引擎状态 / 启动
  // ══════════════════════════════════════════════════════════════
  function applyMethodAvailability(m, device) {
    const sel = $('method-select');
    if (!sel || !m) return;
    const ok = !!m.locotrack;
    const opt = sel.querySelector('option[value="locotrack"]');
    if (opt) {
      opt.disabled = !ok;
      const dev = device ? String(device).toUpperCase() : '';
      opt.textContent = ok
        ? ('LocoTrack' + (dev ? ' · ' + dev : '') + '（默认，与验证口径一致）')
        : 'LocoTrack（不可用：缺少 torch 或权重）';
    }
    if (!ok && sel.value === 'locotrack') sel.value = 'mediapipe';
  }

  async function pollEngine() {
    const chip = $('engine-chip');
    try {
      const r = await fetch('/api/engine');
      const j = await r.json();
      if (j.engine_ready) {
        chip.textContent = '引擎就绪';
        chip.className = 'chip chip-ok';
        applyMethodAvailability(j.methods, j.locotrack_device);
        return;
      }
      if (j.error) {
        chip.textContent = '引擎异常';
        chip.className = 'chip chip-warm';
        chip.title = String(j.error);
        return;
      }
      chip.textContent = j.engine_warming ? '引擎预热中…' : '引擎未就绪';
      chip.className = 'chip chip-warm';
    } catch (err) {
      chip.textContent = '服务未连接';
      chip.className = 'chip chip-warm';
    }
    setTimeout(pollEngine, 1500);
  }

  function boot() {
    bindEvents();
    enableDesktopPicker();
    showView('upload');
    pollEngine();
    try {
      const saved = localStorage.getItem('ihit_lib_dir');
      if (saved && $('lib-dir')) $('lib-dir').value = saved;
    } catch (e) {}
    if ($('lib-dir')) loadLibrary();
    const job = new URLSearchParams(location.search).get('job');
    if (job && /^[0-9a-f]{6,}$/.test(job)) {
      attachJob(job, false);
    }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
