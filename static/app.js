/* Aurora — Frontend Application Logic */
(() => {
  'use strict';

  const LAYER_META = {
    ndmi: {
      title: 'NDMI — влажность растительности',
      desc: 'Ранний индикатор водного стресса (Sentinel-2 B8A/B11)',
      min: -0.10,
      max: 0.50,
      minLabel: '-0.10',
      maxLabel: '+0.50',
      gradient: 'linear-gradient(90deg, #92400e 0%, #d97706 28%, #14b8a6 62%, #0ea5e9 85%, #1d4ed8 100%)',
      format: (v) => (v == null ? '—' : `${v >= 0 ? '+' : ''}${v.toFixed(2)}`),
    },
    ndvi: {
      title: 'NDVI — здоровье и биомасса растений',
      desc: 'Классический индекс вегетации (Sentinel-2 B8/B4)',
      min: 0.10,
      max: 0.85,
      minLabel: '0.10',
      maxLabel: '0.85',
      gradient: 'linear-gradient(90deg, #be123c 0%, #f59e0b 40%, #84cc16 70%, #10b981 100%)',
      format: (v) => (v == null ? '—' : v.toFixed(2)),
    },
    lst: {
      title: 'LST — температура поверхности',
      desc: 'Индикатор перегрева и закрытия устьиц (Landsat / Sentinel-3)',
      min: 15,
      max: 50,
      minLabel: '15 °C',
      maxLabel: '50 °C',
      gradient: 'linear-gradient(90deg, #2563eb 0%, #22d3ee 30%, #facc15 62%, #f97316 82%, #e11d48 100%)',
      format: (v) => (v == null ? '—' : `${v.toFixed(1)}°`),
    },
    risk: {
      title: 'AI Drought Risk — прогноз засухи (14–30 дн.)',
      desc: 'Вероятность падения VHI < 40 по модели GradientBoosting',
      min: 0,
      max: 100,
      minLabel: '0%',
      maxLabel: '100%',
      gradient: 'linear-gradient(90deg, #10b981 0%, #84cc16 32%, #f59e0b 58%, #f43f5e 100%)',
      format: (v) => (v == null ? '—' : `${Math.round(v)}%`),
    },
  };

  const CROP_NORMS = {
    wheat: 120,
    corn: 160,
    cotton: 180,
    rice: 450,
  };

  const RISK_COLORS = {
    low: '#10b981',
    medium: '#f59e0b',
    high: '#f43f5e',
  };

  const state = {
    layer: 'ndmi',
    base: 'dark',
    date: null,
    regions: [],
    fields: [],
    selectedRegionId: null,
    selectedFieldId: null,
    xaiMode: 'local',
    lastPrediction: null,
    simCrop: 'wheat',
    simOptimalMm: 120,
    simReqId: 0,
    predReqId: 0,
    map: null,
    baseTiles: {},
    regionLayers: new Map(),
    labelMarkers: new Map(),
    pulseMarkers: [],
    fieldLayers: new Map(),
    indicesChart: null,
    twinChart: null,
    toastTimer: null,
    simDebounce: null,
    modelInfo: null,
  };

  /* ---------- Utilities ---------- */
  const $ = (id) => document.getElementById(id);

  function showToast(message) {
    const el = $('toast');
    const msg = $('toast-msg');
    if (!el || !msg) return;
    msg.textContent = message;
    el.classList.remove('hidden');
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => el.classList.add('hidden'), 4500);
  }

  async function api(url, options = {}) {
    const res = await fetch(url, {
      headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
      ...options,
    });
    if (!res.ok) {
      let detail = `Ошибка ${res.status}`;
      try {
        const data = await res.json();
        if (data && data.detail) detail = String(data.detail);
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  function formatDateRu(iso) {
    if (!iso) return '—';
    const [y, m, d] = iso.split('-');
    return `${d}.${m}.${y}`;
  }

  function formatShortDateRu(iso) {
    if (!iso) return '';
    const [, m, d] = iso.split('-');
    return `${d}.${m}`;
  }

  const nfMoney = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 0 });
  const nfNum1 = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 1 });

  function formatTenge(val) {
    if (val == null || Number.isNaN(val)) return '—';
    const abs = Math.abs(val);
    const sign = val < 0 ? '−' : '';
    if (abs >= 1e9) return `${sign}${nfNum1.format(abs / 1e9)} млрд ₸`;
    if (abs >= 1e6) return `${sign}${nfNum1.format(abs / 1e6)} млн ₸`;
    return `${sign}${nfMoney.format(Math.round(abs))} ₸`;
  }

  function lerpHex(c1, c2, t) {
    const a = parseInt(c1.slice(1), 16);
    const b = parseInt(c2.slice(1), 16);
    const r = Math.round(((a >> 16) & 255) + (((b >> 16) & 255) - ((a >> 16) & 255)) * t);
    const g = Math.round(((a >> 8) & 255) + (((b >> 8) & 255) - ((a >> 8) & 255)) * t);
    const bl = Math.round((a & 255) + ((b & 255) - (a & 255)) * t);
    return `rgb(${r}, ${g}, ${bl})`;
  }

  function sampleStops(stops, t) {
    const clamped = Math.max(0, Math.min(1, t));
    for (let i = 0; i < stops.length - 1; i++) {
      const [p1, c1] = stops[i];
      const [p2, c2] = stops[i + 1];
      if (clamped >= p1 && clamped <= p2) {
        const localT = (clamped - p1) / (p2 - p1 || 1);
        return lerpHex(c1, c2, localT);
      }
    }
    return stops[stops.length - 1][1];
  }

  function getLayerColor(layer, value) {
    if (value == null) return '#334155';
    const meta = LAYER_META[layer];
    const t = (value - meta.min) / (meta.max - meta.min);
    if (layer === 'ndmi') {
      return sampleStops([[0, '#92400e'], [0.28, '#d97706'], [0.62, '#14b8a6'], [0.85, '#0ea5e9'], [1, '#1d4ed8']], t);
    }
    if (layer === 'ndvi') {
      return sampleStops([[0, '#be123c'], [0.4, '#f59e0b'], [0.7, '#84cc16'], [1, '#10b981']], t);
    }
    if (layer === 'lst') {
      return sampleStops([[0, '#2563eb'], [0.3, '#22d3ee'], [0.62, '#facc15'], [0.82, '#f97316'], [1, '#e11d48']], t);
    }
    return sampleStops([[0, '#10b981'], [0.35, '#84cc16'], [0.58, '#f59e0b'], [1, '#f43f5e']], t);
  }

  function getMetricValue(entity, layer) {
    if (layer === 'risk') return entity.risk_prob;
    return entity[layer];
  }

  function animateValue(el, toVal, formatter, duration = 260) {
    if (!el || toVal == null || Number.isNaN(toVal)) return;
    if (el._rafId) cancelAnimationFrame(el._rafId);
    const fromVal = Number(el.dataset.numVal);
    if (!Number.isFinite(fromVal) || Math.abs(toVal - fromVal) < 0.01) {
      el.textContent = formatter(toVal);
      el.dataset.numVal = String(toVal);
      return;
    }
    const start = performance.now();
    const diff = toVal - fromVal;
    const step = (now) => {
      const p = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - p, 3);
      const current = fromVal + diff * eased;
      el.textContent = formatter(current);
      if (p < 1) el._rafId = requestAnimationFrame(step);
      else {
        el.dataset.numVal = String(toVal);
        el._rafId = null;
      }
    };
    el._rafId = requestAnimationFrame(step);
  }

  /* ---------- Navbar & Modal ---------- */
  function initNavigation() {
    const menuBtn = $('mobile-menu-btn');
    const menu = $('mobile-menu');
    const iconOpen = $('menu-icon-open');
    const iconClose = $('menu-icon-close');

    const toggleMenu = (forceClose = false) => {
      const isHidden = menu.classList.contains('hidden');
      const open = forceClose ? false : isHidden;
      menu.classList.toggle('hidden', !open);
      iconOpen.classList.toggle('hidden', open);
      iconClose.classList.toggle('hidden', !open);
      menuBtn.setAttribute('aria-expanded', String(open));
    };

    menuBtn?.addEventListener('click', () => toggleMenu());
    document.querySelectorAll('.mobile-nav-link').forEach((link) => {
      link.addEventListener('click', () => toggleMenu(true));
    });

    // Architecture modal
    const modal = $('arch-modal');
    const openBtn = $('open-arch-modal');
    const closeBtn = $('close-arch-modal');

    const openModal = () => {
      modal.classList.remove('hidden');
      modal.classList.add('flex');
      document.body.style.overflow = 'hidden';
    };
    const closeModal = () => {
      modal.classList.add('hidden');
      modal.classList.remove('flex');
      document.body.style.overflow = '';
    };

    openBtn?.addEventListener('click', openModal);
    closeBtn?.addEventListener('click', closeModal);
    modal?.addEventListener('click', (e) => {
      if (e.target === modal) closeModal();
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && modal && !modal.classList.contains('hidden')) closeModal();
    });
  }

  /* ---------- Model Info ---------- */
  async function initModelInfo() {
    try {
      const info = await api('/api/model-info');
      state.modelInfo = info;
      const m = info.metrics;
      const dc = m.drought_clf;
      const yr = m.yield_reg;
      const fc = m.forecast_reg;
      const tw = m.twin_reg;

      $('hero-f1').textContent = dc.f1.toFixed(2);
      $('hero-auc').textContent = dc.roc_auc.toFixed(2);

      const list = $('metrics-list');
      const rows = [
        { name: 'Классификатор засухи (GBC)', val: `F1 ${dc.f1.toFixed(3)} · AUC ${dc.roc_auc.toFixed(3)}`, color: 'text-emerald-300' },
        { name: 'Потери урожая FAO-33 (RF)', val: `R² ${yr.r2.toFixed(3)} · MAE ${yr.mae.toFixed(1)} п.п.`, color: 'text-cyan-300' },
        { name: 'Прогноз на 30 дн. (RF Multi)', val: `R² VHI ${fc.r2_vhi.toFixed(3)} · NDMI ${fc.r2_ndmi.toFixed(3)}`, color: 'text-indigo-300' },
        { name: 'Цифровой двойник (HistGB mono)', val: `R² ${tw.r2.toFixed(3)} · MAE ${tw.mae.toFixed(2)} п.п.`, color: 'text-amber-300' },
      ];
      list.innerHTML = rows
        .map(
          (r) => `
          <div class="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-white/10 bg-white/[0.03] px-3.5 py-2.5">
            <span class="text-slate-300">${r.name}</span>
            <span class="font-mono font-semibold ${r.color}">${r.val}</span>
          </div>`
        )
        .join('') + `
        <div class="pt-1 text-[11px] text-slate-400">
          Выборка: <span class="font-mono text-slate-200">${info.dataset_stats.total_rows.toLocaleString('ru-RU')}</span> недельных наблюдений + <span class="font-mono text-slate-200">${info.dataset_stats.twin_rows.toLocaleString('ru-RU')}</span> окон симулятора · бандл <span class="font-mono text-slate-200">${info.model_bundle_size_mb} МБ</span>.
        </div>`;
    } catch (err) {
      showToast(`Не удалось загрузить метрики модели: ${err.message}`);
    }
  }

  /* ---------- Leaflet Map ---------- */
  function initMap() {
    if (state.map) return;
    state.map = L.map('aurora-map', {
      center: [47.5, 70.5],
      zoom: 5,
      minZoom: 4,
      maxZoom: 13,
      zoomControl: true,
      preferCanvas: true,
    });

    state.baseTiles.dark = L.layerGroup([
      L.tileLayer('https://services.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}', {
        attribution: 'Tiles &copy; Esri',
        maxNativeZoom: 16,
        maxZoom: 18,
        opacity: 0.65,
      }),
      L.tileLayer('https://services.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}', {
        maxNativeZoom: 16,
        maxZoom: 18,
        opacity: 0.85,
        zIndex: 2,
      }),
    ]);
    state.baseTiles.sat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
      attribution: 'Tiles &copy; Esri',
      maxNativeZoom: 17,
      maxZoom: 18,
    });
    state.baseTiles.dark.addTo(state.map);

    state.map.on('zoomend', updateFieldVisibility);
    $('reset-zoom-btn')?.addEventListener('click', () => {
      state.map.flyTo([47.5, 70.5], 5, { duration: 0.7 });
    });

    window.addEventListener('resize', () => {
      if (state.map) state.map.invalidateSize();
    });
    setTimeout(() => state.map && state.map.invalidateSize(), 250);
  }

  function updateLegend() {
    const meta = LAYER_META[state.layer];
    $('legend-title').textContent = meta.title;
    $('legend-desc').textContent = meta.desc;
    $('legend-min').textContent = meta.minLabel;
    $('legend-max').textContent = meta.maxLabel;
    $('legend-gradient').style.background = meta.gradient;
  }

  function updateFieldVisibility() {
    if (!state.map) return;
    const zoom = state.map.getZoom();
    const showFields = zoom >= 7;
    state.fieldLayers.forEach((poly) => {
      if (showFields) {
        if (!state.map.hasLayer(poly)) poly.addTo(state.map);
      } else if (state.map.hasLayer(poly)) {
        state.map.removeLayer(poly);
      }
    });
    // Reduce region fill opacity when zoomed in to inspect fields
    state.regionLayers.forEach((poly, rid) => {
      const selected = rid === state.selectedRegionId;
      poly.setStyle({
        fillOpacity: showFields ? (selected ? 0.14 : 0.1) : (selected ? 0.56 : 0.42),
      });
    });
  }

  function drawMapData() {
    // Clear existing layers
    state.regionLayers.forEach((l) => state.map.removeLayer(l));
    state.labelMarkers.forEach((m) => state.map.removeLayer(m));
    state.pulseMarkers.forEach((m) => state.map.removeLayer(m));
    state.fieldLayers.forEach((l) => state.map.removeLayer(l));
    state.regionLayers.clear();
    state.labelMarkers.clear();
    state.pulseMarkers = [];
    state.fieldLayers.clear();

    const meta = LAYER_META[state.layer];
    const showFields = state.map.getZoom() >= 7;

    state.regions.forEach((reg) => {
      const val = getMetricValue(reg, state.layer);
      const color = getLayerColor(state.layer, val);
      const isSelected = reg.id === state.selectedRegionId;

      const poly = L.polygon(reg.polygon, {
        color: isSelected ? '#38bdf8' : color,
        weight: isSelected ? 2.5 : 1.4,
        opacity: isSelected ? 0.95 : 0.85,
        fillColor: color,
        fillOpacity: showFields ? (isSelected ? 0.14 : 0.1) : (isSelected ? 0.56 : 0.42),
      }).addTo(state.map);

      poly.bindTooltip(
        `<div class="text-xs">
          <div class="font-semibold text-white">${reg.name}</div>
          <div class="mt-0.5 text-slate-300">Культура: ${reg.main_crop_ru}</div>
          <div class="mt-1 font-mono text-cyan-300">NDMI ${reg.ndmi.toFixed(2)} · NDVI ${reg.ndvi.toFixed(2)} · LST ${reg.lst.toFixed(1)}°</div>
          <div class="font-mono font-semibold" style="color:${RISK_COLORS[reg.risk_level]}">Риск засухи: ${reg.risk_prob.toFixed(1)}%</div>
        </div>`,
        { sticky: true, className: 'aurora-tooltip', direction: 'top' }
      );

      poly.on('click', () => selectRegion(reg.id, true));
      poly.on('mouseover', () => {
        if (reg.id !== state.selectedRegionId) poly.setStyle({ weight: 2.3, color: '#e2e8f0' });
      });
      poly.on('mouseout', () => {
        const sel = reg.id === state.selectedRegionId;
        const c = getLayerColor(state.layer, getMetricValue(reg, state.layer));
        poly.setStyle({ weight: sel ? 2.5 : 1.4, color: sel ? '#38bdf8' : c });
      });

      state.regionLayers.set(reg.id, poly);

      // Pulsing ring for critical risk regions
      if (reg.risk_level === 'high') {
        const pulse = L.marker(reg.label, {
          icon: L.divIcon({
            className: 'pulse-marker',
            html: '<div class="pulse-ring"></div>',
            iconSize: [0, 0],
          }),
          interactive: false,
        }).addTo(state.map);
        state.pulseMarkers.push(pulse);
      }

      // Label marker
      const marker = L.marker(reg.label, {
        icon: L.divIcon({
          className: 'region-label-marker',
          html: `<div class="region-badge ${isSelected ? 'selected' : ''}" data-region="${reg.id}">
            <span class="rb-name">${reg.short_name}</span>
            <span class="rb-val" style="color:${color}">${meta.format(val)}</span>
          </div>`,
          iconSize: [0, 0],
        }),
      }).addTo(state.map);
      marker.on('click', () => selectRegion(reg.id, true));
      state.labelMarkers.set(reg.id, marker);
    });

    state.fields.forEach((f) => {
      const val = getMetricValue(f, state.layer);
      const color = getLayerColor(state.layer, val);
      const isSelected = f.id === state.selectedFieldId;

      const fPoly = L.polygon(f.polygon, {
        color: isSelected ? '#ffffff' : color,
        weight: isSelected ? 2.5 : 1.2,
        fillColor: color,
        fillOpacity: isSelected ? 0.8 : 0.65,
      });

      fPoly.bindTooltip(
        `<div class="text-xs">
          <div class="font-semibold text-white">Поле ${f.id.split('-').pop()} · ${f.crop_ru}</div>
          <div class="text-slate-300">${f.area_ha.toFixed(0)} га</div>
          <div class="mt-0.5 font-mono text-cyan-300">NDMI ${f.ndmi.toFixed(2)} · LST ${f.lst.toFixed(1)}°</div>
          <div class="font-mono font-semibold" style="color:${RISK_COLORS[f.risk_level]}">Риск: ${f.risk_prob.toFixed(1)}%</div>
        </div>`,
        { sticky: true, className: 'aurora-tooltip', direction: 'top' }
      );
      fPoly.on('click', (e) => {
        L.DomEvent.stopPropagation(e);
        selectField(f.region_id, f.id);
      });

      if (showFields) fPoly.addTo(state.map);
      state.fieldLayers.set(f.id, fPoly);
    });

    renderRegionChips();
    updateLegend();
  }

  function restyleLayer() {
    const meta = LAYER_META[state.layer];
    const showFields = state.map && state.map.getZoom() >= 7;

    state.regions.forEach((reg) => {
      const val = getMetricValue(reg, state.layer);
      const color = getLayerColor(state.layer, val);
      const sel = reg.id === state.selectedRegionId;
      const poly = state.regionLayers.get(reg.id);
      if (poly) {
        poly.setStyle({
          color: sel ? '#38bdf8' : color,
          weight: sel ? 2.5 : 1.4,
          fillColor: color,
          fillOpacity: showFields ? (sel ? 0.14 : 0.1) : (sel ? 0.56 : 0.42),
        });
      }
      const marker = state.labelMarkers.get(reg.id);
      if (marker) {
        marker.setIcon(
          L.divIcon({
            className: 'region-label-marker',
            html: `<div class="region-badge ${sel ? 'selected' : ''}" data-region="${reg.id}">
              <span class="rb-name">${reg.short_name}</span>
              <span class="rb-val" style="color:${color}">${meta.format(val)}</span>
            </div>`,
            iconSize: [0, 0],
          })
        );
      }
    });

    state.fields.forEach((f) => {
      const val = getMetricValue(f, state.layer);
      const color = getLayerColor(state.layer, val);
      const sel = f.id === state.selectedFieldId;
      const poly = state.fieldLayers.get(f.id);
      if (poly) {
        poly.setStyle({
          color: sel ? '#ffffff' : color,
          weight: sel ? 2.5 : 1.2,
          fillColor: color,
          fillOpacity: sel ? 0.8 : 0.65,
        });
      }
    });

    updateLegend();
  }

  function renderRegionChips() {
    const container = $('region-chips');
    if (!container) return;
    container.innerHTML = state.regions
      .map((r) => {
        const active = r.id === state.selectedRegionId;
        const dotColor = RISK_COLORS[r.risk_level];
        return `<button type="button" data-chip="${r.id}" class="inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-[11px] font-medium transition ${
          active
            ? 'border-cyan-400/70 bg-cyan-500/15 text-white shadow-[0_0_14px_-4px_rgba(34,211,238,0.65)]'
            : 'border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/10 hover:text-white'
        }">
          <span class="h-2 w-2 rounded-full" style="background:${dotColor};box-shadow:0 0 6px ${dotColor}"></span>
          <span>${r.short_name}</span>
          <span class="font-mono text-[10px] text-slate-400">${Math.round(r.risk_prob)}%</span>
        </button>`;
      })
      .join('');
    container.querySelectorAll('[data-chip]').forEach((btn) => {
      btn.addEventListener('click', () => selectRegion(btn.dataset.chip, true));
    });
  }

  function syncSimulatorRegionDropdown() {
    const sel = $('sim-region');
    if (!sel) return;
    if (sel.options.length !== state.regions.length) {
      sel.innerHTML = state.regions
        .map((r) => `<option value="${r.id}">${r.name}</option>`)
        .join('');
    }
    if (state.selectedRegionId) sel.value = state.selectedRegionId;
  }

  async function loadRegions(dateStr = null, autoSelect = false) {
    try {
      const qs = dateStr ? `?date=${encodeURIComponent(dateStr)}` : '';
      const data = await api(`/api/regions${qs}`);
      state.date = data.date;
      state.regions = data.regions;
      state.fields = data.fields;

      // Populate date select once
      const dateSel = $('date-select');
      if (dateSel && dateSel.options.length === 0) {
        dateSel.innerHTML = data.available_dates
          .map((d) => `<option value="${d}">${formatDateRu(d)}</option>`)
          .join('');
      }
      if (dateSel) dateSel.value = data.date;

      if (autoSelect && !state.selectedRegionId && state.regions.length > 0) {
        const highest = [...state.regions].sort((a, b) => b.risk_prob - a.risk_prob)[0];
        state.selectedRegionId = highest.id;
        state.simCrop = highest.main_crop;
      }

      drawMapData();
      syncSimulatorRegionDropdown();

      if (state.selectedRegionId) {
        await loadPrediction(state.selectedRegionId, state.selectedFieldId);
        if (autoSelect) {
          updateCropButtons(state.simCrop);
          updateNormMarker();
          scheduleSimulation(0);
        } else {
          scheduleSimulation(50);
        }
      }
    } catch (err) {
      showToast(`Ошибка загрузки регионов: ${err.message}`);
    }
  }

  async function selectRegion(regionId, fly = false) {
    state.selectedRegionId = regionId;
    state.selectedFieldId = null;
    const reg = state.regions.find((r) => r.id === regionId);
    if (fly && reg && state.map) {
      state.map.flyTo(reg.center, 9, { duration: 0.75 });
    }
    restyleLayer();
    renderRegionChips();
    syncSimulatorRegionDropdown();
    if (reg) {
      state.simCrop = reg.main_crop;
      updateCropButtons(state.simCrop);
      updateNormMarker();
    }
    await loadPrediction(regionId, null);
    scheduleSimulation(0);
  }

  async function selectField(regionId, fieldId) {
    state.selectedRegionId = regionId;
    state.selectedFieldId = fieldId;
    const f = state.fields.find((x) => x.id === fieldId);
    restyleLayer();
    renderRegionChips();
    syncSimulatorRegionDropdown();
    if (f) {
      state.simCrop = f.crop;
      updateCropButtons(state.simCrop);
      updateNormMarker();
    }
    await loadPrediction(regionId, fieldId);
    scheduleSimulation(0);
  }

  /* ---------- AI Prediction Panel & XAI ---------- */
  async function loadPrediction(regionId, fieldId = null) {
    const reqId = ++state.predReqId;
    const overlay = $('panel-loading');
    overlay?.classList.remove('hidden');
    overlay?.classList.add('flex');

    try {
      const pred = await api('/api/predict', {
        method: 'POST',
        body: JSON.stringify({
          region_id: regionId,
          field_id: fieldId,
          date: state.date,
        }),
      });
      if (reqId !== state.predReqId) return;
      state.lastPrediction = pred;
      renderPanel(pred);
      renderIndicesChart(pred);
    } catch (err) {
      showToast(`Ошибка расчёта прогноза: ${err.message}`);
    } finally {
      if (reqId === state.predReqId) {
        overlay?.classList.add('hidden');
        overlay?.classList.remove('flex');
      }
    }
  }

  function renderPanel(p) {
    const color = RISK_COLORS[p.risk_level] || '#10b981';

    $('panel-title').textContent = p.title;
    $('panel-subtitle').textContent = `${p.crop_ru} · ${p.irrigated ? 'орошаемое земледелие' : 'богарное земледелие'}`;
    $('panel-date').textContent = formatDateRu(p.meta.as_of);

    const badge = $('panel-badge');
    badge.textContent = p.risk_level_ru;
    badge.style.borderColor = `${color}66`;
    badge.style.backgroundColor = `${color}22`;
    badge.style.color = color;

    $('back-region-btn').classList.toggle('hidden', !p.field_id);

    // SVG Ring Gauge
    const arc = $('gauge-arc');
    const circumference = 2 * Math.PI * 50; // 314.16
    const offset = circumference * (1 - Math.max(0, Math.min(100, p.drought_probability)) / 100);
    arc.style.strokeDashoffset = String(offset);
    arc.style.stroke = color;
    animateValue($('gauge-prob'), p.drought_probability, (v) => `${Math.round(v)}%`);

    $('kpi-vhi').textContent = p.vhi.toFixed(0);
    $('kpi-vhi-fc').textContent = p.vhi_forecast_30d.toFixed(0);
    $('kpi-loss').textContent = `${p.yield_loss_pct.toFixed(1)}%`;
    $('kpi-money').textContent = p.financial_risk_mln_tenge >= 1000
      ? `${(p.financial_risk_mln_tenge / 1000).toFixed(2)} млрд ₸`
      : `${p.financial_risk_mln_tenge.toFixed(1)} млн ₸`;
    $('kpi-area').textContent = `${nfMoney.format(Math.round(p.area_ha))} га`;

    $('idx-ndmi').textContent = `${p.ndmi >= 0 ? '+' : ''}${p.ndmi.toFixed(2)}`;
    $('idx-ndvi').textContent = p.ndvi.toFixed(2);
    $('idx-lst').textContent = `${p.lst.toFixed(1)} °C`;
    $('panel-rec').textContent = p.recommendation;
    $('chart-target-label').textContent = p.title;

    renderXai();
  }

  function renderXai() {
    const container = $('xai-bars');
    if (!container || !state.lastPrediction) return;
    const items = state.xaiMode === 'local'
      ? state.lastPrediction.xai.local
      : state.lastPrediction.xai.global;

    container.innerHTML = items
      .slice(0, 5)
      .map((item) => {
        const isUp = item.direction === 'up';
        const isGlobal = state.xaiMode === 'global';
        const barColor = isGlobal
          ? 'linear-gradient(90deg, #0ea5e9, #10b981)'
          : isUp
            ? 'linear-gradient(90deg, #f59e0b, #f43f5e)'
            : 'linear-gradient(90deg, #059669, #10b981)';
        const arrowHtml = isGlobal
          ? ''
          : isUp
            ? '<span class="text-rose-400">↑ повышает</span>'
            : '<span class="text-emerald-400">↓ снижает</span>';
        const subText = isGlobal ? '' : `<div class="mt-0.5 text-[10px] text-slate-400">${item.value_text}</div>`;

        return `<div>
          <div class="mb-1 flex items-baseline justify-between gap-2 text-xs">
            <span class="truncate text-slate-200">${item.short_label}</span>
            <span class="flex shrink-0 items-center gap-2 font-mono text-[11px]">
              ${arrowHtml}
              <span class="font-semibold text-white">${item.share_pct.toFixed(1)}%</span>
            </span>
          </div>
          <div class="h-2 w-full overflow-hidden rounded-full bg-white/10">
            <div class="h-full rounded-full transition-all duration-500" style="width:${Math.max(2, Math.min(100, item.share_pct))}%; background:${barColor}"></div>
          </div>
          ${subText}
        </div>`;
      })
      .join('');
  }

  /* ---------- Dynamics & Forecast Chart ---------- */
  const forecastDividerPlugin = {
    id: 'forecastDivider',
    afterDatasetsDraw(chart, args, pluginOptions) {
      const idx = pluginOptions?.splitIndex;
      if (idx == null || idx < 0) return;
      const xScale = chart.scales.x;
      const yScale = chart.scales.y;
      if (!xScale || !yScale) return;
      const x = xScale.getPixelForValue(idx);
      const ctx = chart.ctx;
      ctx.save();
      ctx.beginPath();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = 'rgba(226, 232, 240, 0.35)';
      ctx.lineWidth = 1.25;
      ctx.moveTo(x, yScale.top);
      ctx.lineTo(x, yScale.bottom);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(226, 232, 240, 0.78)';
      ctx.font = '10px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.fillText('Сегодня / прогноз', x, yScale.top - 6);
      ctx.restore();
    },
  };

  function renderIndicesChart(pred) {
    const canvas = $('indices-chart');
    if (!canvas || typeof Chart === 'undefined') return;

    const hDates = pred.history.dates;
    const fDates = pred.forecast.dates;
    const labels = [...hDates, ...fDates].map(formatShortDateRu);
    const nHist = hDates.length;
    const padNulls = (arr) => [...arr, ...Array(fDates.length).fill(null)];
    const makeForecast = (histArr, fcArr) => [
      ...Array(Math.max(0, nHist - 1)).fill(null),
      histArr[nHist - 1],
      ...fcArr,
    ];

    const datasets = [
      {
        label: 'NDMI (влажность)',
        data: padNulls(pred.history.ndmi),
        borderColor: '#22d3ee',
        backgroundColor: 'rgba(34,211,238,0.1)',
        borderWidth: 2.2,
        pointRadius: 1.5,
        tension: 0.32,
        yAxisID: 'y',
      },
      {
        label: 'NDMI прогноз',
        data: makeForecast(pred.history.ndmi, pred.forecast.ndmi),
        borderColor: '#22d3ee',
        borderDash: [6, 4],
        borderWidth: 2.2,
        pointRadius: 3,
        tension: 0.32,
        yAxisID: 'y',
      },
      {
        label: 'NDVI (биомасса)',
        data: padNulls(pred.history.ndvi),
        borderColor: '#10b981',
        backgroundColor: 'rgba(16,185,129,0.1)',
        borderWidth: 2.2,
        pointRadius: 1.5,
        tension: 0.32,
        yAxisID: 'y',
      },
      {
        label: 'NDVI прогноз',
        data: makeForecast(pred.history.ndvi, pred.forecast.ndvi),
        borderColor: '#10b981',
        borderDash: [6, 4],
        borderWidth: 2.2,
        pointRadius: 3,
        tension: 0.32,
        yAxisID: 'y',
      },
      {
        label: 'VHI (0–100)',
        data: padNulls(pred.history.vhi),
        borderColor: '#f59e0b',
        borderWidth: 2,
        pointRadius: 1,
        tension: 0.32,
        yAxisID: 'y1',
      },
      {
        label: 'VHI прогноз',
        data: makeForecast(pred.history.vhi, pred.forecast.vhi),
        borderColor: '#f59e0b',
        borderDash: [6, 4],
        borderWidth: 2,
        pointRadius: 3,
        tension: 0.32,
        yAxisID: 'y1',
      },
      {
        label: 'LST (°C)',
        data: padNulls(pred.history.lst),
        borderColor: '#f43f5e',
        borderWidth: 1.6,
        pointRadius: 0,
        tension: 0.32,
        hidden: true,
        yAxisID: 'y1',
      },
    ];

    if (state.indicesChart) {
      state.indicesChart.data.labels = labels;
      state.indicesChart.data.datasets = datasets;
      state.indicesChart.options.plugins.forecastDivider.splitIndex = nHist - 1;
      state.indicesChart.update();
      return;
    }

    state.indicesChart = new Chart(canvas, {
      type: 'line',
      data: { labels, datasets },
      plugins: [forecastDividerPlugin],
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 220 },
        interaction: { mode: 'index', intersect: false },
        layout: { padding: { top: 18 } },
        plugins: {
          forecastDivider: { splitIndex: nHist - 1 },
          legend: {
            position: 'bottom',
            labels: {
              color: '#cbd5e1',
              boxWidth: 14,
              font: { size: 11 },
              filter: (item) => !item.text.includes('прогноз'),
            },
          },
          tooltip: {
            backgroundColor: 'rgba(8, 12, 24, 0.94)',
            borderColor: 'rgba(255,255,255,0.16)',
            borderWidth: 1,
            titleColor: '#fff',
            bodyColor: '#cbd5e1',
          },
        },
        scales: {
          x: {
            grid: { color: 'rgba(255,255,255,0.05)' },
            ticks: { color: '#94a3b8', maxTicksLimit: 10, font: { size: 10 } },
          },
          y: {
            type: 'linear',
            position: 'left',
            min: -0.25,
            max: 0.95,
            grid: { color: 'rgba(255,255,255,0.06)' },
            ticks: { color: '#94a3b8', font: { size: 10 } },
            title: { display: true, text: 'NDVI / NDMI', color: '#64748b', font: { size: 10 } },
          },
          y1: {
            type: 'linear',
            position: 'right',
            min: 0,
            max: 100,
            grid: { drawOnChartArea: false },
            ticks: { color: '#f59e0b', font: { size: 10 } },
            title: { display: true, text: 'VHI / LST', color: '#f59e0b', font: { size: 10 } },
          },
        },
      },
    });
  }

  /* ---------- What-If Digital Twin Simulator ---------- */
  function updateCropButtons(activeCrop) {
    document.querySelectorAll('.crop-btn').forEach((btn) => {
      const isAct = btn.dataset.crop === activeCrop;
      btn.className = isAct
        ? 'crop-btn rounded-xl border border-emerald-400/60 bg-emerald-500/20 px-3 py-2 text-xs font-semibold text-white transition'
        : 'crop-btn rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-xs font-semibold text-slate-300 transition hover:bg-white/10';
    });
  }

  function updateNormMarker() {
    const norm = CROP_NORMS[state.simCrop] || 120;
    const pct = Math.max(0, Math.min(100, (norm / 600) * 100));
    const marker = $('norm-marker');
    const label = $('norm-marker-label');
    if (marker) marker.style.left = `${pct}%`;
    if (label) label.textContent = `норма ${norm} мм`;
  }

  function scheduleSimulation(delay = 150) {
    clearTimeout(state.simDebounce);
    state.simDebounce = setTimeout(runSimulation, delay);
  }

  async function runSimulation() {
    const regionId = $('sim-region')?.value || state.selectedRegionId;
    if (!regionId) return;

    const irr = Number($('sim-irrigation').value);
    const temp = Number($('sim-temp').value);
    const area = Number($('sim-area').value);
    const reqId = ++state.simReqId;

    try {
      const res = await api('/api/simulate', {
        method: 'POST',
        body: JSON.stringify({
          region_id: regionId,
          field_id: state.selectedRegionId === regionId ? state.selectedFieldId : null,
          crop: state.simCrop,
          irrigation_mm: irr,
          temp_anomaly: temp,
          area_ha: area,
          date: state.date,
        }),
      });
      if (reqId !== state.simReqId) return;
      state.simOptimalMm = res.optimal_irrigation_mm;
      renderSimulation(res);
    } catch (err) {
      showToast(`Ошибка симуляции: ${err.message}`);
    }
  }

  function renderSimulation(res) {
    animateValue($('sim-saved-pp'), res.saved_yield_pp, (v) => `+${v.toFixed(1)} п.п.`);
    $('sim-saved-tonnes').textContent = `${nfNum1.format(res.saved_tonnes)} т (${res.crop_ru})`;

    const waterEl = $('sim-water-pct');
    const waterTag = $('sim-water-tag');
    const wPct = res.water_saving_pct;
    animateValue(waterEl, wPct, (v) => `${v >= 0 ? '' : '−'}${Math.abs(v).toFixed(1)}%`);

    if (wPct < 0) {
      waterEl.className = 'mt-1 font-mono-num text-3xl font-bold text-rose-400';
      waterTag.className = 'rounded-full border border-rose-500/40 bg-rose-500/15 px-2 py-0.5 text-[10px] font-semibold text-rose-300';
      waterTag.textContent = 'перерасход';
    } else {
      waterEl.className = 'mt-1 font-mono-num text-3xl font-bold text-cyan-300';
      waterTag.className = 'rounded-full border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold text-emerald-300';
      waterTag.textContent = 'экономия';
    }
    $('sim-water-m3').textContent = `${nfMoney.format(res.water_used_m3)} / ${nfMoney.format(res.traditional_m3)} м³`;

    const moneyEl = $('sim-money');
    animateValue(moneyEl, res.saved_money_tenge, formatTenge);
    moneyEl.className = res.saved_money_tenge >= 0
      ? 'mt-1 font-mono-num text-2xl font-bold text-emerald-300 sm:text-3xl'
      : 'mt-1 font-mono-num text-2xl font-bold text-rose-300 sm:text-3xl';
    $('sim-money-breakdown').textContent = `урожай: ${formatTenge(res.saved_yield_tenge)} · вода: ${formatTenge(res.saved_water_tenge)}`;

    $('sim-loss-base').textContent = `${res.baseline_loss_pct.toFixed(1)}%`;
    $('sim-loss-now').textContent = `${res.loss_pct.toFixed(1)}%`;
    $('sim-opt-hint').textContent = `ИИ-оптимум: ${res.optimal_irrigation_mm} мм (потери ${res.optimal_loss_pct.toFixed(1)}%)`;
    $('sim-inputs-chip').textContent = `влага почвы ${res.inputs.sm_rel_pct}% · осадки ${res.inputs.precip_30d_mm} мм · T ${res.inputs.t_mean_c} °C`;
    $('sim-rec').textContent = res.recommendation;

    renderTwinChart(res);
  }

  function renderTwinChart(res) {
    const canvas = $('twin-chart');
    if (!canvas || typeof Chart === 'undefined') return;

    const curvePts = res.curve.irrigation_mm.map((x, i) => ({ x, y: res.curve.loss_pct[i] }));
    const curPt = [{ x: res.irrigation_mm, y: res.loss_pct }];
    const optPt = [{ x: res.optimal_irrigation_mm, y: res.optimal_loss_pct }];

    const datasets = [
      {
        label: 'Потери урожая (%)',
        data: curvePts,
        borderColor: '#38bdf8',
        backgroundColor: 'rgba(56,189,248,0.12)',
        fill: true,
        borderWidth: 2.2,
        pointRadius: 0,
        tension: 0.25,
      },
      {
        label: 'Текущий выбор',
        data: curPt,
        borderColor: '#f59e0b',
        backgroundColor: '#f59e0b',
        pointRadius: 7,
        pointHoverRadius: 9,
        showLine: false,
      },
      {
        label: 'ИИ-оптимум',
        data: optPt,
        borderColor: '#10b981',
        backgroundColor: '#10b981',
        pointStyle: 'star',
        pointRadius: 9,
        pointHoverRadius: 11,
        showLine: false,
      },
    ];

    if (state.twinChart) {
      state.twinChart.data.datasets = datasets;
      state.twinChart.update('none');
      return;
    }

    state.twinChart = new Chart(canvas, {
      type: 'line',
      data: { datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: {
          legend: {
            position: 'bottom',
            labels: { color: '#cbd5e1', boxWidth: 12, font: { size: 11 } },
          },
          tooltip: {
            backgroundColor: 'rgba(8, 12, 24, 0.94)',
            borderColor: 'rgba(255,255,255,0.16)',
            borderWidth: 1,
            callbacks: {
              title: (items) => `Полив: ${items[0]?.parsed?.x ?? 0} мм`,
              label: (item) => `${item.dataset.label}: ${item.parsed.y.toFixed(1)}%`,
            },
          },
        },
        scales: {
          x: {
            type: 'linear',
            min: 0,
            max: 600,
            grid: { color: 'rgba(255,255,255,0.05)' },
            ticks: { color: '#94a3b8', stepSize: 100, font: { size: 10 } },
            title: { display: true, text: 'Объём полива за 30 дн. (мм)', color: '#64748b', font: { size: 10 } },
          },
          y: {
            min: 0,
            suggestedMax: 60,
            grid: { color: 'rgba(255,255,255,0.06)' },
            ticks: { color: '#94a3b8', font: { size: 10 }, callback: (v) => `${v}%` },
            title: { display: true, text: 'Потери (%)', color: '#64748b', font: { size: 10 } },
          },
        },
      },
    });
  }

  function initSimulatorControls() {
    $('sim-region')?.addEventListener('change', (e) => {
      const rid = e.target.value;
      const reg = state.regions.find((r) => r.id === rid);
      if (reg) {
        state.simCrop = reg.main_crop;
        updateCropButtons(state.simCrop);
        updateNormMarker();
      }
      scheduleSimulation(0);
    });

    document.querySelectorAll('.crop-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.simCrop = btn.dataset.crop;
        updateCropButtons(state.simCrop);
        updateNormMarker();
        scheduleSimulation(0);
      });
    });

    $('sim-irrigation')?.addEventListener('input', (e) => {
      $('sim-irrigation-val').textContent = `${e.target.value} мм`;
      scheduleSimulation(150);
    });

    $('sim-temp')?.addEventListener('input', (e) => {
      $('sim-temp-val').textContent = `+${Number(e.target.value).toFixed(1)} °C`;
      scheduleSimulation(150);
    });

    $('sim-area')?.addEventListener('input', (e) => {
      $('sim-area-val').textContent = `${nfMoney.format(Number(e.target.value))} га`;
      scheduleSimulation(150);
    });

    $('sim-optimal-btn')?.addEventListener('click', () => {
      const slider = $('sim-irrigation');
      slider.value = String(Math.round(state.simOptimalMm));
      $('sim-irrigation-val').textContent = `${slider.value} мм`;
      scheduleSimulation(0);
    });

    $('sim-reset-btn')?.addEventListener('click', () => {
      const norm = CROP_NORMS[state.simCrop] || 120;
      $('sim-irrigation').value = String(norm);
      $('sim-irrigation-val').textContent = `${norm} мм`;
      $('sim-temp').value = '0';
      $('sim-temp-val').textContent = '+0.0 °C';
      $('sim-area').value = '100';
      $('sim-area-val').textContent = '100 га';
      scheduleSimulation(0);
    });
  }

  /* ---------- Map Controls ---------- */
  function initControls() {
    document.querySelectorAll('.layer-pill').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.layer = btn.dataset.layer;
        document.querySelectorAll('.layer-pill').forEach((b) => {
          const act = b === btn;
          b.classList.toggle('active', act);
          b.setAttribute('aria-pressed', String(act));
        });
        restyleLayer();
      });
    });

    document.querySelectorAll('.base-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const nextBase = btn.dataset.base;
        if (nextBase === state.base || !state.map) return;
        state.map.removeLayer(state.baseTiles[state.base]);
        state.baseTiles[nextBase].addTo(state.map);
        state.base = nextBase;
        document.querySelectorAll('.base-btn').forEach((b) => {
          const act = b === btn;
          b.className = act
            ? 'base-btn rounded-md bg-white/15 px-2.5 py-1 font-medium text-white transition'
            : 'base-btn rounded-md px-2.5 py-1 font-medium text-slate-400 transition hover:text-white';
        });
      });
    });

    $('date-select')?.addEventListener('change', (e) => {
      loadRegions(e.target.value, false);
    });

    $('back-region-btn')?.addEventListener('click', () => {
      if (state.selectedRegionId) selectRegion(state.selectedRegionId, false);
    });

    document.querySelectorAll('.xai-mode-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.xaiMode = btn.dataset.xai;
        document.querySelectorAll('.xai-mode-btn').forEach((b) => {
          const act = b === btn;
          b.className = act
            ? 'xai-mode-btn rounded-md bg-white/15 px-2 py-1 font-medium text-white transition'
            : 'xai-mode-btn rounded-md px-2 py-1 font-medium text-slate-400 transition hover:text-white';
        });
        renderXai();
      });
    });
  }

  /* ---------- Bootstrap ---------- */
  document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initControls();
    initSimulatorControls();
    initMap();
    initModelInfo();
    loadRegions(null, true);

    // Pause hero orbit CSS animations whenever scrolled out of viewport
    const orbitEl = document.querySelector('.orbit-scene');
    if (orbitEl && 'IntersectionObserver' in window) {
      const obs = new IntersectionObserver(
        (entries) => {
          orbitEl.classList.toggle('orbit-paused', !entries[0].isIntersecting);
        },
        { threshold: 0.05 }
      );
      obs.observe(orbitEl);
    }
  });
})();
