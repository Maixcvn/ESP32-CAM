const http = require('http');
const { WebSocketServer } = require('ws');

const PORT = process.env.PORT || 3000;
const ESP_KEY = process.env.ESP_KEY || 'ESP_SECRET_123'; // Phải khớp WS_PATH trong code ESP32
const VIEW_KEY = process.env.VIEW_KEY || '123456';       // Mật khẩu đăng nhập xem camera

const viewers = new Set();
let espSocket = null;
let lastStatusJson = null;

function broadcastText(str) {
  for (const client of viewers) {
    if (client.readyState === 1) {
      client.send(str);
    }
  }
}

function updateEspStreamState() {
  if (espSocket && espSocket.readyState === 1) {
    espSocket.send(viewers.size > 0 ? 'stream=1' : 'stream=0');
  }
}

const VIEWER_HTML = `<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>ESP32-CAM Vision Live</title>
  <style>
    :root {
      --bg: #070b14;
      --panel: rgba(20, 29, 47, 0.78);
      --border: rgba(148, 163, 184, 0.16);
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent2: #818cf8;
      --live: #ef4444;
      --ok: #22c55e;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; }
    body {
      min-height: 100vh; color: var(--text); padding: 16px;
      background: radial-gradient(circle at 12% 10%, rgba(56,189,248,0.16), transparent 38%),
                  radial-gradient(circle at 88% 15%, rgba(129,140,248,0.14), transparent 36%),
                  var(--bg);
    }
    .app { max-width: 1240px; margin: 0 auto; }

    .auth-overlay {
      position: fixed; inset: 0; z-index: 50;
      background: rgba(7, 11, 20, 0.86); backdrop-filter: blur(18px);
      display: flex; align-items: center; justify-content: center; padding: 16px;
    }
    .auth-overlay.hidden { display: none; }
    .auth-box {
      width: 100%; max-width: 380px; background: var(--panel);
      border: 1px solid var(--border); border-radius: 20px; padding: 26px;
      box-shadow: 0 24px 50px rgba(0,0,0,0.5); text-align: center;
    }
    .auth-box .brand-icon { width: 46px; height: 46px; font-size: 1.3rem; margin: 0 auto 12px; }
    .auth-box h2 { font-size: 1.2rem; margin-bottom: 6px; }
    .auth-box p { font-size: 0.85rem; color: var(--muted); margin-bottom: 18px; }
    .auth-box input {
      width: 100%; background: rgba(15,23,42,0.9); color: var(--text);
      border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px;
      font-size: 0.95rem; outline: none; margin-bottom: 12px; text-align: center;
    }
    .auth-box input:focus { border-color: var(--accent); }
    .auth-box button { width: 100%; padding: 12px; font-size: 0.95rem; }
    .auth-err { color: #f87171; font-size: 0.82rem; margin-top: 10px; min-height: 18px; }

    .topbar {
      display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;
      background: var(--panel); backdrop-filter: blur(14px);
      border: 1px solid var(--border); border-radius: 16px; padding: 12px 18px; margin-bottom: 16px;
    }
    .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1.1rem; letter-spacing: 0.2px; }
    .brand-icon {
      width: 32px; height: 32px; border-radius: 10px; display: grid; place-items: center;
      background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #050a14; font-weight: 900;
    }
    .pills { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
    .pill {
      font-size: 0.8rem; color: var(--muted); background: rgba(15,23,42,0.75);
      border: 1px solid var(--border); padding: 5px 11px; border-radius: 999px;
    }
    .pill strong { color: var(--text); }
    .pill.cam-on strong { color: var(--ok); }
    .pill.cam-off strong { color: var(--live); }
    .lock-btn { padding: 5px 12px; font-size: 0.78rem; border-radius: 999px; }

    .layout { display: grid; grid-template-columns: 1fr 340px; gap: 16px; align-items: start; }
    @media (max-width: 900px) { .layout { grid-template-columns: 1fr; } }

    .card {
      background: var(--panel); backdrop-filter: blur(14px);
      border: 1px solid var(--border); border-radius: 18px; padding: 14px;
      box-shadow: 0 18px 40px rgba(0,0,0,0.35);
    }
    .stage {
      position: relative; width: 100%; aspect-ratio: 4 / 3; background: #02050c;
      border-radius: 14px; overflow: hidden; border: 1px solid rgba(255,255,255,0.06);
      display: flex; align-items: center; justify-content: center;
    }
    .stage img {
      width: 100%; height: 100%; object-fit: contain; display: none;
      transition: transform 0.2s ease; transform-origin: center center;
    }
    .hud {
      position: absolute; inset: 12px; pointer-events: none;
      display: flex; flex-direction: column; justify-content: space-between;
      transition: opacity 0.2s;
    }
    .hud.hidden { opacity: 0; }
    .hud-row { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
    .hud-group { display: flex; gap: 6px; align-items: center; }
    .badge {
      display: inline-flex; align-items: center; gap: 6px;
      background: rgba(2, 6, 23, 0.68); backdrop-filter: blur(8px);
      border: 1px solid rgba(255,255,255,0.12); padding: 5px 10px;
      border-radius: 8px; font-size: 0.78rem; font-weight: 600;
    }
    .pulse {
      width: 8px; height: 8px; border-radius: 50%; background: var(--live);
      box-shadow: 0 0 10px var(--live); animation: blink 1.3s infinite;
    }
    .pulse.paused { background: var(--muted); box-shadow: none; animation: none; }
    @keyframes blink { 0%,100% { opacity: 1; } 50% { opacity: 0.3; } }

    .pause-msg { position: absolute; color: var(--muted); font-size: 0.95rem; text-align: center; padding: 0 16px; }

    .actions { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-top: 12px; }
    @media (max-width: 560px) { .actions { grid-template-columns: repeat(2, 1fr); } }
    button {
      border: 1px solid var(--border); background: rgba(30,41,59,0.85); color: var(--text);
      padding: 10px 8px; border-radius: 11px; font-size: 0.84rem; font-weight: 600;
      cursor: pointer; transition: 0.16s ease;
    }
    button:hover { background: rgba(51,65,85,0.95); transform: translateY(-1px); }
    button.accent { background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #050a14; border: none; }
    button.active { border-color: var(--accent); color: var(--accent); background: rgba(56,189,248,0.12); }

    .snap-preview {
      margin-top: 12px; display: none; align-items: center; gap: 10px;
      background: rgba(2,6,23,0.55); border: 1px solid var(--border); border-radius: 12px; padding: 8px;
    }
    .snap-preview img { width: 72px; height: 54px; object-fit: cover; border-radius: 8px; }
    .snap-preview .info { font-size: 0.82rem; color: var(--muted); flex: 1; }
    .snap-preview .info strong { color: var(--text); display: block; margin-bottom: 2px; }

    .sec-title {
      font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em;
      color: var(--accent); font-weight: 700; margin: 4px 0 10px;
    }
    .presets { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 16px; }
    .presets button { padding: 8px 6px; font-size: 0.8rem; }

    .field { margin-bottom: 13px; }
    .field-head { display: flex; justify-content: space-between; font-size: 0.84rem; margin-bottom: 6px; color: var(--muted); }
    .field-head b { color: var(--text); }
    select, input[type="range"] { width: 100%; }
    select {
      background: rgba(15,23,42,0.9); color: var(--text); border: 1px solid var(--border);
      border-radius: 10px; padding: 9px 10px; font-size: 0.86rem; outline: none;
    }
    input[type="range"] { accent-color: var(--accent); cursor: pointer; }

    .switches { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 10px; }
    .sw {
      display: flex; align-items: center; justify-content: space-between;
      background: rgba(15,23,42,0.75); border: 1px solid var(--border);
      padding: 9px 11px; border-radius: 10px; font-size: 0.83rem; cursor: pointer;
    }
    .sw input { accent-color: var(--accent); width: 15px; height: 15px; }

    .toast {
      position: fixed; bottom: 20px; left: 50%; transform: translate(-50%, 16px);
      background: rgba(15,23,42,0.95); border: 1px solid var(--accent); color: var(--text);
      padding: 9px 16px; border-radius: 999px; font-size: 0.84rem; font-weight: 600;
      opacity: 0; pointer-events: none; transition: 0.2s ease; z-index: 60;
    }
    .toast.show { opacity: 1; transform: translate(-50%, 0); }
  </style>
</head>
<body>
  <div class="auth-overlay" id="authOverlay">
    <div class="auth-box">
      <div class="brand-icon">C</div>
      <h2>ESP32-CAM Vision</h2>
      <p>Nhập mật khẩu để kết nối luồng camera trực tiếp</p>
      <input type="password" id="passInput" placeholder="Mật khẩu truy cập...">
      <button class="accent" id="loginBtn">Kết nối ngay</button>
      <div class="auth-err" id="authErr"></div>
    </div>
  </div>

  <div class="app">
    <div class="topbar">
      <div class="brand">
        <div class="brand-icon">C</div>
        <span>ESP32-CAM Vision</span>
      </div>
      <div class="pills">
        <div class="pill cam-off" id="camStatePill">Camera: <strong id="camStateLabel">Đang chờ</strong></div>
        <div class="pill">IP: <strong id="ipLabel">--</strong></div>
        <div class="pill">Wi-Fi: <strong id="rssiLabel">--</strong></div>
        <div class="pill">RAM: <strong id="ramLabel">--</strong></div>
        <button class="lock-btn" id="logoutBtn">Khóa</button>
      </div>
    </div>

    <div class="layout">
      <div class="card">
        <div class="stage" id="stage">
          <img id="stream" alt="Live Camera">
          <div class="pause-msg" id="pauseMsg">Đang chờ tín hiệu từ ESP32-CAM...</div>
          <div class="hud" id="hud">
            <div class="hud-row">
              <div class="badge"><span class="pulse paused" id="liveDot"></span><span id="liveText">OFFLINE</span></div>
              <div class="hud-group">
                <div class="badge" id="fpsBadge">0 FPS</div>
                <div class="badge" id="resBadge">VGA</div>
              </div>
            </div>
            <div class="hud-row">
              <div class="badge" id="clockBadge">--:--:--</div>
              <div class="badge" id="zoomBadge">1.0x</div>
            </div>
          </div>
        </div>

        <div class="actions">
          <button id="playBtn" class="accent">Tạm dừng</button>
          <button id="snapBtn">Chụp ảnh</button>
          <button id="flashQuickBtn">Đèn Flash</button>
          <button id="hudBtn" class="active">Hiện HUD</button>
          <button id="fullBtn">Toàn màn</button>
        </div>

        <div class="snap-preview" id="snapBox">
          <img id="snapThumb" alt="Snapshot">
          <div class="info">
            <strong>Đã chụp và tải ảnh về máy</strong>
            <span id="snapName"></span>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="sec-title">Chế độ nhanh</div>
        <div class="presets">
          <button data-preset="fast">Mượt</button>
          <button data-preset="balanced" class="active">Cân bằng</button>
          <button data-preset="hd">Siêu nét</button>
        </div>

        <div class="sec-title">Tinh chỉnh hình ảnh</div>

        <div class="field">
          <div class="field-head"><span>Độ phân giải</span></div>
          <select id="framesize">
            <option value="uxga">UXGA (1600×1200)</option>
            <option value="sxga">SXGA (1280×1024)</option>
            <option value="xga">XGA (1024×768)</option>
            <option value="svga">SVGA (800×600)</option>
            <option value="vga" selected>VGA (640×480)</option>
            <option value="qvga">QVGA (320×240)</option>
          </select>
        </div>

        <div class="field">
          <div class="field-head"><span>Zoom số (trình duyệt)</span><b id="zoomVal">1.0x</b></div>
          <input type="range" id="zoom" min="10" max="30" value="10">
        </div>

        <div class="field">
          <div class="field-head"><span>Độ sáng đèn Flash</span><b id="flashVal">0%</b></div>
          <input type="range" id="flash" min="0" max="255" value="0">
        </div>

        <div class="field">
          <div class="field-head"><span>Chất lượng JPEG (thấp = nét)</span><b id="qualityVal">16</b></div>
          <input type="range" id="quality" min="10" max="50" value="16">
        </div>

        <div class="field">
          <div class="field-head"><span>Độ sáng</span><b id="brightnessVal">0</b></div>
          <input type="range" id="brightness" min="-2" max="2" value="0">
        </div>

        <div class="field">
          <div class="field-head"><span>Tương phản</span><b id="contrastVal">0</b></div>
          <input type="range" id="contrast" min="-2" max="2" value="0">
        </div>

        <div class="field">
          <div class="field-head"><span>Bão hòa màu</span><b id="saturationVal">0</b></div>
          <input type="range" id="saturation" min="-2" max="2" value="0">
        </div>

        <div class="field">
          <div class="field-head"><span>Bộ lọc màu</span></div>
          <select id="special_effect">
            <option value="0">Mặc định</option>
            <option value="2">Đen trắng (Noir)</option>
            <option value="6">Cổ điển (Sepia)</option>
            <option value="1">Âm bản</option>
            <option value="3">Tông đỏ</option>
            <option value="4">Tông xanh lá</option>
            <option value="5">Tông xanh dương</option>
          </select>
        </div>

        <div class="switches">
          <label class="sw"><span>Lật ngang</span><input type="checkbox" id="hmirror"></label>
          <label class="sw"><span>Lật dọc</span><input type="checkbox" id="vflip"></label>
        </div>
      </div>
    </div>
  </div>

  <div class="toast" id="toast"></div>

  <script>
    const authOverlay = document.getElementById('authOverlay');
    const passInput = document.getElementById('passInput');
    const authErr = document.getElementById('authErr');
    const img = document.getElementById('stream');
    const playBtn = document.getElementById('playBtn');
    const liveDot = document.getElementById('liveDot');
    const liveText = document.getElementById('liveText');
    const pauseMsg = document.getElementById('pauseMsg');
    const flashQuickBtn = document.getElementById('flashQuickBtn');
    const camStatePill = document.getElementById('camStatePill');
    const camStateLabel = document.getElementById('camStateLabel');
    const fpsBadge = document.getElementById('fpsBadge');
    const toast = document.getElementById('toast');

    let ws = null;
    let savedPass = '';
    let isPaused = false;
    let camOnline = false;
    let lastBlobUrl = null;
    let lastBlob = null;
    let frameCount = 0;
    let reconnectTimer = null;
    let manualClose = false;

    function notify(msg) {
      toast.textContent = msg;
      toast.classList.add('show');
      setTimeout(function() { toast.classList.remove('show'); }, 1800);
    }

    function updateVisualState() {
      if (!camOnline) {
        camStatePill.className = 'pill cam-off';
        camStateLabel.textContent = 'Ngoại tuyến';
        liveDot.classList.add('paused');
        liveText.textContent = 'OFFLINE';
        img.style.display = 'none';
        pauseMsg.textContent = 'ESP32-CAM chưa kết nối tới server...';
        pauseMsg.style.display = 'block';
        return;
      }
      camStatePill.className = 'pill cam-on';
      camStateLabel.textContent = 'Trực tuyến';
      if (isPaused) {
        liveDot.classList.add('paused');
        liveText.textContent = 'PAUSED';
        playBtn.textContent = 'Xem tiếp';
        pauseMsg.textContent = 'Luồng video đang tạm dừng';
        pauseMsg.style.display = 'block';
      } else {
        liveDot.classList.remove('paused');
        liveText.textContent = 'LIVE';
        playBtn.textContent = 'Tạm dừng';
        if (lastBlobUrl) {
          img.style.display = 'block';
          pauseMsg.style.display = 'none';
        }
      }
    }

    function applyStatus(d) {
      document.getElementById('framesize').value = d.framesize;
      document.getElementById('resBadge').textContent = String(d.framesize).toUpperCase();
      document.getElementById('quality').value = d.quality;
      document.getElementById('qualityVal').textContent = d.quality;
      document.getElementById('brightness').value = d.brightness;
      document.getElementById('brightnessVal').textContent = d.brightness;
      document.getElementById('contrast').value = d.contrast;
      document.getElementById('contrastVal').textContent = d.contrast;
      document.getElementById('saturation').value = d.saturation;
      document.getElementById('saturationVal').textContent = d.saturation;
      document.getElementById('special_effect').value = d.special_effect;
      document.getElementById('hmirror').checked = !!d.hmirror;
      document.getElementById('vflip').checked = !!d.vflip;
      document.getElementById('flash').value = d.flash;
      document.getElementById('flashVal').textContent = Math.round(d.flash / 255 * 100) + '%';
      flashQuickBtn.classList.toggle('active', d.flash > 0);
      document.getElementById('ipLabel').textContent = d.ip || '--';
      document.getElementById('rssiLabel').textContent = (d.rssi !== undefined ? d.rssi + ' dBm' : '--');
      document.getElementById('ramLabel').textContent = (d.heap ? Math.round(d.heap / 1024) + ' KB' : '--');
    }

    function sendCmd(k, v) {
      if (!ws || ws.readyState !== 1) {
        notify('Chưa kết nối tới server');
        return;
      }
      if (!camOnline) {
        notify('ESP32-CAM đang ngoại tuyến');
        return;
      }
      ws.send(k + '=' + v);
    }

    function connectWS(pass) {
      clearTimeout(reconnectTimer);
      if (ws) {
        manualClose = true;
        ws.close();
      }
      manualClose = false;
      authErr.textContent = 'Đang kết nối...';

      const proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
      const socket = new WebSocket(proto + location.host + '/view?key=' + encodeURIComponent(pass));
      socket.binaryType = 'blob';
      ws = socket;

      let opened = false;

      socket.onopen = function() {
        opened = true;
        savedPass = pass;
        sessionStorage.setItem('cam_pass', pass);
        authErr.textContent = '';
        authOverlay.classList.add('hidden');
        notify('Đã kết nối máy chủ Live');
      };

      socket.onmessage = function(ev) {
        if (typeof ev.data === 'string') {
          try {
            const msg = JSON.parse(ev.data);
            if (msg.type === 'esp_state') {
              camOnline = !!msg.online;
              updateVisualState();
            } else if (msg.type === 'status') {
              camOnline = true;
              applyStatus(msg);
              updateVisualState();
            }
          } catch (e) {}
          return;
        }

        frameCount++;
        if (isPaused) return;
        camOnline = true;
        lastBlob = ev.data;
        const nextUrl = URL.createObjectURL(ev.data);
        img.src = nextUrl;
        img.style.display = 'block';
        pauseMsg.style.display = 'none';
        if (lastBlobUrl) URL.revokeObjectURL(lastBlobUrl);
        lastBlobUrl = nextUrl;
        updateVisualState();
      };

      socket.onclose = function() {
        camOnline = false;
        updateVisualState();
        if (manualClose) return;
        if (!opened) {
          sessionStorage.removeItem('cam_pass');
          authOverlay.classList.remove('hidden');
          authErr.textContent = 'Sai mật khẩu hoặc không thể kết nối!';
        } else {
          notify('Mất kết nối, đang thử lại...');
          reconnectTimer = setTimeout(function() { connectWS(savedPass); }, 3000);
        }
      };
    }

    document.getElementById('loginBtn').onclick = function() {
      const p = passInput.value.trim();
      if (!p) { authErr.textContent = 'Vui lòng nhập mật khẩu'; return; }
      connectWS(p);
    };
    passInput.addEventListener('keydown', function(e) {
      if (e.key === 'Enter') document.getElementById('loginBtn').click();
    });

    document.getElementById('logoutBtn').onclick = function() {
      manualClose = true;
      sessionStorage.removeItem('cam_pass');
      if (ws) ws.close();
      passInput.value = '';
      authErr.textContent = '';
      authOverlay.classList.remove('hidden');
    };

    playBtn.onclick = function() {
      isPaused = !isPaused;
      updateVisualState();
    };

    document.getElementById('hudBtn').onclick = function(e) {
      document.getElementById('hud').classList.toggle('hidden');
      e.target.classList.toggle('active');
    };

    document.getElementById('fullBtn').onclick = function() {
      const stage = document.getElementById('stage');
      if (!document.fullscreenElement) stage.requestFullscreen();
      else document.exitFullscreen();
    };

    document.getElementById('snapBtn').onclick = function() {
      if (!lastBlob) { notify('Chưa có khung hình nào!'); return; }
      const snapUrl = URL.createObjectURL(lastBlob);
      const ts = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
      const name = 'cam-' + ts + '.jpg';
      const a = document.createElement('a');
      a.href = snapUrl;
      a.download = name;
      a.click();
      document.getElementById('snapThumb').src = snapUrl;
      document.getElementById('snapName').textContent = name;
      document.getElementById('snapBox').style.display = 'flex';
      notify('Đã lưu ảnh!');
    };

    flashQuickBtn.onclick = function() {
      const slider = document.getElementById('flash');
      const next = Number(slider.value) > 0 ? 0 : 140;
      slider.value = next;
      document.getElementById('flashVal').textContent = Math.round(next / 255 * 100) + '%';
      flashQuickBtn.classList.toggle('active', next > 0);
      sendCmd('flash', next);
    };

    document.getElementById('zoom').oninput = function(e) {
      const z = (e.target.value / 10).toFixed(1);
      img.style.transform = 'scale(' + z + ')';
      document.getElementById('zoomVal').textContent = z + 'x';
      document.getElementById('zoomBadge').textContent = z + 'x';
    };

    const presetMap = {
      fast:     { framesize: 'qvga', quality: 18, label: 'QVGA' },
      balanced: { framesize: 'vga',  quality: 16, label: 'VGA'  },
      hd:       { framesize: 'svga', quality: 13, label: 'SVGA' }
    };

    document.querySelectorAll('.presets button').forEach(function(btn) {
      btn.onclick = function() {
        document.querySelectorAll('.presets button').forEach(function(b) { b.classList.remove('active'); });
        btn.classList.add('active');
        const p = presetMap[btn.dataset.preset];
        document.getElementById('framesize').value = p.framesize;
        document.getElementById('quality').value = p.quality;
        document.getElementById('qualityVal').textContent = p.quality;
        document.getElementById('resBadge').textContent = p.label;
        sendCmd('framesize', p.framesize);
        sendCmd('quality', p.quality);
        notify('Đã chuyển sang chế độ ' + btn.textContent);
      };
    });

    document.getElementById('framesize').onchange = function(e) {
      document.getElementById('resBadge').textContent = e.target.value.toUpperCase();
      sendCmd('framesize', e.target.value);
    };
    document.getElementById('special_effect').onchange = function(e) {
      sendCmd('special_effect', e.target.value);
    };
    ['hmirror', 'vflip'].forEach(function(id) {
      document.getElementById(id).onchange = function(e) {
        sendCmd(id, e.target.checked ? 1 : 0);
      };
    });

    ['flash', 'quality', 'brightness', 'contrast', 'saturation'].forEach(function(id) {
      const el = document.getElementById(id);
      const out = document.getElementById(id + 'Val');
      el.oninput = function() {
        out.textContent = id === 'flash' ? Math.round(el.value / 255 * 100) + '%' : el.value;
        if (id === 'flash') flashQuickBtn.classList.toggle('active', Number(el.value) > 0);
      };
      el.onchange = function() { sendCmd(id, el.value); };
    });

    setInterval(function() {
      document.getElementById('clockBadge').textContent = new Date().toLocaleTimeString('vi-VN');
      fpsBadge.textContent = frameCount + ' FPS';
      frameCount = 0;
    }, 1000);

    const cached = sessionStorage.getItem('cam_pass');
    if (cached) connectWS(cached);
  </script>
</body>
</html>`;

const server = http.createServer((req, res) => {
  const parsed = new URL(req.url, 'http://localhost');
  if (parsed.pathname === '/health') {
    res.writeHead(200, { 'Content-Type': 'text/plain' });
    return res.end('OK');
  }
  res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
  res.end(VIEWER_HTML);
});

const wss = new WebSocketServer({ noServer: true });

server.on('upgrade', (req, socket, head) => {
  const parsed = new URL(req.url, 'http://localhost');
  const pathname = parsed.pathname;
  const key = parsed.searchParams.get('key');

  if (pathname === '/esp' && key === ESP_KEY) {
    wss.handleUpgrade(req, socket, head, (ws) => {
      if (espSocket && espSocket !== ws) espSocket.terminate();
      espSocket = ws;
      ws.isAlive = true;
      ws.on('pong', () => { ws.isAlive = true; });

      broadcastText(JSON.stringify({ type: 'esp_state', online: true }));
      ws.send('get_status=1');
      updateEspStreamState();

      ws.on('message', (data, isBinary) => {
        if (isBinary) {
          for (const client of viewers) {
            if (client.readyState === 1 && client.bufferedAmount < 180000) {
              client.send(data, { binary: true });
            }
          }
        } else {
          const text = data.toString();
          if (text.startsWith('{"type":"status"')) lastStatusJson = text;
          broadcastText(text);
        }
      });

      ws.on('close', () => {
        if (espSocket === ws) {
          espSocket = null;
          broadcastText(JSON.stringify({ type: 'esp_state', online: false }));
        }
      });
    });
  } else if (pathname === '/view' && key === VIEW_KEY) {
    wss.handleUpgrade(req, socket, head, (ws) => {
      viewers.add(ws);
      ws.isAlive = true;
      ws.on('pong', () => { ws.isAlive = true; });

      const online = Boolean(espSocket && espSocket.readyState === 1);
      ws.send(JSON.stringify({ type: 'esp_state', online }));
      if (online) {
        if (lastStatusJson) ws.send(lastStatusJson);
        espSocket.send('get_status=1');
      }
      updateEspStreamState();

      ws.on('message', (msg) => {
        if (espSocket && espSocket.readyState === 1) {
          espSocket.send(msg.toString());
        }
      });

      ws.on('close', () => {
        viewers.delete(ws);
        updateEspStreamState();
      });
    });
  } else {
    socket.write('HTTP/1.1 401 Unauthorized\r\n\r\n');
    socket.destroy();
  }
});

setInterval(() => {
  if (espSocket) {
    if (!espSocket.isAlive) { espSocket.terminate(); espSocket = null; }
    else { espSocket.isAlive = false; espSocket.ping(); }
  }
  for (const client of viewers) {
    if (!client.isAlive) { client.terminate(); viewers.delete(client); }
    else { client.isAlive = false; client.ping(); }
  }
}, 25000);

server.listen(PORT, () => console.log('ESP32-CAM Vision Server running on port', PORT));
