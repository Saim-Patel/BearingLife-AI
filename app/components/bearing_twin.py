"""Interactive HTML5 Canvas Digital Twin animation for an industrial ball bearing."""

from __future__ import annotations

import streamlit.components.v1 as components


def render_bearing_digital_twin(
    rpm: float,
    load_n: float,
    health_index_pct: float,
    predicted_rul_min: float,
    rms_g: float,
    kurtosis_val: float,
    temp_c: float,
    stage_id: int,
    stage_label: str,
    fault_mode: str = "Natural",
    is_running: bool = True,
    height: int = 410,
) -> None:
    """Render live animated industrial ball bearing cross-section via HTML5 Canvas."""
    health = max(0.0, min(100.0, float(health_index_pct)))
    severity = 1.0 - (health / 100.0)
    speed_flag = "true" if is_running else "false"

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
      body {{
        margin: 0;
        padding: 0;
        background: #0B111E;
        color: #E6EEF8;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        overflow: hidden;
      }}
      .twin-wrap {{
        background: radial-gradient(circle at 50% 45%, #16233A 0%, #0D1524 72%, #0B111E 100%);
        border: 1px solid #243652;
        border-radius: 12px;
        padding: 10px 14px;
        box-sizing: border-box;
        height: {height - 4}px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
      }}
      .hud-top {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 12px;
        color: #9FB4CE;
      }}
      .badge {{
        padding: 3px 10px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 11px;
        letter-spacing: 0.05em;
      }}
      .canvas-box {{
        display: flex;
        justify-content: center;
        align-items: center;
        flex: 1;
      }}
      .hud-bottom {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 8px;
        border-top: 1px solid #1E2E47;
        padding-top: 8px;
        font-size: 11px;
      }}
      .cell-label {{
        color: #7D95B2;
        text-transform: uppercase;
        font-size: 10px;
        letter-spacing: 0.05em;
      }}
      .cell-val {{
        color: #F0F6FC;
        font-weight: 700;
        font-size: 13px;
        font-variant-numeric: tabular-nums;
      }}
    </style>
    </head>
    <body>
      <div class="twin-wrap">
        <div class="hud-top">
          <span><strong>DIGITAL TWIN</strong> &middot; NSK 6804DD (13 Balls) &middot; {fault_mode}</span>
          <span id="stageBadge" class="badge">{stage_label.upper()}</span>
        </div>
        <div class="canvas-box">
          <canvas id="bearingCanvas" width="460" height="295"></canvas>
        </div>
        <div class="hud-bottom">
          <div>
            <div class="cell-label">Shaft Speed</div>
            <div class="cell-val">{rpm:.0f} RPM</div>
          </div>
          <div>
            <div class="cell-label">Radial Load</div>
            <div class="cell-val">{load_n:.0f} N</div>
          </div>
          <div>
            <div class="cell-label">Housing Temp</div>
            <div class="cell-val">{temp_c:.1f} &deg;C</div>
          </div>
          <div>
            <div class="cell-label">RMS / Kurtosis</div>
            <div class="cell-val">{rms_g:.2f} g / {kurtosis_val:.1f}</div>
          </div>
        </div>
      </div>

      <script>
      (function() {{
        const canvas = document.getElementById("bearingCanvas");
        const ctx = canvas.getContext("2d");
        const rpm = {rpm:.2f};
        const loadN = {load_n:.2f};
        const health = {health:.2f};
        const severity = {severity:.4f};
        const rms = {rms_g:.4f};
        const tempC = {temp_c:.2f};
        const stageId = {int(stage_id)};
        const faultMode = {fault_mode!r};
        const running = {speed_flag};

        const stageColors = {{
          0: ["#2EE59D", "rgba(46, 229, 157, 0.16)"],
          1: ["#00D4FF", "rgba(0, 212, 255, 0.16)"],
          2: ["#FFB84D", "rgba(255, 184, 77, 0.18)"],
          3: ["#FF4D6D", "rgba(255, 77, 109, 0.22)"]
        }};
        const [accent, accentBg] = stageColors[stageId] || stageColors[0];
        const badge = document.getElementById("stageBadge");
        badge.style.color = accent;
        badge.style.background = accentBg;
        badge.style.border = "1px solid " + accent;

        let shaftAngle = 0;
        let lastTs = performance.now();
        let impactFlash = 0;

        function drawFrame(now) {{
          const dt = Math.min(0.05, (now - lastTs) / 1000.0);
          lastTs = now;

          // Visual angular velocity (scaled smoothly so 1500-1800 RPM looks crisp at 60 FPS)
          if (running) {{
            const visualOmega = (rpm / 60.0) * 0.42;
            shaftAngle += visualOmega * dt * Math.PI * 2;
          }}
          const cageAngle = shaftAngle * 0.4316; // FTF = 0.5 * (1 - 3.5/25.6) = 0.4316 * fr

          ctx.clearRect(0, 0, canvas.width, canvas.height);

          // Vibration micro-jitter proportional to RMS
          const vibAmp = running ? Math.min(5.5, rms * 1.15) : 0.0;
          const jx = (Math.random() - 0.5) * 2 * vibAmp;
          const jy = (Math.random() - 0.5) * 2 * vibAmp;

          const cx = canvas.width * 0.5 + jx;
          const cy = canvas.height * 0.52 + jy;

          // Thermal ring glow
          const heatRatio = Math.max(0, Math.min(1, (tempC - 32.0) / 55.0));
          const glowGrad = ctx.createRadialGradient(cx, cy, 48, cx, cy, 134);
          glowGrad.addColorStop(0, "rgba(0, 212, 255, 0.04)");
          glowGrad.addColorStop(0.65, `rgba(255, ${{Math.round(180 - 110*heatRatio)}}, 60, ${{0.08 + 0.25*heatRatio}})`);
          glowGrad.addColorStop(1, "rgba(11, 17, 30, 0)");
          ctx.fillStyle = glowGrad;
          ctx.beginPath();
          ctx.arc(cx, cy, 134, 0, Math.PI * 2);
          ctx.fill();

          // Radial load force arrow at top (simulating PRONOSTIA pneumatic jack)
          const arrowAlpha = 0.75 + 0.25 * Math.sin(now * 0.005);
          ctx.save();
          ctx.strokeStyle = `rgba(255, 184, 77, ${{arrowAlpha}})`;
          ctx.fillStyle = `rgba(255, 184, 77, ${{arrowAlpha}})`;
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.moveTo(cx, 12);
          ctx.lineTo(cx, 44);
          ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(cx, 50);
          ctx.lineTo(cx - 6, 40);
          ctx.lineTo(cx + 6, 40);
          ctx.closePath();
          ctx.fill();
          ctx.font = "600 10px sans-serif";
          ctx.textAlign = "center";
          ctx.fillText(`LOAD ${{loadN.toFixed(0)}} N`, cx + 52, 26);
          ctx.restore();

          // Outer housing ring
          const rOuter = 104;
          const rOuterRace = 86;
          const rInnerRace = 52;
          const rShaft = 34;
          const rPitch = (rOuterRace + rInnerRace) * 0.5;
          const rBall = 13.5;

          const housingGrad = ctx.createLinearGradient(cx - rOuter, cy - rOuter, cx + rOuter, cy + rOuter);
          housingGrad.addColorStop(0, "#3A4B63");
          housingGrad.addColorStop(0.5, "#607796");
          housingGrad.addColorStop(1, "#2A384D");
          ctx.fillStyle = housingGrad;
          ctx.beginPath();
          ctx.arc(cx, cy, rOuter, 0, Math.PI * 2);
          ctx.arc(cx, cy, rOuterRace, 0, Math.PI * 2, true);
          ctx.fill();
          ctx.strokeStyle = "#86A0C2";
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(cx, cy, rOuter, 0, Math.PI * 2);
          ctx.stroke();

          // Outer race spall defect in top load zone (when degraded or Outer Race fault)
          const showOuterFault = severity > 0.25 || faultMode.includes("Outer");
          if (showOuterFault) {{
            const faultSize = 0.08 + 0.22 * severity;
            ctx.save();
            ctx.strokeStyle = stageId >= 2 ? "#FF4D6D" : "#FFB84D";
            ctx.lineWidth = 4;
            ctx.beginPath();
            ctx.arc(cx, cy, rOuterRace - 1, -Math.PI/2 - faultSize, -Math.PI/2 + faultSize);
            ctx.stroke();
            ctx.restore();
          }}

          // Raceway dark cavity
          ctx.fillStyle = "#0F1726";
          ctx.beginPath();
          ctx.arc(cx, cy, rOuterRace, 0, Math.PI * 2);
          ctx.arc(cx, cy, rInnerRace, 0, Math.PI * 2, true);
          ctx.fill();

          // Cage ring
          ctx.strokeStyle = "rgba(148, 175, 209, 0.38)";
          ctx.lineWidth = 5;
          ctx.beginPath();
          ctx.arc(cx, cy, rPitch, 0, Math.PI * 2);
          ctx.stroke();

          // 13 Rolling Elements
          const nBalls = 13;
          let flashHit = false;
          for (let i = 0; i < nBalls; i++) {{
            const theta = cageAngle + (i * Math.PI * 2) / nBalls;
            const bx = cx + rPitch * Math.cos(theta);
            const by = cy + rPitch * Math.sin(theta);

            // Detect ball passing top load zone for subtle impact pulse
            const normTheta = ((theta + Math.PI / 2) % (Math.PI * 2) + Math.PI * 2) % (Math.PI * 2);
            if (normTheta < 0.14 || normTheta > Math.PI * 2 - 0.14) {{
              flashHit = true;
            }}

            const isFaultyBall = (i === 0) && (faultMode.includes("Ball") || severity > 0.55);
            const ballGrad = ctx.createRadialGradient(bx - 4, by - 4, 2, bx, by, rBall);
            if (isFaultyBall) {{
              ballGrad.addColorStop(0, "#FFD2D9");
              ballGrad.addColorStop(0.55, "#FF5D7A");
              ballGrad.addColorStop(1, "#6E1326");
            }} else {{
              ballGrad.addColorStop(0, "#F4F8FD");
              ballGrad.addColorStop(0.55, "#94AAC4");
              ballGrad.addColorStop(1, "#304156");
            }}
            ctx.fillStyle = ballGrad;
            ctx.beginPath();
            ctx.arc(bx, by, rBall, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = isFaultyBall ? "#FF4D6D" : "#B9CCE0";
            ctx.lineWidth = 1;
            ctx.stroke();
          }}

          if (flashHit && severity > 0.25 && running) {{
            impactFlash = Math.min(1.0, 0.35 + severity * 0.65);
          }} else {{
            impactFlash *= 0.86;
          }}

          if (impactFlash > 0.05) {{
            ctx.fillStyle = `rgba(255, 77, 109, ${{impactFlash * 0.45}})`;
            ctx.beginPath();
            ctx.arc(cx, cy - rOuterRace + 2, 11 + severity * 8, 0, Math.PI * 2);
            ctx.fill();
          }}

          // Inner raceway (rotates with shaft)
          const innerGrad = ctx.createRadialGradient(cx, cy, rShaft, cx, cy, rInnerRace);
          innerGrad.addColorStop(0, "#2C3D55");
          innerGrad.addColorStop(1, "#6882A3");
          ctx.fillStyle = innerGrad;
          ctx.beginPath();
          ctx.arc(cx, cy, rInnerRace, 0, Math.PI * 2);
          ctx.arc(cx, cy, rShaft, 0, Math.PI * 2, true);
          ctx.fill();

          // Inner race fault marker
          if (faultMode.includes("Inner") || severity > 0.45) {{
            const ix = cx + (rInnerRace - 2) * Math.cos(shaftAngle);
            const iy = cy + (rInnerRace - 2) * Math.sin(shaftAngle);
            ctx.fillStyle = "#FF4D6D";
            ctx.beginPath();
            ctx.arc(ix, iy, 4.5 + severity * 2.5, 0, Math.PI * 2);
            ctx.fill();
          }}

          // Rotating shaft + keyway
          ctx.fillStyle = "#172235";
          ctx.beginPath();
          ctx.arc(cx, cy, rShaft, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = accent;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(cx, cy, rShaft, 0, Math.PI * 2);
          ctx.stroke();

          // Shaft rotation indicator spokes
          ctx.strokeStyle = "rgba(0, 212, 255, 0.65)";
          ctx.lineWidth = 2;
          for (let k = 0; k < 2; k++) {{
            const a = shaftAngle + k * Math.PI;
            ctx.beginPath();
            ctx.moveTo(cx + 12 * Math.cos(a), cy + 12 * Math.sin(a));
            ctx.lineTo(cx + (rShaft - 3) * Math.cos(a), cy + (rShaft - 3) * Math.sin(a));
            ctx.stroke();
          }}

          // Center Health Gauge readout
          ctx.fillStyle = "#F0F6FC";
          ctx.font = "700 15px sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(`${{health.toFixed(0)}}%`, cx, cy - 4);
          ctx.fillStyle = accent;
          ctx.font = "600 9px sans-serif";
          ctx.fillText("HEALTH", cx, cy + 11);

          // Left/Right side HUD bars inside canvas
          ctx.textAlign = "left";
          ctx.fillStyle = "#8BA1BC";
          ctx.font = "600 10px sans-serif";
          ctx.fillText("PREDICTED RUL", 14, 24);
          ctx.fillStyle = accent;
          ctx.font = "700 16px sans-serif";
          ctx.fillText("{predicted_rul_min:.1f} min", 14, 44);

          ctx.textAlign = "right";
          ctx.fillStyle = "#8BA1BC";
          ctx.font = "600 10px sans-serif";
          ctx.fillText("LIVE VIBRATION", canvas.width - 14, 24);
          ctx.fillStyle = rms > 2.5 ? "#FF4D6D" : (rms > 1.0 ? "#FFB84D" : "#2EE59D");
          ctx.font = "700 16px sans-serif";
          ctx.fillText(`${{rms.toFixed(2)}} g`, canvas.width - 14, 44);

          requestAnimationFrame(drawFrame);
        }}

        requestAnimationFrame(drawFrame);
      }})();
      </script>
    </body>
    </html>
    """
    components.html(html, height=height, scrolling=False)
