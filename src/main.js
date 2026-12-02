    import * as THREE from 'three';
    import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
    import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
    import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
    import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
    import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

    // =========================================================================
    // 1. CORE CAD PARTICLE ENGINE (PRNG, 3D SPATIAL HASH & PROCEDURAL BUILDER)
    // =========================================================================
    const PARTICLE_COUNT = 52000;
    const MOBILE_PARTICLE_COUNT = 28000;

    let _seed = 1337;
    function resetSeed(s = 1337) {
      _seed = (s >>> 0) || 1;
    }
    function rand() {
      let t = (_seed += 0x6D2B79F5);
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    function randRange(a, b) {
      return a + (b - a) * rand();
    }

    class SpatialHash {
      constructor(cellSize) {
        this.cellSize = cellSize;
        this.inv = 1.0 / cellSize;
        this.map = new Map();
      }
      _key(ix, iy, iz) {
        return `${ix},${iy},${iz}`;
      }
      tryInsert(x, y, z, minDist) {
        const ix = Math.floor(x * this.inv);
        const iy = Math.floor(y * this.inv);
        const iz = Math.floor(z * this.inv);
        const minSq = minDist * minDist;
        for (let dx = -1; dx <= 1; dx++) {
          for (let dy = -1; dy <= 1; dy++) {
            for (let dz = -1; dz <= 1; dz++) {
              const bucket = this.map.get(this._key(ix + dx, iy + dy, iz + dz));
              if (!bucket) continue;
              for (let i = 0; i < bucket.length; i += 3) {
                const vx = bucket[i] - x;
                const vy = bucket[i + 1] - y;
                const vz = bucket[i + 2] - z;
                if (vx * vx + vy * vy + vz * vz < minSq) return false;
              }
            }
          }
        }
        const k = this._key(ix, iy, iz);
        let b = this.map.get(k);
        if (!b) {
          b = [];
          this.map.set(k, b);
        }
        b.push(x, y, z);
        return true;
      }
    }

    function sampleRoundedRectPerimeter(hw, hh, r, step, phaseOffset = 0) {
      const cr = Math.max(0.001, Math.min(r, hw * 0.98, hh * 0.98));
      const sx = Math.max(0, hw - cr);
      const sy = Math.max(0, hh - cr);
      const arcLen = 0.5 * Math.PI * cr;
      const segs = [
        { type: 'line', len: 2 * sx, x0: -sx, y0: hh, x1: sx, y1: hh, nx: 0, ny: 1 },
        { type: 'arc',  len: arcLen, cx: sx,  cy: sy, a0: Math.PI * 0.5, a1: 0 },
        { type: 'line', len: 2 * sy, x0: hw,  y0: sy, x1: hw, y1: -sy, nx: 1, ny: 0 },
        { type: 'arc',  len: arcLen, cx: sx,  cy: -sy, a0: 0, a1: -Math.PI * 0.5 },
        { type: 'line', len: 2 * sx, x0: sx,  y0: -hh, x1: -sx, y1: -hh, nx: 0, ny: -1 },
        { type: 'arc',  len: arcLen, cx: -sx, cy: -sy, a0: -Math.PI * 0.5, a1: -Math.PI },
        { type: 'line', len: 2 * sy, x0: -hw, y0: -sy, x1: -hw, y1: sy, nx: -1, ny: 0 },
        { type: 'arc',  len: arcLen, cx: -sx, cy: sy, a0: Math.PI, a1: Math.PI * 0.5 }
      ];
      let totalLen = 0;
      for (const s of segs) totalLen += s.len;
      const count = Math.max(8, Math.round(totalLen / Math.max(step, 0.015)));
      const ds = totalLen / count;
      const out = [];
      for (let i = 0; i < count; i++) {
        let d = ((i + phaseOffset) * ds) % totalLen;
        if (d < 0) d += totalLen;
        for (const s of segs) {
          if (d <= s.len || s === segs[segs.length - 1]) {
            const t = s.len > 1e-6 ? Math.min(1, Math.max(0, d / s.len)) : 0;
            if (s.type === 'line') {
              out.push({
                x: s.x0 + (s.x1 - s.x0) * t,
                y: s.y0 + (s.y1 - s.y0) * t,
                nx: s.nx,
                ny: s.ny
              });
            } else {
              const a = s.a0 + (s.a1 - s.a0) * t;
              out.push({
                x: s.cx + Math.cos(a) * cr,
                y: s.cy + Math.sin(a) * cr,
                nx: Math.cos(a),
                ny: Math.sin(a)
              });
            }
            break;
          }
          d -= s.len;
        }
      }
      return out;
    }

    class CADBuilder {
      constructor(seed = 101, minDist = 0.032) {
        resetSeed(seed);
        this.minDist = minDist * 0.85;
        this.hash = new SpatialHash(this.minDist * 1.12);
        this.pts = [];
        this._euler = new THREE.Euler();
        this._quat = new THREE.Quaternion();
        this._v = new THREE.Vector3();
        this._n = new THREE.Vector3();
      }

      push(x, y, z, nx, ny, nz, reg = 0, prio = null, force = false) {
        if (!force && !this.hash.tryInsert(x, y, z, this.minDist)) return;
        const len = Math.hypot(nx, ny, nz) || 1.0;
        const pVal = prio !== null ? prio : (reg >= 3 ? randRange(0.01, 0.22) : randRange(0.06, 0.98));
        this.pts.push({
          x, y, z,
          nx: nx / len,
          ny: ny / len,
          nz: nz / len,
          reg,
          prio: pVal
        });
      }

      _emitLocal(ox, oy, oz, lx, ly, lz, lnx, lny, lnz, reg, prio, force, rx, ry, rz) {
        if (rx || ry || rz) {
          this._euler.set(rx, ry, rz, 'XYZ');
          this._quat.setFromEuler(this._euler);
          this._v.set(lx, ly, lz).applyQuaternion(this._quat);
          this._n.set(lnx, lny, lnz).applyQuaternion(this._quat);
          this.push(ox + this._v.x, oy + this._v.y, oz + this._v.z, this._n.x, this._n.y, this._n.z, reg, prio, force);
        } else {
          this.push(ox + lx, oy + ly, oz + lz, lnx, lny, lnz, reg, prio, force);
        }
      }

      addRoundedBox(ox, oy, oz, w, h, d, r = 0.1, step = 0.06, bodyReg = 0, edgeReg = 1, rx = 0, ry = 0, rz = 0) {
        const hw = w * 0.5, hh = h * 0.5, hd = d * 0.5;
        const rowStep = step * 0.866;
        let row = 0;
        for (let y = -hh; y <= hh + 1e-4; y += rowStep, row++) {
          const isEdgeY = Math.abs(y) > hh - step * 1.1;
          const ring = sampleRoundedRectPerimeter(hw, hd, r, step, (row % 2) * 0.5);
          for (const pt of ring) {
            const isCorner = Math.abs(pt.nx) > 0.35 && Math.abs(pt.ny) > 0.35;
            const reg = (isEdgeY || isCorner) ? edgeReg : bodyReg;
            this._emitLocal(ox, oy, oz, pt.x, y, pt.y, pt.nx, isEdgeY ? Math.sign(y) * 0.25 : 0, pt.ny, reg, null, false, rx, ry, rz);
          }
        }
        // Top & bottom caps
        const nxCount = Math.max(2, Math.round((w - r) / step));
        const nzCount = Math.max(2, Math.round((d - r) / step));
        for (const sy of [-1, 1]) {
          for (let ix = 0; ix <= nxCount; ix++) {
            const lx = -hw + r * 0.5 + (ix / nxCount) * Math.max(0.01, w - r);
            for (let iz = 0; iz <= nzCount; iz++) {
              const lz = -hd + r * 0.5 + (iz / nzCount) * Math.max(0.01, d - r);
              const isEdge = ix === 0 || ix === nxCount || iz === 0 || iz === nzCount;
              this._emitLocal(ox, oy, oz, lx, sy * hh, lz, 0, sy, 0, isEdge ? edgeReg : bodyReg, null, false, rx, ry, rz);
            }
          }
        }
      }

      addRoundedFrame(ox, oy, oz, w, h, r = 0.08, step = 0.036, frameReg = 1, glassReg = 2, rx = 0, ry = 0, rz = 0) {
        const hw = w * 0.5, hh = h * 0.5;
        const ring = sampleRoundedRectPerimeter(hw, hh, r, step, 0);
        for (const pt of ring) {
          this._emitLocal(ox, oy, oz, pt.x, pt.y, 0, 0, 0, 1, frameReg, 0.012, true, rx, ry, rz);
        }
        if (glassReg !== null && glassReg !== undefined) {
          const gStep = Math.max(step * 2.1, 0.072);
          let row = 0;
          for (let ly = -hh + gStep * 0.6; ly <= hh - gStep * 0.6; ly += gStep * 0.866, row++) {
            const xOff = (row % 2) * gStep * 0.5;
            for (let lx = -hw + gStep * 0.6 + xOff; lx <= hw - gStep * 0.6; lx += gStep) {
              this._emitLocal(ox, oy, oz, lx, ly, -0.006, 0, 0, 1, glassReg, randRange(0.18, 0.90), false, rx, ry, rz);
            }
          }
        }
      }

      addScreenUI(ox, oy, oz, w, h, style = 'kiosk', rx = 0, ry = 0, rz = 0) {
        const emitUI = (lx, ly, reg = 4) => {
          this._emitLocal(ox, oy, oz, lx, ly, 0.006, 0, 0, 1, reg, 0.008, true, rx, ry, rz);
        };
        const line = (x0, y0, x1, y1, n, reg = 4) => {
          for (let i = 0; i <= n; i++) {
            const t = i / n;
            emitUI(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, reg);
          }
        };
        if (style === 'ecg') {
          const n = 34;
          for (let i = 0; i <= n; i++) {
            const t = i / n;
            const lx = (t - 0.5) * w * 0.88;
            let ly = 0;
            if (t > 0.34 && t < 0.40) ly = h * 0.14;
            else if (t >= 0.40 && t < 0.46) ly = -h * 0.24;
            else if (t >= 0.46 && t < 0.52) ly = h * 0.36;
            else if (t >= 0.52 && t < 0.58) ly = -h * 0.16;
            else if (t >= 0.66 && t < 0.76) ly = Math.sin(((t - 0.66) / 0.10) * Math.PI) * h * 0.16;
            emitUI(lx, ly, (t > 0.42 && t < 0.56) ? 3 : 4);
          }
          line(-w * 0.42, h * 0.36, -w * 0.08, h * 0.36, 7, 1);
          line( w * 0.16, h * 0.36,  w * 0.42, h * 0.36, 5, 3);
        } else if (style === 'pos') {
          for (let i = 0; i < 24; i++) {
            const a = (i / 24) * Math.PI * 2;
            emitUI(Math.cos(a) * Math.min(w, h) * 0.22, h * 0.12 + Math.sin(a) * Math.min(w, h) * 0.22, 4);
          }
          line(-w * 0.30, -h * 0.24, w * 0.30, -h * 0.24, 10, 3);
          line(-w * 0.20, -h * 0.36, w * 0.20, -h * 0.36, 8, 1);
        } else {
          // Kiosk dashboard tiles
          line(-w * 0.40, h * 0.36, w * 0.40, h * 0.36, 12, 3);
          line(-w * 0.38, h * 0.06, -w * 0.04, h * 0.06, 6, 4);
          line( w * 0.04, h * 0.06,  w * 0.38, h * 0.06, 6, 4);
          line(-w * 0.38, -h * 0.14, w * 0.38, -h * 0.14, 10, 1);
          line(-w * 0.28, -h * 0.34, w * 0.28, -h * 0.34, 10, 3);
        }
      }

      addLathe(ox, oy, oz, profile, step = 0.05, defaultReg = 0, rx = 0, ry = 0, rz = 0) {
        let row = 0;
        for (let s = 0; s < profile.length - 1; s++) {
          const [r0, y0, reg0] = profile[s];
          const [r1, y1, reg1] = profile[s + 1];
          const segLen = Math.hypot(r1 - r0, y1 - y0);
          const stepsY = Math.max(1, Math.round(segLen / (step * 0.866)));
          const dr = r1 - r0, dy = y1 - y0;
          const nLen = Math.hypot(dr, dy) || 1.0;
          const nr = dy / nLen;
          const ny = -dr / nLen;
          for (let i = 0; i <= stepsY; i++, row++) {
            const t = i / stepsY;
            const r = r0 + dr * t;
            const y = y0 + dy * t;
            const reg = (t < 0.5 ? (reg0 ?? defaultReg) : (reg1 ?? defaultReg));
            const circ = 2 * Math.PI * Math.max(r, 0.03);
            const nAng = Math.max(8, Math.round(circ / step));
            const offset = (row % 2) * 0.5;
            for (let k = 0; k < nAng; k++) {
              const a = ((k + offset) / nAng) * Math.PI * 2;
              const ca = Math.cos(a), sa = Math.sin(a);
              this._emitLocal(ox, oy, oz, ca * r, y, sa * r, ca * nr, ny, sa * nr, reg, null, false, rx, ry, rz);
            }
          }
        }
      }

      addTaperedBeam(p0, p1, r0, r1, step = 0.048, reg = 0) {
        const a = new THREE.Vector3(...p0);
        const b = new THREE.Vector3(...p1);
        const dir = new THREE.Vector3().subVectors(b, a);
        const len = dir.length();
        if (len < 1e-4) return;
        dir.normalize();
        const ref = Math.abs(dir.y) > 0.9 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0);
        const u = new THREE.Vector3().crossVectors(ref, dir).normalize();
        const v = new THREE.Vector3().crossVectors(dir, u).normalize();
        const nLen = Math.max(2, Math.round(len / (step * 0.866)));
        for (let i = 0; i <= nLen; i++) {
          const t = i / nLen;
          const r = r0 + (r1 - r0) * t;
          const cx = a.x + dir.x * len * t;
          const cy = a.y + dir.y * len * t;
          const cz = a.z + dir.z * len * t;
          const nAng = Math.max(6, Math.round((2 * Math.PI * Math.max(r, 0.02)) / step));
          const off = (i % 2) * 0.5;
          for (let k = 0; k < nAng; k++) {
            const ang = ((k + off) / nAng) * Math.PI * 2;
            const ca = Math.cos(ang), sa = Math.sin(ang);
            const nx = u.x * ca + v.x * sa;
            const ny = u.y * ca + v.y * sa;
            const nz = u.z * ca + v.z * sa;
            this.push(cx + nx * r, cy + ny * r, cz + nz * r, nx, ny, nz, reg);
          }
        }
      }

      addBezierTube(p0, p1, p2, p3, radius = 0.024, step = 0.04, reg = 3, force = false) {
        const curve = new THREE.CubicBezierCurve3(
          new THREE.Vector3(...p0),
          new THREE.Vector3(...p1),
          new THREE.Vector3(...p2),
          new THREE.Vector3(...p3)
        );
        const len = curve.getLength();
        const nLen = Math.max(6, Math.round(len / Math.max(step * 0.85, 0.02)));
        const nRing = radius <= 0.018 ? 4 : Math.max(6, Math.round((2 * Math.PI * radius) / Math.max(step, 0.03)));
        for (let i = 0; i <= nLen; i++) {
          const t = i / nLen;
          const pt = curve.getPoint(t);
          const tan = curve.getTangent(t).normalize();
          const ref = Math.abs(tan.y) > 0.9 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0);
          const u = new THREE.Vector3().crossVectors(ref, tan).normalize();
          const v = new THREE.Vector3().crossVectors(tan, u).normalize();
          for (let k = 0; k < nRing; k++) {
            const ang = ((k + (i % 2) * 0.5) / nRing) * Math.PI * 2;
            const nx = u.x * Math.cos(ang) + v.x * Math.sin(ang);
            const ny = u.y * Math.cos(ang) + v.y * Math.sin(ang);
            const nz = u.z * Math.cos(ang) + v.z * Math.sin(ang);
            this.push(pt.x + nx * radius, pt.y + ny * radius, pt.z + nz * radius, nx, ny, nz, reg, force ? 0.015 : null, force);
          }
        }
      }

      addBeacon(cx, cy, cz, radius = 0.08, count = 28, reg = 4) {
        const golden = Math.PI * (3 - Math.sqrt(5));
        for (let i = 0; i < count; i++) {
          const y = 1 - (i / Math.max(count - 1, 1)) * 2;
          const rr = Math.sqrt(Math.max(0, 1 - y * y));
          const th = golden * i;
          const nx = Math.cos(th) * rr;
          const nz = Math.sin(th) * rr;
          this.push(cx + nx * radius, cy + y * radius, cz + nz * radius, nx, y, nz, reg, 0.008, true);
        }
      }

      addGearX(cx, cy, cz, outerR, innerR, width, teeth, step = 0.042, reg = 3, hubReg = 1) {
        const td = outerR * 0.16;
        const pr = outerR - td * 0.5;
        const samples = teeth * 8;
        const layers = Math.max(2, Math.round(width / Math.max(step, 0.04)));
        for (let ix = 0; ix <= layers; ix++) {
          const x = cx - width * 0.5 + (ix / layers) * width;
          for (let i = 0; i < samples; i++) {
            const a = (i / samples) * Math.PI * 2;
            const r = pr + Math.tanh(Math.sin(a * teeth) * 3.8) * (td * 0.5);
            const ca = Math.cos(a), sa = Math.sin(a);
            this.push(x, cy + ca * r, cz + sa * r, ix === layers ? 0.3 : -0.3, ca, sa, reg, 0.04);
          }
        }
        const hubN = Math.max(10, Math.round((2 * Math.PI * innerR) / step));
        for (let i = 0; i < hubN; i++) {
          const a = (i / hubN) * Math.PI * 2;
          this.push(cx + width * 0.5, cy + Math.cos(a) * innerR, cz + Math.sin(a) * innerR, 1, 0, 0, hubReg, 0.02, true);
          this.push(cx - width * 0.5, cy + Math.cos(a) * innerR, cz + Math.sin(a) * innerR, -1, 0, 0, hubReg, 0.02, true);
        }
      }

      finalize() {
        const pos = new Float32Array(PARTICLE_COUNT * 3);
        const norm = new Float32Array(PARTICLE_COUNT * 3);
        const reg = new Float32Array(PARTICLE_COUNT);
        const prio = new Float32Array(PARTICLE_COUNT);
        const n = this.pts.length;
        if (n === 0) return { pos, norm, reg, prio };

        // Deterministic shuffle so partial density cuts stay spatially uniform while keeping low-prio details
        const indices = new Uint32Array(n);
        for (let i = 0; i < n; i++) indices[i] = i;
        for (let i = n - 1; i > 0; i--) {
          const j = Math.floor(rand() * (i + 1));
          const tmp = indices[i];
          indices[i] = indices[j];
          indices[j] = tmp;
        }
        // Sort so high-priority detail particles (small prio) are never dropped if n > PARTICLE_COUNT
        indices.sort((a, b) => this.pts[a].prio - this.pts[b].prio);

        const usable = Math.min(n, PARTICLE_COUNT);
        // Primary CAD surface shell with subtle tangent micro-jitter (dissolves rigid grid rows into silky volumetric stardust)
        for (let i = 0; i < usable; i++) {
          const p = this.pts[indices[i]];
          const nx = p.nx, ny = p.ny, nz = p.nz;
          // Local tangent basis for tight surface-hugging micro-dispersion
          let tx, ty, tz;
          if (Math.abs(ny) > 0.9) {
            tx = 1; ty = 0; tz = 0;
          } else {
            tx = -nz; ty = 0; tz = nx;
          }
          const tLen = Math.hypot(tx, ty, tz) || 1;
          tx /= tLen; ty /= tLen; tz /= tLen;
          const bx = ny * tz - nz * ty;
          const by = nz * tx - nx * tz;
          const bz = nx * ty - ny * tx;

          const jitterAmp = (p.reg >= 3 ? 0.0028 : 0.0062);
          const ju = (rand() - 0.5) * 2.0 * jitterAmp;
          const jv = (rand() - 0.5) * 2.0 * jitterAmp;
          const jn = (rand() - 0.5) * 0.004;

          pos[i * 3]     = p.x + tx * ju + bx * jv + nx * jn;
          pos[i * 3 + 1] = p.y + ty * ju + by * jv + ny * jn;
          pos[i * 3 + 2] = p.z + tz * ju + bz * jv + nz * jn;
          norm[i * 3] = nx;
          norm[i * 3 + 1] = ny;
          norm[i * 3 + 2] = nz;
          reg[i] = p.reg;
          prio[i] = p.prio * 0.62;
        }
        // Volumetric sub-surface stardust densification: fill remaining slots with fine tangent-hugging companion dust
        // so EVERY 3D model becomes an ultra-dense 52k holographic cloud instead of leaving half the pool unused!
        for (let i = usable; i < PARTICLE_COUNT; i++) {
          const src = this.pts[indices[i % usable]];
          const nx = src.nx, ny = src.ny, nz = src.nz;
          let tx, ty, tz;
          if (Math.abs(ny) > 0.9) {
            tx = 1; ty = 0; tz = 0;
          } else {
            tx = -nz; ty = 0; tz = nx;
          }
          const tLen = Math.hypot(tx, ty, tz) || 1;
          tx /= tLen; ty /= tLen; tz /= tLen;
          const bx = ny * tz - nz * ty;
          const by = nz * tx - nx * tz;
          const bz = nx * ty - ny * tx;

          const spread = (src.reg >= 3 ? 0.011 : 0.025);
          const ang = rand() * Math.PI * 2;
          const rad = Math.sqrt(rand()) * spread;
          const offU = Math.cos(ang) * rad;
          const offV = Math.sin(ang) * rad;
          // Subtle inner volumetric depth so edges feel carved in 3D space
          const offN = (rand() - 0.58) * (src.reg >= 3 ? 0.008 : 0.024);

          pos[i * 3]     = src.x + tx * offU + bx * offV + nx * offN;
          pos[i * 3 + 1] = src.y + ty * offU + by * offV + ny * offN;
          pos[i * 3 + 2] = src.z + tz * offU + bz * offV + nz * offN;
          norm[i * 3] = nx;
          norm[i * 3 + 1] = ny;
          norm[i * 3 + 2] = nz;
          reg[i] = src.reg;
          prio[i] = 0.24 + ((i - usable) / Math.max(PARTICLE_COUNT - usable, 1)) * 0.74;
        }
        return { pos, norm, reg, prio };
      }
    }

    // =========================================================================
    // 2. STUDIO-GRADE LIBRARY OF 36 DISTINCT CAD MODELS (A/B/C/D SYSTEM)
    // =========================================================================
    const MODEL_LABELS = {
      power_engine:       'POWER Core',
      emv_card:           'Tarjeta EMV contactless',
      server_rack:        'Rack 19" de telemetría',
      pcb_motherboard:    'Placa industrial CPU',
      barcode_scanner:    'Escáner 2D con base',
      thermal_printer:    'Impresora térmica industrial',
      cash_vault:         'Bóveda y validador de efectivo',
      toolkit_case:       'Kit técnico de campo',
      oscilloscope_bench: 'Osciloscopio de laboratorio',
      biometric_scanner:  'Escáner biométrico IR',
      industrial_tablet:  'Consola de telemetría',
      satellite_dish:     'Enlace federal de datos',
      cnc_spindle:        'Husillo CNC 5 ejes',
      power_hub:          'Arquitectura modular POWER',
      triad_modules:      'Ecosistema POWER',
      plates_wall:        'Clientes institucionales',
      diagnostic_meter:   'Diagnóstico de campo',
      robot_arm:          'Ensamble industrial 6 ejes',
      pcb_integration:    'Integración electrónica',
      pos_terminal:       'Terminal POS transaccional',
      omega_lineup:       'Familia Omega completa',
      project_crate:      'Proyecto llave en mano',
      support_headset:    'Mesa técnica y soporte',
      signal_envelope:    'Contacto técnico POWER',
      open_cabinet:       'Gabinete en servicio',
      argentina_network:  'Red federal Argentina',
      exploded_gearbox:   'Motor-reductor industrial',
      pipeline_4step:     'Diseño, CAD y fabricación',
      payment_flow:       'Flujo transaccional EMV',
      omega_kiosk:        'Terminal autogestión Omega',
      omega_box:          'Omega-BOX lockers inteligentes',
      omega_dispenser:    'Omega Dispenser de tarjetas',
      omega_egate:        'Omega-47-ABC e-Gate biométrico',
      omega_health_booth: 'Omega-1000 cabina de salud',
      kiosk_network:      'Red de terminales Omega',
      timeline_totem:     'Trayectoria de 26 años',
      blueprint_board:    'Especificación técnica',
      modular_config:     'Chasis y periféricos modulares'
    };

    const MODEL_VIEW = {
      power_engine:       { yaw: -0.34, pitch: 0.14, scale: 1.05 },
      emv_card:           { yaw: -0.32, pitch: 0.14, scale: 1.08 },
      server_rack:        { yaw: -0.40, pitch: 0.08, scale: 1.00 },
      pcb_motherboard:    { yaw:  0.26, pitch: 0.34, scale: 1.04 },
      barcode_scanner:    { yaw: -0.44, pitch: 0.10, scale: 1.04 },
      thermal_printer:    { yaw: -0.38, pitch: 0.16, scale: 1.02 },
      cash_vault:         { yaw: -0.36, pitch: 0.10, scale: 1.00 },
      toolkit_case:       { yaw: -0.30, pitch: 0.22, scale: 1.00 },
      oscilloscope_bench: { yaw: -0.26, pitch: 0.12, scale: 1.02 },
      biometric_scanner:  { yaw: -0.34, pitch: 0.16, scale: 1.04 },
      industrial_tablet:  { yaw: -0.28, pitch: 0.14, scale: 1.04 },
      satellite_dish:     { yaw: -0.38, pitch: 0.12, scale: 1.02 },
      cnc_spindle:        { yaw: -0.40, pitch: 0.12, scale: 1.00 },
      power_hub:          { yaw: -0.36, pitch: 0.14, scale: 1.00 },
      triad_modules:      { yaw: -0.18, pitch: 0.08, scale: 0.96 },
      plates_wall:        { yaw:  0.22, pitch: 0.05, scale: 1.00 },
      diagnostic_meter:   { yaw: -0.30, pitch: 0.14, scale: 1.02 },
      robot_arm:          { yaw: -0.44, pitch: 0.10, scale: 1.00 },
      pcb_integration:    { yaw:  0.28, pitch: 0.22, scale: 1.00 },
      pos_terminal:       { yaw: -0.46, pitch: 0.06, scale: 1.04 },
      omega_lineup:       { yaw: -0.20, pitch: 0.08, scale: 0.94 },
      project_crate:      { yaw: -0.40, pitch: 0.16, scale: 0.98 },
      support_headset:    { yaw: -0.34, pitch: 0.10, scale: 1.06 },
      signal_envelope:    { yaw:  0.24, pitch: 0.08, scale: 1.04 },
      open_cabinet:       { yaw: -0.34, pitch: 0.08, scale: 0.98 },
      argentina_network:  { yaw:  0.00, pitch: 0.00, scale: 1.14 },
      exploded_gearbox:   { yaw: -0.36, pitch: 0.18, scale: 1.00 },
      pipeline_4step:     { yaw: -0.16, pitch: 0.14, scale: 0.95 },
      payment_flow:       { yaw: -0.20, pitch: 0.10, scale: 0.96 },
      omega_kiosk:        { yaw: -0.38, pitch: 0.06, scale: 1.00 },
      omega_box:          { yaw: -0.32, pitch: 0.06, scale: 0.96 },
      omega_dispenser:    { yaw: -0.36, pitch: 0.08, scale: 1.00 },
      omega_egate:        { yaw: -0.40, pitch: 0.12, scale: 0.98 },
      omega_health_booth: { yaw: -0.40, pitch: 0.10, scale: 0.96 },
      kiosk_network:      { yaw: -0.24, pitch: 0.18, scale: 0.96 },
      timeline_totem:     { yaw: -0.30, pitch: 0.08, scale: 1.02 },
      blueprint_board:    { yaw: -0.34, pitch: 0.22, scale: 1.04 },
      modular_config:     { yaw: -0.32, pitch: 0.14, scale: 0.98 }
    };

    // High-accuracy Earth continents + Argentina polygon + 10 key cities
    const ARGENTINA_POLY_2D = [
      [-66.2, -21.8], [-62.6, -22.2], [-57.6, -25.3], [-54.5, -25.6], [-53.7, -26.2],
      [-55.6, -27.4], [-57.8, -30.2], [-58.4, -34.2], [-56.8, -36.4], [-57.5, -38.1],
      [-62.0, -39.0], [-65.0, -40.8], [-63.6, -42.5], [-65.3, -43.4], [-67.5, -46.0],
      [-65.8, -47.2], [-67.8, -49.5], [-68.4, -52.4], [-65.2, -54.7], [-68.6, -55.0],
      [-68.6, -52.6], [-72.2, -51.6], [-73.3, -49.2], [-71.8, -45.5], [-71.8, -41.0],
      [-71.2, -37.0], [-70.0, -32.8], [-69.6, -28.0], [-68.4, -24.5], [-67.2, -22.8]
    ];

    const CONTINENTS_2D = [
      // South America
      [[-80,10],[-75,11],[-62,10],[-50,2],[-35,-6],[-38,-15],[-41,-22],[-52,-33],[-58,-38],[-65,-42],[-67,-55],[-74,-53],[-73,-40],[-71,-18],[-81,-5]],
      // North & Central America
      [[-166,65],[-140,70],[-95,68],[-60,48],[-76,35],[-81,25],[-97,26],[-88,16],[-78,8],[-84,10],[-105,20],[-117,32],[-125,49],[-150,60]],
      // Africa
      [[-17,15],[-6,35],[10,37],[32,31],[43,12],[51,11],[41,-2],[40,-16],[33,-26],[20,-35],[14,-22],[9,-4],[10,4],[-8,5],[-17,14]],
      // Europe
      [[-9,37],[3,43],[15,38],[24,38],[30,45],[40,48],[50,55],[40,68],[20,70],[5,61],[-5,48]],
      // Asia
      [[30,45],[60,72],[120,73],[170,66],[142,50],[122,38],[121,22],[105,10],[96,16],[80,8],[68,24],[48,30],[36,36]],
      // Australia
      [[114,-22],[130,-12],[142,-11],[153,-27],[148,-38],[135,-34],[115,-34]]
    ];

    const ARG_CITIES = [
      { name: 'Buenos Aires', lon: -58.38, lat: -34.60, major: true },
      { name: 'Córdoba',      lon: -64.18, lat: -31.42, major: true },
      { name: 'Rosario',      lon: -60.65, lat: -32.95, major: true },
      { name: 'Mendoza',      lon: -68.85, lat: -32.89, major: true },
      { name: 'Tucumán',      lon: -65.22, lat: -26.81, major: false },
      { name: 'Salta',        lon: -65.41, lat: -24.78, major: false },
      { name: 'Mar del Plata',lon: -57.55, lat: -38.00, major: false },
      { name: 'Neuquén',      lon: -68.06, lat: -38.95, major: false },
      { name: 'Bariloche',    lon: -71.31, lat: -41.13, major: false },
      { name: 'Ushuaia',      lon: -68.30, lat: -54.80, major: true }
    ];

    function pointInPoly2D(x, y, poly) {
      let inside = false;
      for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
        const xi = poly[i][0], yi = poly[i][1];
        const xj = poly[j][0], yj = poly[j][1];
        if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-9) + xi) {
          inside = !inside;
        }
      }
      return inside;
    }

    function latLonToGlobe(latDeg, lonDeg, R) {
      const lat = THREE.MathUtils.degToRad(latDeg);
      const lon = THREE.MathUtils.degToRad(lonDeg);
      // Orient South America / Argentina cleanly facing +Z
      const lonShifted = lon + THREE.MathUtils.degToRad(64.0);
      const cl = Math.cos(lat);
      return [
        R * cl * Math.sin(lonShifted),
        R * Math.sin(lat),
        R * cl * Math.cos(lonShifted)
      ];
    }

    // Reusable high-craft POS terminal helper (exact flagship silhouette)
    function appendFlagshipPOS(b, ox = 0, oy = 0, oz = 0, scale = 1.0, rotY = 0) {
      const Y_MIN = -2.14, Y_MAX = 2.18;
      const cosY = Math.cos(rotY), sinY = Math.sin(rotY);
      const emit = (lx, ly, lz, lnx, lny, lnz, reg, prio = null, force = false) => {
        const rx = lx * cosY + lz * sinY;
        const rz = -lx * sinY + lz * cosY;
        const rnx = lnx * cosY + lnz * sinY;
        const rnz = -lnx * sinY + lnz * cosY;
        b.push(ox + rx * scale, oy + ly * scale, oz + rz * scale, rnx, lny, rnz, reg, prio, force);
      };

      const getProfile = (y) => {
        const t = THREE.MathUtils.clamp((y - Y_MIN) / (Y_MAX - Y_MIN), 0, 1);
        let zF = THREE.MathUtils.lerp(0.84, 0.06, t);
        if (y > 1.24) {
          const hT = (y - 1.24) / (Y_MAX - 1.24);
          zF += Math.sin(hT * Math.PI) * 0.14 - hT * hT * 0.30;
        }
        let zB = THREE.MathUtils.lerp(0.06, -0.78, t);
        if (y > 0.65) zB -= Math.sin(((y - 0.65) / (Y_MAX - 0.65)) * Math.PI * 0.85) * 0.34;
        let hw = 0.88;
        if (y > 1.66) hw -= Math.pow((y - 1.66) / (Y_MAX - 1.66), 2) * 0.14;
        const r = y > 1.32 ? 0.24 : 0.16;
        return { hw, hd: (zF - zB) * 0.5, zMid: (zF + zB) * 0.5, zF, zB, r };
      };

      const step = 0.060 / Math.max(scale, 0.7);
      const rowStep = step * 0.866;
      const SCR_Y0 = -1.46, SCR_Y1 = 1.12, SCR_HW = 0.72, SCR_R = 0.14;

      // 1) Main ergonomic lofted body (with screen cutout, silver side rails, orange accents, slots)
      let row = 0;
      for (let y = Y_MIN; y <= Y_MAX + 1e-4; y += rowStep, row++) {
        const prof = getProfile(y);
        const ring = sampleRoundedRectPerimeter(prof.hw, prof.hd, prof.r, step, (row % 2) * 0.5);
        for (const pt of ring) {
          const lx = pt.x;
          const lz = prof.zMid + pt.y;
          const lnx = pt.nx;
          const lnz = pt.ny;

          // Cut out the front screen area so the glass & UI remain razor-sharp
          if (lnz > 0.55 && y > SCR_Y0 && y < SCR_Y1 && Math.abs(lx) < SCR_HW) {
            continue;
          }

          let reg = 0;
          let prio = null;
          let force = false;

          // Top & bottom signature POWER orange trim stripes
          if (lnz > 0.45 && Math.abs(lx) < 0.64 && ((y > 1.24 && y < 1.33) || (y > -2.10 && y < -2.01))) {
            reg = 3; prio = 0.012; force = true;
          }
          // Bottom EMV card reader slot
          else if (lnz > 0.65 && y > -1.86 && y < -1.75 && Math.abs(lx) < 0.56) {
            reg = 5; prio = 0.02; force = true;
          }
          // Right side recessed slot + orange side power button
          else if (lnx > 0.65 && y > 0.14 && y < 0.94 && Math.abs(lz - prof.zMid) < 0.18) {
            if (y > 0.24 && y < 0.50) {
              reg = 3; prio = 0.014; force = true;
            } else {
              reg = 5; prio = 0.025; force = true;
            }
          }
          // Brushed silver sculptural side rails
          else if (Math.abs(lnx) > 0.52 && y > -1.88 && y < 1.74) {
            reg = 1;
          }

          emit(lx, y, lz, lnx, 0, lnz, reg, prio, force);
        }
      }

      // 2) Top & bottom end caps
      const topP = getProfile(Y_MAX);
      const botP = getProfile(Y_MIN);
      for (let ix = -5; ix <= 5; ix++) {
        for (let iz = -3; iz <= 3; iz++) {
          const tx = (ix / 5) * (topP.hw - 0.12);
          const tz = topP.zMid + (iz / 3) * (topP.hd - 0.10);
          emit(tx, Y_MAX, tz, 0, 1, 0, 0);
          const bx = (ix / 5) * (botP.hw - 0.12);
          const bz = botP.zMid + (iz / 3) * (botP.hd - 0.10);
          emit(bx, Y_MIN, bz, 0, -1, 0, 0);
        }
      }

      // 3) Tilted Front Touchscreen: Crisp Titanium Bezel + Sapphire Glass + Payment UI
      const scrMidY = (SCR_Y0 + SCR_Y1) * 0.5;
      const scrH = SCR_Y1 - SCR_Y0;
      const scrW = SCR_HW * 2.0;
      const zBot = getProfile(SCR_Y0).zF;
      const zTop = getProfile(SCR_Y1).zF;
      const scrTilt = Math.atan2(zBot - zTop, scrH);
      const scrMidZ = (zBot + zTop) * 0.5 + 0.015;

      const bezelRing = sampleRoundedRectPerimeter(SCR_HW, scrH * 0.5, SCR_R, 0.036 / Math.max(scale, 0.7), 0);
      for (const pt of bezelRing) {
        const ly = scrMidY + pt.y;
        const lz = scrMidZ - pt.y * Math.sin(scrTilt);
        emit(pt.x, ly, lz, 0, Math.sin(scrTilt), Math.cos(scrTilt), 1, 0.008, true);
      }

      const gStep = 0.072 / Math.max(scale, 0.7);
      let gRow = 0;
      for (let gy = -scrH * 0.46; gy <= scrH * 0.46; gy += gStep * 0.866, gRow++) {
        const xOff = (gRow % 2) * gStep * 0.5;
        for (let gx = -SCR_HW + 0.08 + xOff; gx <= SCR_HW - 0.08; gx += gStep) {
          const ly = scrMidY + gy;
          const lz = scrMidZ - gy * Math.sin(scrTilt) - 0.006;
          emit(gx, ly, lz, 0, Math.sin(scrTilt), Math.cos(scrTilt), 2, randRange(0.14, 0.88), false);
        }
      }

      // Payment UI on POS screen (contactless ring, amount bar, confirm button)
      const emitScrUI = (ux, uy, reg = 4) => {
        const ly = scrMidY + uy;
        const lz = scrMidZ - uy * Math.sin(scrTilt) + 0.012;
        emit(ux, ly, lz, 0, Math.sin(scrTilt), Math.cos(scrTilt), reg, 0.006, true);
      };
      for (let i = 0; i < 32; i++) {
        const a = (i / 32) * Math.PI * 2;
        emitScrUI(Math.cos(a) * 0.28, 0.30 + Math.sin(a) * 0.28, 4);
      }
      for (let i = 0; i <= 14; i++) {
        const t = i / 14;
        emitScrUI(-0.42 + t * 0.84, -0.32, 3);
        emitScrUI(-0.30 + t * 0.60, -0.58, 1);
      }

      // 4) Contactless NFC Icon on upper sloped forehead
      const nfcY = 1.66;
      const nfcZ = getProfile(nfcY).zF + 0.025;
      for (let i = 0; i < 32; i++) {
        const a = (i / 32) * Math.PI * 2;
        emit(Math.cos(a) * 0.23, nfcY + Math.sin(a) * 0.16, nfcZ - Math.sin(a) * 0.06, 0, 0.45, 0.89, 1, 0.008, true);
      }
      for (let w = 0; w < 4; w++) {
        const rad = 0.045 + w * 0.036;
        for (let s = -5; s <= 5; s++) {
          const a = (s / 5) * 0.72;
          const dx = -0.05 + Math.cos(a) * rad;
          const dy = Math.sin(a) * rad;
          emit(dx, nfcY + dy * 0.75, nfcZ - dy * 0.30, 0, 0.45, 0.89, 4, 0.005, true);
        }
      }

      // 5) Rear ergonomic support stand
      for (let y = -2.10; y <= -0.68; y += rowStep * 1.15) {
        const t = (y - (-2.10)) / 1.42;
        const hw = THREE.MathUtils.lerp(0.68, 0.44, t);
        const zBack = THREE.MathUtils.lerp(-0.62, -0.18, t);
        const zFront = getProfile(y).zB;
        const hd = Math.max(0.06, (zFront - zBack) * 0.5);
        const zMid = (zFront + zBack) * 0.5;
        const ring = sampleRoundedRectPerimeter(hw, hd, 0.10, step * 1.1, 0);
        for (const pt of ring) {
          emit(pt.x, y, zMid + pt.y, pt.nx, -0.15, pt.ny, 0);
        }
      }
    }

    const modelCache = new Map();

    function buildModel(id) {
      if (modelCache.has(id)) return modelCache.get(id);
      let data;

      switch (id) {
        // 0-A) MONUMENTAL HOME HERO: Precision Industrial Mechatronic Core (Stator + Copper Coils + Planetary Gears + Silicon CPU Die)
        case 'power_engine': {
          const b = new CADBuilder(201, 0.030);
          // Heavy CNC-Machined Outer Stator Drum (Sculptural monumental presence)
          b.addLathe(0, 0, 0, [
            [1.68, -0.84, 1], [2.04, -0.68, 0], [2.08, -0.38, 0],
            [2.00, -0.34, 3], [2.00,  0.34, 3], [2.08,  0.38, 0],
            [2.04,  0.68, 0], [1.68,  0.84, 1], [1.48,  0.76, 1]
          ], 0.056, 0, Math.PI * 0.5, 0, 0);

          // 16 Radial Machined Cooling Fins + Copper Stator Windings & Titanium Flange Bolts
          for (let i = 0; i < 16; i++) {
            const a = (i / 16) * Math.PI * 2;
            const ca = Math.cos(a), sa = Math.sin(a);
            b.addTaperedBeam([ca * 2.08, sa * 2.08, -0.60], [ca * 2.08, sa * 2.08, 0.60], 0.040, 0.040, 0.054, 1);
            // Internal copper electromagnetic stator coil teeth
            b.addTaperedBeam([ca * 1.56, sa * 1.56, -0.42], [ca * 1.56, sa * 1.56, 0.42], 0.058, 0.058, 0.056, i % 2 === 0 ? 3 : 0);
            if (i % 2 === 0) {
              b.addBeacon(ca * 1.80, sa * 1.80, 0.84, 0.058, 22, 4);
              b.addBeacon(ca * 1.80, sa * 1.80, -0.84, 0.058, 18, 1);
            }
          }

          // Internal High-Precision Planetary Ring & 3 Satellite Spur Gears (Z-axis)
          const addZGear = (cx, cy, cz, outerR, innerR, depth, teeth, reg, hubReg) => {
            const td = outerR * 0.14;
            const pr = outerR - td * 0.5;
            const samples = teeth * 8;
            const layers = Math.max(2, Math.round(depth / 0.055));
            for (let iz = 0; iz <= layers; iz++) {
              const z = cz - depth * 0.5 + (iz / layers) * depth;
              for (let i = 0; i < samples; i++) {
                const a = (i / samples) * Math.PI * 2;
                const r = pr + Math.tanh(Math.sin(a * teeth) * 3.6) * (td * 0.5);
                const ca = Math.cos(a), sa = Math.sin(a);
                b.push(cx + ca * r, cy + sa * r, z, ca, sa, iz === layers ? 0.35 : -0.2, reg, 0.035);
              }
            }
            const hubN = Math.max(12, Math.round((2 * Math.PI * innerR) / 0.045));
            for (let i = 0; i < hubN; i++) {
              const a = (i / hubN) * Math.PI * 2;
              b.push(cx + Math.cos(a) * innerR, cy + Math.sin(a) * innerR, cz + depth * 0.5, 0, 0, 1, hubReg, 0.015, true);
            }
          };

          // 3 Planet Gears symmetrically meshed inside the stator cavity
          for (let g = 0; g < 3; g++) {
            const a = (g / 3) * Math.PI * 2 + Math.PI / 6;
            const gx = Math.cos(a) * 1.04;
            const gy = Math.sin(a) * 1.04;
            addZGear(gx, gy, -0.06, 0.52, 0.16, 0.30, 14, 3, 4);
            b.addBeacon(gx, gy, 0.14, 0.09, 30, 4);
          }

          // Central Suspended Silicon Processor & Optical Sensor Core
          b.addRoundedBox(0, 0, 0.36, 1.16, 1.16, 0.24, 0.18, 0.046, 0, 1);
          b.addRoundedFrame(0, 0, 0.50, 0.90, 0.90, 0.12, 0.030, 1, 2);
          // Luminous Ω Silicon Die + Microchip Bus Traces radiating to the outer ring
          for (let i = 0; i <= 48; i++) {
            const a = -0.35 + (i / 48) * (Math.PI + 0.70);
            b.push(Math.cos(a) * 0.26, 0.04 + Math.sin(a) * 0.26, 0.52, 0, 0, 1, 4, 0.004, true);
            b.push(Math.cos(a) * 0.30, 0.04 + Math.sin(a) * 0.30, 0.52, 0, 0, 1, 3, 0.004, true);
          }
          for (let i = 0; i <= 10; i++) {
            const t = i / 10;
            b.push(-0.32 + t * 0.14, -0.21, 0.52, 0, 0, 1, 4, 0.004, true);
            b.push( 0.18 + t * 0.14, -0.21, 0.52, 0, 0, 1, 4, 0.004, true);
          }
          // 6 Armored Power & Telemetry Conduits bridging core to outer ring
          for (let c = 0; c < 6; c++) {
            const a = (c / 6) * Math.PI * 2 + Math.PI / 6;
            const ca = Math.cos(a), sa = Math.sin(a);
            b.addBezierTube(
              [ca * 0.58, sa * 0.58, 0.38],
              [ca * 1.00, sa * 1.00, 0.58],
              [ca * 1.38, sa * 1.38, 0.60],
              [ca * 1.66, sa * 1.66, 0.50],
              0.025, 0.038, c % 2 === 0 ? 4 : 3, true
            );
          }
          data = b.finalize();
          break;
        }

        // 0-J) BIOMETRIC FINGERPRINT & FACIAL RECOGNITION TERMINAL (Glowing Platen Ridges + Dual IR Lenses)
        case 'biometric_scanner': {
          const b = new CADBuilder(210, 0.032);
          // Sleek Angled Architectural Pedestal Body
          b.addRoundedBox(0, -0.22, 0, 1.56, 2.38, 0.48, 0.20, 0.054, 0, 1, -0.14, 0, 0);
          // Top Dual-Lens Infrared / 3D Facial Camera Bar
          b.addRoundedBox(0, 1.12, -0.14, 1.32, 0.34, 0.34, 0.12, 0.048, 1, 3);
          b.addLathe(-0.34, 1.12, 0.05, [[0.11, 0, 1], [0.11, 0.08, 4], [0.05, 0.10, 3]], 0.034, 4, Math.PI * 0.5, 0, 0);
          b.addLathe( 0.34, 1.12, 0.05, [[0.11, 0, 1], [0.11, 0.08, 4], [0.05, 0.10, 3]], 0.034, 4, Math.PI * 0.5, 0, 0);
          // Upper Identity Verification Display
          b.addRoundedFrame(0, 0.34, 0.24, 1.12, 0.78, 0.08, 0.034, 1, 2, -0.14, 0, 0);
          b.addScreenUI(0, 0.34, 0.25, 0.96, 0.64, 'pos', -0.14, 0, 0);
          // Lower Glowing Optical Fingerprint Platen with Concentric Biometric Ridges
          b.addRoundedBox(0, -0.78, 0.38, 0.96, 0.84, 0.24, 0.14, 0.046, 1, 3, -0.42, 0, 0);
          b.addRoundedFrame(0, -0.74, 0.52, 0.66, 0.58, 0.09, 0.032, 3, 2, -0.42, 0, 0);
          for (let ring = 0; ring < 5; ring++) {
            const rx = 0.06 + ring * 0.046;
            const ry = 0.09 + ring * 0.056;
            for (let s = 0; s < 26; s++) {
              const a = (s / 26) * Math.PI * 2;
              if (ring > 1 && Math.sin(a * 2 + ring) > 0.72) continue; // Realistic broken fingerprint ridge gaps
              b._emitLocal(0, -0.74, 0.54, Math.cos(a) * rx, Math.sin(a) * ry, 0, 0, 0, 1, ring % 2 === 0 ? 4 : 3, 0.006, true, -0.42, 0, 0);
            }
          }
          data = b.finalize();
          break;
        }

        // 0-K) RUGGED FIELD-SERVICE INDUSTRIAL TABLET / TELEMETRY CONSOLE
        case 'industrial_tablet': {
          const b = new CADBuilder(211, 0.032);
          // Heavy Ruggedized Tablet Chassis with Reinforced Shock-Absorbing Corner Bumpers
          b.addRoundedBox(0, 0, 0, 2.94, 2.02, 0.24, 0.22, 0.052, 0, 1);
          for (const sx of [-1.42, 1.42]) {
            for (const sy of [-0.96, 0.96]) {
              b.addRoundedBox(sx, sy, 0, 0.34, 0.34, 0.30, 0.10, 0.046, 3, 4);
            }
          }
          // Large High-Brightness Sapphire Glass Telemetry Display
          b.addRoundedFrame(0, 0.02, 0.14, 2.34, 1.54, 0.09, 0.034, 1, 2);
          // Multi-Panel Field Telemetry Dashboard UI (Live Wave + Bar Chart + Status Matrix)
          for (let i = 0; i < 42; i++) {
            const t = i / 41;
            const wx = -1.04 + t * 1.18;
            const wy = 0.34 + Math.sin(t * Math.PI * 5.0) * 0.20 + Math.cos(t * Math.PI * 11.0) * 0.05;
            b.push(wx, wy, 0.16, 0, 0, 1, 4, 0.005, true);
          }
          for (let bar = 0; bar < 6; bar++) {
            const bx = -0.96 + bar * 0.20;
            const bh = 0.18 + ((bar * 37) % 10) * 0.042;
            b.addTaperedBeam([bx, -0.58, 0.155], [bx, -0.58 + bh, 0.155], 0.024, 0.024, 0.032, bar === 4 ? 3 : 4);
          }
          // Right side diagnostic KPI rings
          for (let r = 0; r < 2; r++) {
            const cy = 0.28 - r * 0.62;
            for (let k = 0; k < 28; k++) {
              const a = (k / 28) * Math.PI * 2;
              b.push(0.68 + Math.cos(a) * 0.22, cy + Math.sin(a) * 0.22, 0.16, 0, 0, 1, r === 0 ? 3 : 4, 0.006, true);
            }
          }
          // Top Fold-Out Carry Handle
          b.addBezierTube([-0.68, 1.02, 0], [-0.68, 1.32, 0], [0.68, 1.32, 0], [0.68, 1.02, 0], 0.036, 0.040, 1);
          data = b.finalize();
          break;
        }

        // 0-L) TELEMETRY PARABOLIC UPLINK ANTENNA DISH (High-Tech Connectivity & Direct Signal)
        case 'satellite_dish': {
          const b = new CADBuilder(212, 0.033);
          // Heavy Tripod Industrial Base & Azimuth/Elevation Actuator Mast
          b.addLathe(0, -1.78, -0.18, [[0.92, 0, 1], [0.76, 0.16, 0], [0.24, 0.26, 0], [0.22, 0.96, 1]], 0.052, 0);
          b.addRoundedBox(0, -0.78, -0.18, 0.56, 0.44, 0.56, 0.10, 0.050, 0, 3);
          // Sculpted Parabolic Reflector Dish tilted upward toward +Z/+Y
          const tiltX = -0.44;
          const dOy = 0.22, dOz = -0.10;
          const rings = 18;
          for (let r = 1; r <= rings; r++) {
            const frac = r / rings;
            const rad = frac * 1.62;
            const depth = (rad * rad) * 0.24; // true paraboloid z = k * r^2
            const count = Math.max(12, Math.round((2 * Math.PI * rad) / 0.070));
            const isRim = r === rings || r === rings - 1;
            for (let k = 0; k < count; k++) {
              const a = ((k + (r % 2) * 0.5) / count) * Math.PI * 2;
              const lx = Math.cos(a) * rad;
              const ly = Math.sin(a) * rad;
              const reg = isRim ? 1 : (r % 4 === 0 ? 3 : 0);
              b._emitLocal(0, dOy, dOz, lx, ly, depth, -lx * 0.35, -ly * 0.35, 1.0, reg, isRim ? 0.02 : null, isRim, tiltX, 0, 0);
            }
          }
          // 3 Feedhorn Tripod Struts converging to the Illuminated LNB Transceiver Focal Point
          const focalLocal = new THREE.Vector3(0, 0, 1.32).applyEuler(new THREE.Euler(tiltX, 0, 0));
          const fx = focalLocal.x, fy = dOy + focalLocal.y, fz = dOz + focalLocal.z;
          for (let s = 0; s < 3; s++) {
            const a = (s / 3) * Math.PI * 2 + Math.PI / 6;
            const rimPt = new THREE.Vector3(Math.cos(a) * 1.46, Math.sin(a) * 1.46, 0.51).applyEuler(new THREE.Euler(tiltX, 0, 0));
            b.addTaperedBeam([rimPt.x, dOy + rimPt.y, dOz + rimPt.z], [fx, fy, fz], 0.024, 0.018, 0.038, 1);
          }
          b.addBeacon(fx, fy, fz, 0.13, 46, 4);
          // Outgoing Telemetry Signal Wavefront Arcs
          for (let w = 0; w < 3; w++) {
            const wr = 0.34 + w * 0.24;
            const offset = new THREE.Vector3(0, 0, 1.56 + w * 0.24).applyEuler(new THREE.Euler(tiltX, 0, 0));
            for (let k = 0; k < 28; k++) {
              const a = (k / 28) * Math.PI * 2;
              b._emitLocal(offset.x, dOy + offset.y, dOz + offset.z, Math.cos(a) * wr, Math.sin(a) * wr, 0, 0, 0, 1, w === 0 ? 4 : 3, 0.012, true, tiltX, 0, 0);
            }
          }
          data = b.finalize();
          break;
        }

        // 0-M) 5-AXIS CNC MILLING SPINDLE HEAD + MACHINED ALUMINUM WORKPIECE ON T-SLOT TABLE
        case 'cnc_spindle': {
          const b = new CADBuilder(213, 0.033);
          // Precision Ground T-Slot Machine Bed
          b.addRoundedBox(0, -1.46, 0, 2.76, 0.28, 1.88, 0.08, 0.056, 0, 1);
          for (let s = -2; s <= 2; s++) {
            b.addBezierTube([-1.28, -1.31, s * 0.34], [-0.4, -1.31, s * 0.34], [0.4, -1.31, s * 0.34], [1.28, -1.31, s * 0.34], 0.014, 0.044, 5);
          }
          // Clamped Billet Aluminum Workpiece with Stepped CNC Pocket
          b.addRoundedBox(0, -1.04, 0, 1.38, 0.56, 1.06, 0.06, 0.050, 1, 4);
          b.addRoundedFrame(0, -0.75, 0, 0.96, 0.68, 0.08, 0.034, 3, 2, -Math.PI * 0.5, 0, 0);
          // Rear Vertical Gantry Column & Dual Linear Guide Rails
          b.addRoundedBox(0, 0.28, -0.92, 0.94, 3.16, 0.64, 0.10, 0.060, 0, 1);
          b.addTaperedBeam([-0.32, -1.16, -0.58], [-0.32, 1.72, -0.58], 0.036, 0.036, 0.044, 4);
          b.addTaperedBeam([ 0.32, -1.16, -0.58], [ 0.32, 1.72, -0.58], 0.036, 0.036, 0.044, 4);
          // Heavy High-Speed CNC Spindle Head Housing + Coolant Collar
          b.addRoundedBox(0, 0.84, -0.22, 1.02, 1.18, 0.96, 0.14, 0.054, 0, 3);
          // Stepped Precision Spindle Nose, HSK Tool Holder & Fluted Carbide End-Mill
          b.addLathe(0, -0.74, 0, [
            [0.06, 0.00, 4], [0.06, 0.44, 4], [0.16, 0.50, 3],
            [0.24, 0.62, 1], [0.34, 0.72, 1], [0.34, 1.02, 0]
          ], 0.042, 1);
          // Bright Machining Spark / Cutting Contact Point on the Workpiece
          b.addBeacon(0, -0.74, 0, 0.12, 42, 3);
          for (let sp = 0; sp < 6; sp++) {
            const a = (sp / 6) * Math.PI * 2 + 0.4;
            b.addBezierTube([0, -0.74, 0], [Math.cos(a) * 0.28, -0.54, Math.sin(a) * 0.28], [Math.cos(a) * 0.48, -0.48, Math.sin(a) * 0.48], [Math.cos(a) * 0.64, -0.62, Math.sin(a) * 0.64], 0.010, 0.038, 4, true);
          }
          data = b.finalize();
          break;
        }

        // 0-B) FLAGSHIP STANDALONE EMV BANK CARD (Gold 8-Contact Chip, NFC Waves, Embossed Digits, Dual Logo, Magstripe)
        case 'emv_card': {
          const b = new CADBuilder(202, 0.029);
          const W = 3.42, H = 2.16, D = 0.095, R = 0.20;
          // Precision beveled metallic card body
          b.addRoundedBox(0, 0, 0, W, H, D, R, 0.048, 0, 1);
          // Crisp brushed silver perimeter inlay on front face
          b.addRoundedFrame(0, 0, D * 0.52, W - 0.16, H - 0.16, R * 0.85, 0.032, 1, 2);

          // Metallic Gold EMV Smart Chip (Left-Center) with realistic 8-pad contact geometry
          const cx = -1.04, cy = 0.24, cz = D * 0.56;
          b.addRoundedFrame(cx, cy, cz, 0.54, 0.42, 0.06, 0.024, 3, 4);
          // Internal chip contact dividers
          for (let i = -8; i <= 8; i++) {
            const t = i / 8;
            b.push(cx + t * 0.24, cy, cz + 0.008, 0, 0, 1, 3, 0.005, true);
            b.push(cx - 0.09, cy + t * 0.18, cz + 0.008, 0, 0, 1, 3, 0.005, true);
            b.push(cx + 0.09, cy + t * 0.18, cz + 0.008, 0, 0, 1, 3, 0.005, true);
          }

          // Contactless NFC Wave Symbol next to EMV chip
          for (let r = 0; r < 4; r++) {
            const rad = 0.07 + r * 0.065;
            for (let s = -6; s <= 6; s++) {
              const a = (s / 6) * 0.70;
              b.push(-0.46 + Math.cos(a) * rad, cy + Math.sin(a) * rad, cz + 0.01, 0, 0, 1, 4, 0.005, true);
            }
          }

          // Embossed 4x4 Card Number Blocks + Cardholder Name & Valid Thru Bar
          for (let grp = 0; grp < 4; grp++) {
            const gx = -1.24 + grp * 0.72;
            for (let d = 0; d < 4; d++) {
              b.addRoundedBox(gx + d * 0.13, -0.34, cz, 0.085, 0.15, 0.024, 0.015, 0.030, 4, 4);
            }
          }
          // Cardholder & Expiry embossed lines
          b.addBezierTube([-1.28, -0.76, cz], [-0.85, -0.76, cz], [-0.45, -0.76, cz], [-0.08, -0.76, cz], 0.016, 0.030, 1, true);
          b.addBezierTube([ 0.22, -0.76, cz], [ 0.34, -0.76, cz], [ 0.46, -0.76, cz], [ 0.58, -0.76, cz], 0.016, 0.030, 4, true);

          // Iconic Interlocking Payment Network Circles (Bottom Right)
          for (let i = 0; i < 42; i++) {
            const a = (i / 42) * Math.PI * 2;
            b.push(1.00 + Math.cos(a) * 0.23, -0.66 + Math.sin(a) * 0.23, cz + 0.008, 0, 0, 1, 3, 0.005, true);
            b.push(1.24 + Math.cos(a) * 0.23, -0.66 + Math.sin(a) * 0.23, cz + 0.008, 0, 0, 1, 4, 0.005, true);
          }

          // Top-Right Subtle Brand Mark (POWER Ω)
          for (let i = 0; i <= 26; i++) {
            const a = -0.3 + (i / 26) * (Math.PI + 0.6);
            b.push(1.20 + Math.cos(a) * 0.16, 0.66 + Math.sin(a) * 0.16, cz + 0.008, 0, 0, 1, 4, 0.005, true);
          }

          // Rear High-Coercivity Magnetic Stripe & Signature / CVV Panel
          for (let iy = 0; iy < 5; iy++) {
            const sy = 0.56 + (iy - 2) * 0.065;
            for (let ix = -28; ix <= 28; ix++) {
              b.push((ix / 28) * (W * 0.48), sy, -D * 0.54, 0, 0, -1, 5, 0.08);
            }
          }
          b.addRoundedFrame(-0.28, -0.08, -D * 0.54, 1.85, 0.28, 0.03, 0.04, 1, null);
          data = b.finalize();
          break;
        }

        // 0-C) 19" INDUSTRIAL TELEMETRY SERVER RACK (Blade Units, Louvers, Blinking LEDs, Patch Cables)
        case 'server_rack': {
          const b = new CADBuilder(203, 0.034);
          // Heavy Perforated Open-Frame 42U Cabinet Pillars + Top/Bottom Plinth
          b.addRoundedBox(0,  1.88, 0, 1.88, 0.14, 1.32, 0.08, 0.056, 1, 3);
          b.addRoundedBox(0, -1.88, 0, 1.88, 0.14, 1.32, 0.08, 0.056, 1, 3);
          for (const sx of [-0.88, 0.88]) {
            for (const sz of [-0.58, 0.58]) {
              b.addTaperedBeam([sx, -1.82, sz], [sx, 1.82, sz], 0.055, 0.055, 0.056, 1);
            }
          }
          // 7 Stacked 2U / 4U Blade Server Chassis with Vent Slots & Telemetry LEDs
          for (let u = 0; u < 7; u++) {
            const uy = 1.44 - u * 0.48;
            const isCore = u === 2 || u === 3;
            b.addRoundedBox(0, uy, 0, 1.66, 0.36, 1.14, 0.05, 0.060, 0, isCore ? 3 : 1);
            // Front drive-bay handles & LED indicators
            b.addBezierTube([-0.72, uy, 0.59], [-0.25, uy, 0.59], [0.15, uy, 0.59], [0.36, uy, 0.59], 0.014, 0.038, isCore ? 4 : 2);
            b.addBeacon(0.56, uy + 0.04, 0.59, 0.038, 16, 4);
            b.addBeacon(0.70, uy + 0.04, 0.59, 0.038, 16, isCore ? 3 : 4);
          }
          // Structured Side Fiber-Optic Patch Harness
          b.addBezierTube([0.78, 1.44, 0.58], [1.06, 0.72, 0.66], [1.06, -0.30, 0.66], [0.78, -1.44, 0.58], 0.024, 0.040, 3, true);
          b.addBezierTube([-0.78, 0.96, 0.58], [-1.04, 0.24, 0.66], [-1.04, -0.60, 0.66], [-0.78, -0.96, 0.58], 0.020, 0.042, 4, true);
          data = b.finalize();
          break;
        }

        // 0-D) DETAILED EMBEDDED INDUSTRIAL MOTHERBOARD (CPU Heatsink, 4 RAM DIMMs, PCIe, Capacitors, I/O)
        case 'pcb_motherboard': {
          const b = new CADBuilder(204, 0.032);
          // Main Multi-Layer PCB Substrate
          b.addRoundedBox(0, 0, 0, 3.06, 0.12, 2.34, 0.08, 0.054, 0, 1);
          // Rear Stainless I/O Shield & RJ45 / USB Ports
          b.addRoundedBox(-1.32, 0.28, -0.42, 0.34, 0.44, 1.24, 0.05, 0.048, 1, 4);
          // Central CNC-Finned CPU Heatsink + Glowing Processor Frame
          b.addRoundedBox(-0.18, 0.26, -0.14, 0.92, 0.38, 0.92, 0.06, 0.048, 1, 3);
          for (let f = -4; f <= 4; f++) {
            b.addTaperedBeam([-0.60, 0.48, -0.14 + f * 0.10], [0.24, 0.48, -0.14 + f * 0.10], 0.015, 0.015, 0.036, 4);
          }
          // 4 Tall Vertical DDR RAM Modules with Latches (Right of CPU)
          for (let r = 0; r < 4; r++) {
            const rx = 0.64 + r * 0.20;
            b.addRoundedBox(rx, 0.30, -0.12, 0.07, 0.46, 1.24, 0.02, 0.046, r % 2 === 0 ? 1 : 0, r === 0 ? 3 : 4);
          }
          // Twin Horizontal PCIe Expansion Slots + Southbridge Heatsink
          b.addRoundedBox(-0.36, 0.14, 0.68, 1.62, 0.14, 0.12, 0.02, 0.044, 3, 4);
          b.addRoundedBox(-0.36, 0.14, 0.94, 1.28, 0.14, 0.12, 0.02, 0.044, 1, 4);
          b.addRoundedBox( 0.96, 0.16, 0.78, 0.64, 0.18, 0.56, 0.05, 0.046, 0, 3);
          // Row of Cylindrical Solid-State VRM Capacitors
          for (let c = 0; c < 6; c++) {
            b.addLathe(-0.84 + c * 0.22, 0.06, -0.84, [[0.068, 0, 1], [0.068, 0.24, 4]], 0.036, 1);
          }
          // Crisp Copper Bus Traces across PCB surface
          for (let t = 0; t < 5; t++) {
            const zt = -0.64 + t * 0.32;
            b.addBezierTube([-1.10, 0.08, zt], [-0.30, 0.08, zt], [0.30, 0.08, zt], [1.34, 0.08, zt], 0.011, 0.042, t % 2 === 0 ? 3 : 2);
          }
          data = b.finalize();
          break;
        }

        // 0-E) HANDHELD 2D LASER BARCODE / QR SCANNER ON DESK CRADLE + GLOWING LASER FAN
        case 'barcode_scanner': {
          const b = new CADBuilder(205, 0.033);
          // Weighted Desk Charging Cradle Base
          b.addRoundedBox(-0.18, -1.62, 0, 1.56, 0.22, 1.26, 0.22, 0.054, 0, 1);
          b.addRoundedBox(-0.42, -1.24, 0, 0.68, 0.64, 0.58, 0.14, 0.052, 1, 3, 0, 0, -0.20);
          // Ergonomic Pistol Grip Handle (angled cleanly into cradle)
          b.addTaperedBeam([-0.34, -1.22, 0], [0.06, 0.34, 0], 0.24, 0.28, 0.048, 0);
          // Signature Orange Trigger Switch under the neck
          b.addRoundedBox(0.32, 0.06, 0, 0.18, 0.36, 0.14, 0.05, 0.040, 3, 4, 0, 0, -0.35);
          // Sculpted Forward-Leaning Optical Scanner Head
          b.addRoundedBox(0.36, 0.72, 0, 1.52, 0.76, 0.76, 0.22, 0.052, 0, 1, 0, 0, -0.14);
          // Recessed Front Optical Scan Window
          b.addRoundedFrame(1.12, 0.62, 0, 0.56, 0.48, 0.08, 0.034, 3, 2, 0, Math.PI * 0.5, -0.14);
          // Crisp Glowing Laser Scan Fan projecting onto a virtual QR package plane
          for (let r = -4; r <= 4; r++) {
            const dy = r * 0.14;
            b.addBezierTube([1.14, 0.62, 0], [1.55, 0.62 + dy * 0.5, dy * 0.35], [1.90, 0.62 + dy * 0.85, dy * 0.65], [2.24, 0.62 + dy, dy * 0.9], 0.011, 0.040, r === 0 ? 4 : 3, true);
          }
          // Illuminated target barcode plane
          b.addRoundedFrame(2.26, 0.62, 0, 0.94, 0.94, 0.08, 0.036, 4, null, 0, Math.PI * 0.5, 0);
          data = b.finalize();
          break;
        }

        // 0-F) INDUSTRIAL THERMAL RECEIPT / TICKET PRINTER WITH EXPOSED PAPER ROLL & EMERGING TICKET
        case 'thermal_printer': {
          const b = new CADBuilder(206, 0.033);
          // Heavy Sculpted Desktop/Kiosk Printer Chassis
          b.addRoundedBox(0, -0.58, 0, 1.98, 1.48, 2.08, 0.22, 0.056, 0, 1);
          // Brushed Top Clamshell Cover & Orange Feed/Status Strip
          b.addRoundedBox(0, 0.24, -0.14, 1.88, 0.34, 1.62, 0.16, 0.054, 1, 3);
          b.addBeacon(0.72, 0.42, 0.46, 0.065, 24, 4);
          b.addBeacon(0.50, 0.42, 0.46, 0.065, 24, 3);
          // Visible Internal Cylindrical Thermal Paper Roll (X-axis)
          b.addLathe(0, -0.22, -0.20, [
            [0.48, -0.70, 2], [0.48, 0.70, 2], [0.16, 0.70, 3], [0.16, -0.70, 3]
          ], 0.054, 2, 0, 0, Math.PI * 0.5);
          // Precision Serrated Tear Bar & Front Paper Exit Throat
          b.addBezierTube([-0.74, 0.38, 0.72], [-0.25, 0.38, 0.72], [0.25, 0.38, 0.72], [0.74, 0.38, 0.72], 0.022, 0.034, 3, true);
          // Emerging Curved Thermal Receipt Ticket with Printed Lines & Barcode
          const rows = 22;
          for (let r = 0; r <= rows; r++) {
            const t = r / rows;
            const ty = 0.42 + t * 1.18;
            const tz = 0.70 - Math.sin(t * Math.PI * 0.75) * 0.26 + t * 0.32;
            for (let c = -10; c <= 10; c++) {
              const tx = (c / 10) * 0.62;
              const isEdge = Math.abs(c) === 10 || r === rows;
              const isText = (r === 4 || r === 8 || r === 12 || r === 16) && Math.abs(c) < 8;
              const isBarcode = r >= 18 && r <= 20 && (c % 2 === 0);
              const reg = isEdge ? 1 : (isBarcode ? 3 : (isText ? 4 : 2));
              b.push(tx, ty, tz, 0, 0.25, 0.96, reg, (isText || isBarcode || isEdge) ? 0.02 : 0.45);
            }
          }
          data = b.finalize();
          break;
        }

        // 0-G) ARMORED CASH VAULT & BANKNOTE VALIDATOR SAFE (With Incoming Banknote!)
        case 'cash_vault': {
          const b = new CADBuilder(207, 0.034);
          // Heavy Thick-Walled Armored Steel Safe Body
          b.addRoundedBox(0, -0.10, 0, 2.24, 2.52, 1.72, 0.16, 0.062, 0, 1);
          // Recessed Heavy Vault Door + Twin External Cylindrical Hinges
          b.addRoundedFrame(0, -0.10, 0.88, 1.84, 2.12, 0.10, 0.038, 1, null);
          b.addLathe(-1.14,  0.56, 0.74, [[0.09, -0.22, 3], [0.09, 0.22, 3]], 0.042, 3);
          b.addLathe(-1.14, -0.76, 0.74, [[0.09, -0.22, 3], [0.09, 0.22, 3]], 0.042, 3);
          // Precision 3-Spoke Vault Locking Wheel + Electronic Audit Keypad
          b.addLathe(-0.18, -0.44, 0.90, [[0.42, 0, 1], [0.42, 0.08, 3], [0.16, 0.14, 4]], 0.042, 1, Math.PI * 0.5, 0, 0);
          for (let s = 0; s < 3; s++) {
            const a = (s / 3) * Math.PI * 2 + 0.3;
            b.addTaperedBeam([-0.18, -0.44, 1.00], [-0.18 + Math.cos(a) * 0.40, -0.44 + Math.sin(a) * 0.40, 1.00], 0.032, 0.026, 0.036, 4);
          }
          b.addRoundedFrame(0.56, -0.44, 0.90, 0.44, 0.56, 0.05, 0.034, 1, 2);
          // Upper Illuminated Banknote Acceptor Throat + Entering Banknote!
          b.addRoundedBox(0, 0.62, 0.94, 1.18, 0.32, 0.24, 0.07, 0.046, 1, 3);
          b.addRoundedBox(0, 0.62, 1.30, 0.78, 0.026, 0.52, 0.03, 0.032, 3, 4);
          b.addBeacon(-0.46, 0.62, 1.08, 0.055, 22, 4);
          b.addBeacon( 0.46, 0.62, 1.08, 0.055, 22, 4);
          data = b.finalize();
          break;
        }

        // 0-H) OPEN INDUSTRIAL FIELD-SERVICE PELICAN TOOLKIT CASE (Wrench, Screwdrivers, Spare PCB Inside!)
        case 'toolkit_case': {
          const b = new CADBuilder(208, 0.034);
          // Lower Ribbed Ruggedized Case Base
          b.addRoundedBox(0, -0.68, 0.16, 2.74, 0.72, 1.78, 0.16, 0.060, 0, 1);
          // Front Heavy-Duty Orange Clasp Latches & Carry Handle
          b.addRoundedBox(-0.78, -0.58, 1.08, 0.24, 0.32, 0.08, 0.03, 0.044, 3, 4);
          b.addRoundedBox( 0.78, -0.58, 1.08, 0.24, 0.32, 0.08, 0.03, 0.044, 3, 4);
          b.addBezierTube([-0.42, -0.68, 1.06], [-0.42, -0.68, 1.32], [0.42, -0.68, 1.32], [0.42, -0.68, 1.06], 0.040, 0.042, 1);
          // Hinged Upper Lid Opened Backwards at 105°
          b.addRoundedBox(0, 0.42, -0.90, 2.74, 1.62, 0.36, 0.16, 0.064, 0, 1, -0.22, 0, 0);
          // Tool Organizer Pocket & Precision Screwdrivers mounted inside Lid
          for (let d = 0; d < 4; d++) {
            const dx = -0.84 + d * 0.36;
            b.addTaperedBeam([dx, 0.02, -0.68], [dx, 0.44, -0.76], 0.052, 0.046, 0.040, 3); // Handle
            b.addTaperedBeam([dx, 0.44, -0.76], [dx, 0.96, -0.86], 0.018, 0.012, 0.036, 4); // Steel shaft
          }
          // Industrial Open-End Wrench + Spare Diagnostic Module seated in Base Foam
          b.addTaperedBeam([-0.96, -0.24, 0.36], [0.14, -0.24, -0.14], 0.055, 0.055, 0.040, 4);
          b.addBeacon(-1.02, -0.24, 0.40, 0.12, 30, 4);
          b.addBeacon( 0.20, -0.24, -0.18, 0.11, 28, 4);
          b.addRoundedBox(0.76, -0.24, 0.18, 0.88, 0.22, 0.94, 0.06, 0.048, 1, 3);
          b.addRoundedFrame(0.76, -0.11, 0.18, 0.64, 0.68, 0.05, 0.034, 4, 2, -Math.PI * 0.5, 0, 0);
          data = b.finalize();
          break;
        }

        // 0-I) BENCHTOP DIGITAL OSCILLOSCOPE (Dual Live Waveforms + 6 Knobs + 4 BNC Coax Ports)
        case 'oscilloscope_bench': {
          const b = new CADBuilder(209, 0.033);
          // Wide Laboratory Instrument Enclosure + Top Folding Carry Handle
          b.addRoundedBox(0, 0, 0, 3.16, 1.72, 1.18, 0.14, 0.058, 0, 1);
          b.addBezierTube([-1.10, 0.86, 0], [-1.10, 1.24, 0], [1.10, 1.24, 0], [1.10, 0.86, 0], 0.042, 0.044, 1);
          // Large Left High-Contrast Oscilloscope Screen + Grid + Live Sine & Square Traces
          b.addRoundedFrame(-0.48, 0.06, 0.61, 1.76, 1.24, 0.08, 0.034, 1, 2);
          for (let i = 0; i < 64; i++) {
            const t = i / 63;
            const wx = -1.28 + t * 1.60;
            const wy1 = 0.24 + Math.sin(t * Math.PI * 6.0) * 0.28;
            const wy2 = -0.26 + (Math.sin(t * Math.PI * 8.0) >= 0 ? 0.14 : -0.14);
            b.push(wx, wy1, 0.635, 0, 0, 1, 4, 0.004, true);
            b.push(wx, wy2, 0.635, 0, 0, 1, 3, 0.006, true);
          }
          // Right Control Matrix: 6 Rotary Encoder Knobs
          for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 2; c++) {
              const kx = 0.76 + c * 0.44;
              const ky = 0.46 - r * 0.36;
              b.addLathe(kx, ky, 0.60, [[0.11, 0, 1], [0.11, 0.08, (r === 0 && c === 0) ? 3 : 4]], 0.036, 1, Math.PI * 0.5, 0, 0);
            }
          }
          // 4 Bottom-Right Metallic BNC Coaxial Input Connectors
          for (let p = 0; p < 4; p++) {
            b.addLathe(0.62 + p * 0.24, -0.58, 0.60, [[0.065, 0, 1], [0.065, 0.12, 3]], 0.034, 1, Math.PI * 0.5, 0, 0);
          }
          data = b.finalize();
          break;
        }

        // 1) POWER Modular Hub (3 recognizable engineering subsystems converging into central Ω Core)
        case 'power_hub': {
          const b = new CADBuilder(101, 0.034);
          // Central Precision Machined Octagonal-Bevel Core Housing
          b.addRoundedBox(0, 0, 0, 1.36, 1.36, 1.02, 0.28, 0.056, 0, 1);
          b.addRoundedFrame(0, 0, 0.53, 0.94, 0.94, 0.22, 0.038, 1, 2);
          // Sculpted 3D Ω (Omega) Emblem glowing inside the central aperture
          for (let i = 0; i <= 40; i++) {
            const a = -0.35 + (i / 40) * (Math.PI + 0.70);
            const r = 0.28;
            b.push(Math.cos(a) * r, 0.05 + Math.sin(a) * r, 0.55, 0, 0, 1, 4, 0.004, true);
            b.push(Math.cos(a) * (r + 0.035), 0.05 + Math.sin(a) * (r + 0.035), 0.55, 0, 0, 1, 3, 0.004, true);
          }
          for (let i = 0; i <= 10; i++) {
            const t = i / 10;
            b.push(-0.34 + t * 0.14, -0.22, 0.55, 0, 0, 1, 4, 0.004, true);
            b.push( 0.20 + t * 0.14, -0.22, 0.55, 0, 0, 1, 4, 0.004, true);
          }
          // Left-Top Satellite: Telemetry / Diagnostic Scope Module
          b.addRoundedBox(-1.90, 0.98, 0.16, 1.02, 0.78, 0.44, 0.14, 0.058, 0, 1, 0.06, 0.32, 0);
          b.addRoundedFrame(-1.90, 1.02, 0.40, 0.76, 0.48, 0.06, 0.036, 1, 2, 0.06, 0.32, 0);
          b.addScreenUI(-1.90, 1.02, 0.41, 0.68, 0.40, 'ecg', 0.06, 0.32, 0);
          // Right-Top Satellite: Precision Mechanical Gear Drive Module
          b.addRoundedBox(1.90, 0.92, -0.10, 0.98, 0.84, 0.48, 0.14, 0.058, 0, 1, -0.05, -0.32, 0);
          b.addGearX(1.90, 0.92, 0.22, 0.34, 0.12, 0.12, 12, 0.04, 3, 4);
          // Bottom Satellite: Contactless Transactional Terminal Module
          b.addRoundedBox(0.0, -1.68, 0.24, 1.38, 0.66, 0.56, 0.14, 0.056, 0, 1, 0.18, 0, 0);
          b.addRoundedFrame(0.0, -1.64, 0.54, 1.04, 0.42, 0.07, 0.036, 1, 2, 0.18, 0, 0);
          b.addScreenUI(0.0, -1.64, 0.55, 0.92, 0.34, 'pos', 0.18, 0, 0);
          // Smooth armored data/power conduits linking all 3 subsystems to the Ω Core
          b.addBezierTube([-0.68, 0.42, 0.08], [-1.05, 0.75, 0.26], [-1.32, 0.92, 0.24], [-1.42, 0.96, 0.16], 0.032, 0.04, 3, true);
          b.addBezierTube([ 0.68, 0.40, 0.04], [ 1.05, 0.72, 0.16], [ 1.32, 0.86, 0.06], [ 1.44, 0.90, -0.08], 0.032, 0.04, 3, true);
          b.addBezierTube([ 0.00,-0.68, 0.12], [ 0.00,-1.00, 0.30], [ 0.00,-1.22, 0.32], [ 0.00,-1.36, 0.26], 0.034, 0.04, 4, true);
          data = b.finalize();
          break;
        }

        // 2) Triad Modules (Service meter + Robot arm + POS terminal on unified rail)
        case 'triad_modules': {
          const b = new CADBuilder(102, 0.036);
          // Left: Rugged Diagnostic Instrument with scope UI
          b.addRoundedBox(-2.02, 0.06, 0, 0.94, 1.66, 0.36, 0.16, 0.060, 0, 3);
          b.addRoundedFrame(-2.02, 0.44, 0.20, 0.70, 0.50, 0.07, 0.036, 1, 2);
          b.addScreenUI(-2.02, 0.44, 0.21, 0.62, 0.42, 'ecg');
          b.addLathe(-2.02, -0.26, 0.20, [[0.22, 0, 1], [0.22, 0.07, 3], [0.12, 0.08, 4]], 0.04, 3, Math.PI * 0.5, 0, 0);
          // Center: Mini 6-Axis Industrial Manipulator
          b.addLathe(0, -1.08, 0, [[0.50, 0, 1], [0.48, 0.16, 1], [0.34, 0.24, 0], [0.30, 0.44, 0]], 0.05, 1);
          b.addTaperedBeam([0, -0.66, 0], [-0.34, 0.18, 0.04], 0.12, 0.09, 0.05, 0);
          b.addBeacon(-0.34, 0.18, 0.04, 0.14, 48, 3);
          b.addTaperedBeam([-0.34, 0.18, 0.04], [0.46, 0.84, 0.14], 0.09, 0.06, 0.048, 1);
          b.addBeacon(0.46, 0.84, 0.14, 0.11, 42, 4);
          // Right: Compact Flagship POS Terminal
          appendFlagshipPOS(b, 2.02, 0.05, 0, 0.46, -0.20);
          // Unified telemetry rail
          b.addBezierTube([-2.42, -1.24, 0.14], [-0.8, -1.24, 0.14], [0.8, -1.24, 0.14], [2.42, -1.24, 0.14], 0.020, 0.046, 3);
          data = b.finalize();
          break;
        }

        // 3) Branded Plates Wall (Curved Architectural Trust Gallery)
        case 'plates_wall': {
          const b = new CADBuilder(103, 0.036);
          const cols = 4, rows = 3;
          for (let r = 0; r < rows; r++) {
            for (let c = 0; c < cols; c++) {
              const ang = (c - 1.5) * 0.26;
              const radius = 4.6;
              const x = Math.sin(ang) * radius + (r % 2 === 0 ? -0.08 : 0.08);
              const y = (1 - r) * 0.94;
              const z = (Math.cos(ang) - 1.0) * radius * 0.65;
              const isFocal = r === 1 && (c === 1 || c === 2);
              b.addRoundedBox(x, y, z, 1.02, 0.66, 0.09, 0.10, 0.058, isFocal ? 1 : 0, isFocal ? 3 : 1, 0, -ang, 0);
              b.addRoundedFrame(x, y, z + 0.054, 0.74, 0.38, 0.06, 0.038, isFocal ? 4 : 2, null, 0, -ang, 0);
            }
          }
          data = b.finalize();
          break;
        }

        // 4) Field Diagnostic Oscilloscope-Multimeter + Real Handheld Needle Probes + Serviced PCB Module
        case 'diagnostic_meter': {
          const b = new CADBuilder(104, 0.033);
          // Ruggedized Fluke-style Handheld Analyzer Body + Signature Orange Protective Holster
          b.addRoundedBox(-0.92, 0.08, 0, 1.32, 2.46, 0.44, 0.22, 0.054, 0, 3);
          // Backlit Oscilloscope Display with Bright Bezel + Dual-Channel Diagnostic Waveform
          b.addRoundedFrame(-0.92, 0.72, 0.235, 1.02, 0.76, 0.08, 0.034, 1, 2);
          // Waveform grid center line + crisp harmonic trace + secondary square trace
          for (let i = 0; i < 46; i++) {
            const t = i / 45;
            const wx = -1.34 + t * 0.84;
            const wy1 = 0.76 + Math.sin(t * Math.PI * 5.0) * 0.18 * Math.sin(t * Math.PI);
            const wy2 = 0.52 + (Math.sin(t * Math.PI * 6.0) > 0 ? 0.07 : -0.07);
            b.push(wx, wy1, 0.252, 0, 0, 1, 4, 0.004, true);
            if (i % 2 === 0) b.push(wx, wy2, 0.250, 0, 0, 1, 3, 0.008, true);
          }
          // Tactile Soft-Key Row below LCD
          for (let k = 0; k < 4; k++) {
            b.addRoundedBox(-1.26 + k * 0.225, 0.22, 0.23, 0.14, 0.08, 0.04, 0.02, 0.04, k === 0 ? 3 : 1, 4);
          }
          // Precision Notched Rotary Range Selector Dial + Luminous Pointer
          b.addLathe(-0.92, -0.26, 0.22, [
            [0.34, 0.00, 1], [0.34, 0.06, 3], [0.27, 0.11, 0], [0.06, 0.11, 4]
          ], 0.038, 3, Math.PI * 0.5, 0, 0);
          b.addTaperedBeam([-0.92, -0.26, 0.34], [-0.72, -0.08, 0.34], 0.022, 0.014, 0.03, 4);
          // 4 Shrouded Banana Test Jacks at Bottom (COM, VΩ, mA, 10A)
          const jacks = [-1.28, -1.04, -0.80, -0.56];
          for (let j = 0; j < jacks.length; j++) {
            b.addBeacon(jacks[j], -0.86, 0.23, 0.068, 26, j === 0 || j === 3 ? 3 : 1);
          }

          // Serviced Industrial Electronic Controller / PCB Assembly (right, angled cleanly)
          b.addRoundedBox(1.30, -0.22, -0.06, 1.32, 1.46, 0.52, 0.14, 0.056, 0, 1, 0, -0.18, 0);
          b.addRoundedFrame(1.28, -0.02, 0.22, 0.98, 0.88, 0.06, 0.036, 1, 2, 0, -0.18, 0);
          // IC chips & test pads inside the serviced module
          b.addRoundedBox(1.16, 0.12, 0.25, 0.34, 0.34, 0.08, 0.03, 0.042, 1, 4, 0, -0.18, 0);
          b.addRoundedBox(1.48, -0.24, 0.22, 0.28, 0.22, 0.08, 0.03, 0.042, 0, 3, 0, -0.18, 0);

          // Twin Sweeping Silicone Test Leads -> Ergonomic Probe Handles -> Sharp Metallic Needles
          b.addBezierTube([-1.28, -0.86, 0.23], [-1.18, -1.68, 0.62], [0.22, -1.62, 0.74], [0.68, -0.36, 0.62], 0.024, 0.04, 3, true);
          b.addTaperedBeam([0.68, -0.36, 0.62], [0.96, 0.02, 0.38], 0.046, 0.026, 0.036, 3); // Red probe handle
          b.addTaperedBeam([0.96, 0.02, 0.38], [1.10, 0.18, 0.26], 0.016, 0.008, 0.028, 4); // Metal probe needle tip
          b.addBeacon(1.10, 0.18, 0.26, 0.07, 28, 4);

          b.addBezierTube([-0.56, -0.86, 0.23], [-0.18, -1.46, 0.56], [0.88, -1.36, 0.68], [1.18, -0.74, 0.56], 0.024, 0.04, 1, true);
          b.addTaperedBeam([1.18, -0.74, 0.56], [1.38, -0.40, 0.36], 0.044, 0.024, 0.036, 1); // Silver/black probe handle
          b.addTaperedBeam([1.38, -0.40, 0.36], [1.46, -0.24, 0.25], 0.016, 0.008, 0.028, 4); // Needle tip
          b.addBeacon(1.46, -0.24, 0.25, 0.07, 28, 3);
          data = b.finalize();
          break;
        }

        // 5) 6-Axis Industrial KUKA/ABB-Style Robotic Manipulator Arm (Realistic Proportions!)
        case 'robot_arm': {
          const b = new CADBuilder(105, 0.033);
          // Heavy Bolted Circular Floor Pedestal + Rotating Waist Turret
          b.addLathe(-0.62, -1.90, 0, [
            [0.98, 0.00, 1], [0.98, 0.14, 1], [0.80, 0.20, 0],
            [0.68, 0.26, 0], [0.62, 0.56, 0], [0.72, 0.64, 3],
            [0.64, 0.72, 0], [0.54, 0.96, 0]
          ], 0.05, 0);
          // 8 Perimeter Anchor Bolts around Base Flange
          for (let i = 0; i < 8; i++) {
            const a = (i / 8) * Math.PI * 2;
            b.addBeacon(-0.62 + Math.cos(a) * 0.88, -1.75, Math.sin(a) * 0.88, 0.042, 16, 4);
          }
          // Rear Counterweight / Servo Housing overhanging behind Waist
          b.addRoundedBox(-1.12, -1.04, 0, 0.72, 0.58, 0.64, 0.14, 0.056, 0, 1);
          // Twin Side Harmonic-Drive Shoulder Actuator Caps (Signature KUKA/ABB Orange Rings)
          b.addLathe(-0.54, -0.92, 0, [
            [0.36, -0.42, 3], [0.40, -0.32, 3], [0.40, 0.32, 3], [0.36, 0.42, 1]
          ], 0.044, 3, Math.PI * 0.5, 0, 0);
          // Twin-Beam Sculpted A-Frame Lower Arm (instead of a single stick!)
          b.addTaperedBeam([-0.54, -0.92,  0.22], [-1.06, 0.54,  0.18], 0.15, 0.11, 0.048, 0);
          b.addTaperedBeam([-0.54, -0.92, -0.22], [-1.06, 0.54, -0.18], 0.15, 0.11, 0.048, 0);
          b.addRoundedBox(-0.80, -0.18, 0, 0.26, 0.96, 0.26, 0.08, 0.058, 1, 3, 0, 0, 0.34);
          // Rear Elbow Motor Pod overhanging behind the Elbow Joint (Classic Industrial Robot Silhouette)
          b.addLathe(-1.06, 0.54, 0, [
            [0.30, -0.34, 3], [0.33, 0.0, 3], [0.30, 0.34, 1]
          ], 0.044, 3, Math.PI * 0.5, 0, 0);
          b.addRoundedBox(-1.54, 0.66, 0, 0.68, 0.44, 0.46, 0.12, 0.054, 0, 1, 0, 0, 0.24);
          // Tapered Hollow Upper Forearm Boom reaching forward
          b.addTaperedBeam([-1.06, 0.54, 0], [0.76, 1.12, 0.12], 0.20, 0.12, 0.046, 1);
          // External Corrugated Energy Dress-Pack Conduit looping cleanly over the shoulder & elbow
          b.addBezierTube([-0.82, -0.78, -0.32], [-1.62, -0.05, -0.36], [-1.52, 0.98, -0.22], [0.24, 1.24, 0.0], 0.032, 0.042, 3, true);
          // 3-Axis Spherical Inline Wrist + Parallel Pneumatic CNC Gripper
          b.addBeacon(0.76, 1.12, 0.12, 0.20, 64, 3);
          b.addTaperedBeam([0.76, 1.12, 0.12], [1.26, 0.78, 0.16], 0.11, 0.085, 0.044, 1);
          b.addRoundedBox(1.36, 0.72, 0.16, 0.24, 0.44, 0.28, 0.06, 0.044, 1, 4, 0, 0, -0.52);
          // Parallel Gripper Jaws gripping a glowing precision machined workpiece
          b.addTaperedBeam([1.48, 0.88, 0.16], [1.84, 0.68, 0.16], 0.034, 0.020, 0.034, 4);
          b.addTaperedBeam([1.32, 0.56, 0.16], [1.68, 0.36, 0.16], 0.034, 0.020, 0.034, 4);
          b.addRoundedBox(1.80, 0.52, 0.16, 0.22, 0.22, 0.22, 0.04, 0.042, 3, 4, 0.3, 0.5, 0.2);
          data = b.finalize();
          break;
        }

        // 6) PCB + Industrial Embedded Controller + Tilted Operator HMI Terminal
        case 'pcb_integration': {
          const b = new CADBuilder(106, 0.033);
          // Bottom Layer: Detailed Multi-Layer PCB + Gold Edge Connector + Finned BGA Processor + Capacitors
          b.addRoundedBox(-0.08, -1.18, 0, 2.84, 0.11, 1.72, 0.06, 0.058, 0, 1);
          b.addRoundedBox(-0.56, -1.04, 0.08, 0.62, 0.16, 0.62, 0.04, 0.046, 1, 4);
          for (let f = -2; f <= 2; f++) {
            b.addTaperedBeam([-0.82, -0.94, 0.08 + f * 0.12], [-0.30, -0.94, 0.08 + f * 0.12], 0.015, 0.015, 0.038, 3);
          }
          // Cylindrical electrolytic capacitors
          for (let c = 0; c < 4; c++) {
            b.addLathe(0.45 + c * 0.22, -1.12, -0.45, [[0.065, 0, 1], [0.065, 0.22, 4]], 0.036, 1);
          }
          // Copper PCB bus traces
          for (let i = -3; i <= 3; i++) {
            b.addBezierTube([-1.32, -1.09, i * 0.20], [-0.4, -1.09, i * 0.20], [0.4, -1.09, i * 0.20], [1.18, -1.09, i * 0.20], 0.012, 0.046, i % 2 === 0 ? 3 : 2);
          }
          // Mid Layer: Finned Industrial Embedded DIN Controller + Status LEDs
          b.addRoundedBox(-0.72, 0.06, -0.08, 1.36, 0.62, 0.98, 0.10, 0.056, 0, 1);
          b.addRoundedBox(-0.72, 0.40, -0.08, 1.24, 0.08, 0.86, 0.04, 0.052, 1, 3);
          b.addBeacon(-1.08, 0.08, 0.44, 0.055, 22, 4);
          b.addBeacon(-0.88, 0.08, 0.44, 0.055, 22, 3);
          b.addBeacon(-0.68, 0.08, 0.44, 0.055, 22, 4);
          // Top-Right: Sleek Beveled Operator HMI Display with Live UI
          b.addRoundedBox(1.00, 0.88, 0.16, 1.44, 1.10, 0.18, 0.10, 0.054, 0, 1, -0.22, -0.22, 0);
          b.addRoundedFrame(1.00, 0.88, 0.27, 1.18, 0.84, 0.08, 0.036, 1, 2, -0.22, -0.22, 0);
          b.addScreenUI(1.00, 0.88, 0.28, 1.06, 0.72, 'kiosk', -0.22, -0.22, 0);
          // Braided industrial harness cables linking PCB -> Controller -> HMI
          b.addBezierTube([-0.72, -1.08, 0.28], [-1.02, -0.72, 0.48], [-1.02, -0.44, 0.36], [-0.72, -0.24, 0.26], 0.028, 0.04, 3, true);
          b.addBezierTube([-0.02,  0.08, 0.10], [ 0.36,  0.24, 0.48], [ 0.66,  0.46, 0.38], [ 0.86,  0.58, 0.18], 0.028, 0.04, 4, true);
          b.addBezierTube([ 0.94, -1.08, 0.12], [ 1.28, -0.44, 0.24], [ 1.20,  0.08, 0.22], [ 1.04,  0.34, 0.16], 0.022, 0.042, 2);
          data = b.finalize();
          break;
        }

        // 7) Flagship Acquiring POS Terminal (Iconic Studio Silhouette with Unmistakable Screen!)
        case 'pos_terminal': {
          const b = new CADBuilder(107, 0.031);
          appendFlagshipPOS(b, 0, 0, 0, 1.0, 0);
          data = b.finalize();
          break;
        }

        // 8) Omega 5-Equipment Family Lineup (K1, K2, K3, T1, T2)
        case 'omega_lineup': {
          const b = new CADBuilder(108, 0.035);
          // K1: Omega 5000 Tall Cash Kiosk
          b.addRoundedBox(-2.12, 0.16, 0, 0.72, 2.58, 0.44, 0.12, 0.064, 0, 1);
          b.addRoundedFrame(-2.12, 0.68, 0.24, 0.54, 0.76, 0.06, 0.038, 1, 2);
          b.addScreenUI(-2.12, 0.68, 0.25, 0.44, 0.64, 'kiosk');
          // K2: Omega 3600 Armored Cash Kiosk
          b.addRoundedBox(-1.08, -0.04, 0.08, 0.70, 2.18, 0.52, 0.12, 0.064, 0, 3);
          b.addRoundedFrame(-1.08, 0.48, 0.36, 0.52, 0.60, 0.06, 0.038, 1, 2);
          b.addScreenUI(-1.08, 0.48, 0.37, 0.42, 0.48, 'kiosk');
          // K3: Omega 1800 Slim Ticketing Pedestal
          b.addRoundedBox(0.0, -0.18, 0.14, 0.58, 1.88, 0.38, 0.11, 0.064, 0, 1);
          b.addRoundedFrame(0.0, 0.30, 0.35, 0.44, 0.52, 0.06, 0.038, 1, 2);
          // T1: Omega 47 Countertop Terminal
          b.addRoundedBox(1.06, -0.62, 0.18, 0.66, 1.04, 0.44, 0.11, 0.060, 0, 1, -0.20, 0, 0);
          b.addRoundedFrame(1.06, -0.52, 0.42, 0.48, 0.56, 0.06, 0.038, 1, 2, -0.20, 0, 0);
          // T2: Omega 50 Handheld Flagship POS
          appendFlagshipPOS(b, 2.02, -0.76, 0.22, 0.26, -0.15);
          // Calibrated Studio Podium Datum Line
          b.addBezierTube([-2.60, -1.16, 0.22], [-0.8, -1.16, 0.22], [0.8, -1.16, 0.22], [2.46, -1.16, 0.22], 0.016, 0.046, 3);
          data = b.finalize();
          break;
        }

        // 9) Heavy-Duty Project Flight Case / Crate + 4-Stage Milestone Trajectory
        case 'project_crate': {
          const b = new CADBuilder(109, 0.035);
          b.addRoundedBox(-0.72, 0.04, 0, 1.92, 1.56, 1.32, 0.14, 0.064, 0, 1);
          // Reinforced aluminum valance & top/bottom protective bumpers
          b.addRoundedBox(-0.72, 0.82, 0, 1.98, 0.14, 1.38, 0.06, 0.068, 1, 3);
          b.addRoundedBox(-0.72, -0.74, 0, 1.98, 0.14, 1.38, 0.06, 0.068, 1, 3);
          // Twin heavy-duty butterfly latches & recessed label plate
          b.addRoundedBox(-1.26, 0.42, 0.68, 0.18, 0.26, 0.06, 0.03, 0.042, 3, 4);
          b.addRoundedBox(-0.18, 0.42, 0.68, 0.18, 0.26, 0.06, 0.03, 0.042, 3, 4);
          b.addRoundedFrame(-0.72, -0.14, 0.68, 0.96, 0.48, 0.06, 0.038, 1, 2);
          // 4-Stage Milestone Trajectory Arc emerging from crate
          const ms = [[0.64, -0.80, 0.22], [1.34, -0.22, 0.12], [1.88, 0.38, -0.06], [2.38, 1.00, 0.04]];
          for (let i = 0; i < ms.length; i++) {
            b.addBeacon(ms[i][0], ms[i][1], ms[i][2], i === 3 ? 0.16 : 0.105, 52, i === 3 ? 4 : 3);
            if (i > 0) b.addBezierTube(ms[i - 1], [ms[i - 1][0] + 0.25, ms[i][1], 0.18], [ms[i][0] - 0.15, ms[i][1], 0.1], ms[i], 0.024, 0.042, 3, true);
          }
          b.addBezierTube([0.24, -0.45, 0.24], [0.42, -0.68, 0.28], [0.52, -0.75, 0.26], ms[0], 0.020, 0.042, 2);
          data = b.finalize();
          break;
        }

        // 10A) Technical Support Headset with Articulated Boom Microphone & Inline Control Pod
        case 'support_headset': {
          const b = new CADBuilder(137, 0.031);

          // 1) Sculpted arched spring-steel headband + outer POWER orange spine + inner plush cushion
          const rxOut = 1.24, ryOut = 1.44, cyArch = 0.18;
          const archSteps = 64;
          for (let i = 0; i <= archSteps; i++) {
            const u = i / archSteps;
            const th = THREE.MathUtils.lerp(-0.10 * Math.PI, 1.10 * Math.PI, u);
            const ct = Math.cos(th), st = Math.sin(th);
            const cx = rxOut * ct;
            const cy = cyArch + ryOut * st;
            // Outward unit normal in XY plane
            const nx0 = ct / rxOut, ny0 = st / ryOut;
            const nL = Math.hypot(nx0, ny0) || 1.0;
            const onx = nx0 / nL, ony = ny0 / nL;

            // Band cross-section (sleek tapered width: wider over crown, narrower toward yokes)
            const crownFactor = Math.pow(Math.max(0, Math.sin(u * Math.PI)), 0.65);
            const halfW = THREE.MathUtils.lerp(0.11, 0.22, crownFactor);
            const thick = THREE.MathUtils.lerp(0.045, 0.072, crownFactor);
            const zSteps = 7;
            for (let iz = 0; iz <= zSteps; iz++) {
              const vz = (iz / zSteps) * 2 - 1; // -1..1
              const zPos = vz * halfW;
              const edgeRound = Math.sqrt(Math.max(0.08, 1.0 - vz * vz * 0.72));
              // Outer titanium shell + crisp orange center trim stripe along the crest
              const isOrangeSpine = Math.abs(vz) < 0.22 && u > 0.10 && u < 0.90;
              b.push(
                cx + onx * thick * edgeRound,
                cy + ony * thick * edgeRound,
                zPos,
                onx * 0.92,
                ony * 0.92,
                vz * 0.36,
                isOrangeSpine ? 3 : 1,
                isOrangeSpine ? 0.015 : null,
                isOrangeSpine
              );
              // Inner band surface
              b.push(
                cx - onx * thick * 0.55 * edgeRound,
                cy - ony * thick * 0.55 * edgeRound,
                zPos,
                -onx,
                -ony,
                vz * 0.25,
                0
              );
            }
            // Side bevel edges of headband
            for (const sgn of [-1, 1]) {
              b.push(cx, cy, sgn * halfW, onx * 0.2, ony * 0.2, sgn * 0.98, 1, 0.03);
            }

            // Inner plush head cushion nestled beneath the crown
            if (u >= 0.20 && u <= 0.80) {
              const padEnv = Math.sin(((u - 0.20) / 0.60) * Math.PI);
              const padDepth = 0.105 * Math.pow(padEnv, 0.55);
              const padHalfW = 0.165 * (0.65 + 0.35 * padEnv);
              const px = cx - onx * (thick * 0.55 + padDepth * 0.52);
              const py = cy - ony * (thick * 0.55 + padDepth * 0.52);
              for (let k = 0; k < 8; k++) {
                const a = (k / 8) * Math.PI * 2;
                const ca = Math.cos(a), sa = Math.sin(a);
                const dx = onx * ca * (padDepth * 0.52);
                const dy = ony * ca * (padDepth * 0.52);
                const dz = sa * padHalfW;
                b.push(px + dx, py + dy, dz, onx * ca, ony * ca, sa, 0, 0.08);
              }
            }
          }

          // 2) Machined sizing sliders & articulated C-yokes holding both earcups
          for (const side of [-1, 1]) {
            // Sizing slider collar
            b.addRoundedBox(side * 1.23, 0.10, 0.0, 0.13, 0.30, 0.24, 0.04, 0.036, 1, 3, 0, 0, side * -0.10);
            // Curved fork arms descending onto earcup pivot bosses
            b.addBezierTube(
              [side * 1.24, -0.02, 0.06],
              [side * 1.38, -0.14, 0.18],
              [side * 1.40, -0.28, 0.22],
              [side * 1.32, -0.36, 0.08],
              0.032, 0.032, 1
            );
            b.addBezierTube(
              [side * 1.24, -0.02, -0.06],
              [side * 1.38, -0.14, -0.18],
              [side * 1.40, -0.28, -0.22],
              [side * 1.32, -0.36, -0.08],
              0.032, 0.032, 1
            );

            // 3) Over-ear acoustic earcup (tilted gently inward toward jaw)
            // addLathe rotated rz = side * (-Math.PI/2 - 0.14): yLocal < 0 faces INWARD (cushion), yLocal > 0 faces OUTWARD (shell)
            const cupX = side * 1.12;
            const cupY = -0.36;
            const cupRz = side < 0 ? (Math.PI * 0.5 + 0.14) : (-Math.PI * 0.5 - 0.14);
            b.addLathe(cupX, cupY, 0.0, [
              // Recessed speaker acoustic grille (dark metallic blue)
              [0.02, -0.16, 2],
              [0.24, -0.16, 2],
              [0.32, -0.22, 0],
              // Thick contoured plush leatherette ear cushion
              [0.44, -0.30, 0],
              [0.57, -0.26, 0],
              [0.62, -0.14, 0],
              [0.58, -0.02, 0],
              // Brushed silver-titanium acoustic chassis
              [0.57,  0.04, 1],
              [0.54,  0.14, 1],
              // Crisp glowing POWER orange LED perimeter ring
              [0.51,  0.18, 3],
              [0.47,  0.22, 3],
              // Sculpted outer backplate dome
              [0.44,  0.24, 0],
              [0.30,  0.28, 0],
              [0.14,  0.29, 1],
              [0.02,  0.29, 4]
            ], 0.038, 0, 0, 0, cupRz);

            // Crisp luminous orange accent ring around the outer earcup face
            const ringSteps = 44;
            const cosTilt = Math.cos(cupRz), sinTilt = Math.sin(cupRz);
            for (let k = 0; k < ringSteps; k++) {
              const a = (k / ringSteps) * Math.PI * 2;
              const lx = Math.cos(a) * 0.49;
              const ly = 0.21;
              const lz = Math.sin(a) * 0.49;
              const rx = lx * cosTilt - ly * sinTilt;
              const ry = lx * sinTilt + ly * cosTilt;
              b.push(cupX + rx, cupY + ry, lz, side * 0.9, -0.1, Math.sin(a) * 0.2, 3, 0.008, true);
            }
          }

          // 4) Hero Articulated Boom Microphone (anchored on left earcup, sweeping forward in foreground profile!)
          // Rotary pivot boss on lower-front left earcup
          b.addLathe(-1.26, -0.54, 0.22, [
            [0.14, -0.06, 1], [0.16, 0.0, 3], [0.14, 0.06, 1], [0.02, 0.07, 1]
          ], 0.034, 1, 0, 0, Math.PI * 0.5);

          // Curved brushed-titanium gooseneck boom arm
          b.addBezierTube(
            [-1.26, -0.54, 0.24],
            [-1.24, -0.88, 0.68],
            [-0.78, -1.08, 1.12],
            [-0.18, -1.04, 1.24],
            0.044, 0.028, 1, true
          );
          // Thin POWER orange accent conduit hugging top of boom arm
          b.addBezierTube(
            [-1.24, -0.50, 0.26],
            [-1.21, -0.84, 0.70],
            [-0.76, -1.03, 1.14],
            [-0.18, -0.99, 1.26],
            0.014, 0.026, 3, true
          );

          // Sculpted directional noise-cancelling microphone capsule + acoustic windscreen at boom tip
          b.addLathe(-0.04, -1.02, 1.26, [
            [0.04, -0.18, 1],
            [0.09, -0.15, 3],
            [0.125, -0.09, 0],
            [0.14,  0.00, 0],
            [0.13,  0.10, 0],
            [0.09,  0.17, 1],
            [0.02,  0.19, 4]
          ], 0.028, 0, 0.08, 0.16, -Math.PI * 0.5);
          // Live active-call beacon LED at tip of microphone
          b.addBeacon(0.14, -1.00, 1.29, 0.045, 32, 4);

          // Subtle concentric voice-signal arcs radiating softly in front of mic capsule
          for (let r = 0; r < 3; r++) {
            const rad = 0.20 + r * 0.14;
            for (let s = -10; s <= 10; s++) {
              const a = (s / 10) * 0.68;
              const wx = 0.14 + Math.cos(a) * rad;
              const wy = -1.00 + Math.sin(a) * rad;
              const wz = 1.29 + Math.cos(a) * rad * 0.16;
              b.push(wx, wy, wz, 0.7, Math.sin(a) * 0.5, 0.5, r === 0 ? 4 : 3, 0.012, true);
            }
          }

          // 5) Braided service cord + sleek inline Help Desk control pod dropping from left earcup
          b.addBezierTube(
            [-1.12, -0.92, -0.02],
            [-1.08, -1.24, -0.05],
            [-0.98, -1.52, -0.08],
            [-0.84, -1.94, -0.12],
            0.022, 0.030, 1
          );
          b.addRoundedBox(-1.02, -1.42, -0.06, 0.16, 0.34, 0.09, 0.035, 0.032, 0, 1, 0, 0.18, 0.14);
          b.addBeacon(-1.00, -1.36, -0.01, 0.034, 24, 3);
          b.addBeacon(-1.02, -1.48, -0.01, 0.026, 20, 4);

          data = b.finalize();
          break;
        }

        // 10) Signal Envelope / Incoming Request Beacon
        case 'signal_envelope': {
          const b = new CADBuilder(110, 0.032);
          // Main architectural envelope body
          b.addRoundedBox(0, -0.16, 0, 2.66, 1.72, 0.22, 0.14, 0.052, 0, 1);
          // Subtle recessed document sheet peeking slightly from the top fold
          b.addRoundedBox(0, 0.72, -0.01, 2.24, 0.28, 0.08, 0.04, 0.046, 1, 2);
          // Crisp POWER orange top-flap V-folds meeting at central seal
          b.addBezierTube([-1.22, 0.64, 0.13], [-0.58, 0.24, 0.15], [-0.20, 0.02, 0.16], [0, -0.10, 0.17], 0.026, 0.030, 3, true);
          b.addBezierTube([ 1.22, 0.64, 0.13], [ 0.58, 0.24, 0.15], [ 0.20, 0.02, 0.16], [0, -0.10, 0.17], 0.026, 0.030, 3, true);
          // Lower diagonal fold creases
          b.addBezierTube([-1.22, -0.90, 0.13], [-0.84, -0.60, 0.14], [-0.56, -0.42, 0.14], [-0.32, -0.26, 0.14], 0.018, 0.034, 1);
          b.addBezierTube([ 1.22, -0.90, 0.13], [ 0.84, -0.60, 0.14], [ 0.56, -0.42, 0.14], [ 0.32, -0.26, 0.14], 0.018, 0.034, 1);
          // Luminous central wax/signal seal beacon
          b.addBeacon(0, -0.10, 0.20, 0.15, 68, 4);
          // Clean signal transmission waves radiating above the envelope
          for (let r = 0; r < 3; r++) {
            const rad = 0.44 + r * 0.28;
            for (let s = -15; s <= 15; s++) {
              const a = (s / 15) * 0.72 + Math.PI * 0.5;
              b.push(Math.cos(a) * rad, 0.88 + Math.sin(a) * rad, 0.12, 0, 0, 1, r === 0 ? 4 : 3, 0.012, true);
            }
          }
          data = b.finalize();
          break;
        }

        // 11) Open Industrial Electrical / Service Cabinet (Hinged Door + DIN Rails + Breakers + PLC)
        case 'open_cabinet': {
          const b = new CADBuilder(111, 0.035);
          // Main NEMA Enclosure Box
          b.addRoundedBox(-0.14, 0, -0.18, 1.72, 2.46, 0.72, 0.12, 0.064, 0, 1);
          // Swung-open Hinged Front Door (60°) with Gasket Perimeter & Schematic Pocket
          b.addRoundedBox(-1.42, 0, 0.46, 1.16, 2.38, 0.08, 0.08, 0.062, 1, 3, 0, 0.86, 0);
          b.addRoundedFrame(-1.42, -0.44, 0.52, 0.64, 0.56, 0.04, 0.042, 2, null, 0, 0.86, 0);
          // 3 Internal DIN Rails populated with MCB Circuit Breakers, PLC Controller & Power Supply
          for (let row = 0; row < 3; row++) {
            const ry = 0.68 - row * 0.66;
            b.addBezierTube([-0.86, ry, 0.14], [-0.3, ry, 0.14], [0.1, ry, 0.14], [0.54, ry, 0.14], 0.018, 0.044, 1);
            for (let m = 0; m < 4; m++) {
              const isPLC = row === 1 && m === 2;
              b.addRoundedBox(-0.68 + m * 0.36, ry, 0.24, 0.26, 0.40, 0.22, 0.04, 0.052, isPLC ? 3 : 0, isPLC ? 4 : 1);
              // Breaker toggle lever / status LED
              b.addBeacon(-0.68 + m * 0.36, ry + 0.08, 0.36, 0.035, 16, isPLC ? 4 : 3);
            }
          }
          // Structured vertical/horizontal wiring duct harness
          b.addBezierTube([-0.68, 0.68, 0.28], [-1.02, 0.02, 0.48], [-0.32, -0.34, 0.44], [0.36, -0.64, 0.28], 0.024, 0.042, 3, true);
          data = b.finalize();
          break;
        }

        // 12) 3D Planet Earth Globe + Illuminated Argentina Facing Forward + 10 Glowing Cities + Service Routing Arcs (NO rings!)
        case 'argentina_network': {
          const b = new CADBuilder(112, 0.030);
          const R = 1.98;
          // Pitch globe around X by -36° so Argentina (-37° lat, -64° lon) sits dead-center facing straight forward (+Z)
          const argTilt = THREE.MathUtils.degToRad(-36.0);
          const cosTilt = Math.cos(argTilt);
          const sinTilt = Math.sin(argTilt);
          const orientArg = (x, y, z) => [x, y * cosTilt - z * sinTilt, y * sinTilt + z * cosTilt];

          const total = 15500;
          const golden = Math.PI * (3 - Math.sqrt(5));
          for (let i = 0; i < total; i++) {
            const y = 1 - (i / (total - 1)) * 2;
            const rad = Math.sqrt(Math.max(0, 1 - y * y));
            const th = golden * i;
            const nx = Math.cos(th) * rad, ny = y, nz = Math.sin(th) * rad;
            const lat = THREE.MathUtils.radToDeg(Math.asin(THREE.MathUtils.clamp(ny, -1, 1)));
            let lon = THREE.MathUtils.radToDeg(Math.atan2(nx, nz)) - 64.0;
            if (lon < -180) lon += 360;
            if (lon > 180) lon -= 360;

            let reg = 0;
            let prio = randRange(0.30, 0.98);
            if (pointInPoly2D(lon, lat, ARGENTINA_POLY_2D)) {
              reg = 3; // Argentina glowing HDR gold-amber
              prio = randRange(0.01, 0.24);
            } else {
              let onLand = false;
              for (const poly of CONTINENTS_2D) {
                if (pointInPoly2D(lon, lat, poly)) { onLand = true; break; }
              }
              if (onLand) {
                reg = 1; // Other continents in clean brushed titanium
                prio = randRange(0.08, 0.72);
              } else {
                const isGrid = (Math.abs(lat % 18) < 1.2) || (Math.abs(lon % 18) < 1.2);
                if (!isGrid && rand() > 0.22) continue;
                reg = 2;
                prio = randRange(0.45, 0.98);
              }
            }
            const [rx, ry, rz] = orientArg(nx, ny, nz);
            b.push(rx * R, ry * R, rz * R, rx, ry, rz, reg, prio);
          }

          // Dedicated high-density interior fill of Argentina so the country silhouette reads unmistakably on the front face
          let argFillCount = 0;
          let argGuard = 0;
          while (argFillCount < 820 && argGuard < 14000) {
            argGuard++;
            const lon = randRange(-73.5, -53.5);
            const lat = randRange(-55.2, -21.6);
            if (!pointInPoly2D(lon, lat, ARGENTINA_POLY_2D)) continue;
            const raw = latLonToGlobe(lat, lon, R + 0.014);
            const [rx, ry, rz] = orientArg(raw[0], raw[1], raw[2]);
            const invL = 1.0 / (Math.hypot(rx, ry, rz) || 1.0);
            b.push(rx, ry, rz, rx * invL, ry * invL, rz * invL, 3, randRange(0.01, 0.20), true);
            argFillCount++;
          }

          // Crisp luminous border around Argentina
          for (let i = 0; i < ARGENTINA_POLY_2D.length; i++) {
            const [lon1, lat1] = ARGENTINA_POLY_2D[i];
            const [lon2, lat2] = ARGENTINA_POLY_2D[(i + 1) % ARGENTINA_POLY_2D.length];
            const p1 = orientArg(...latLonToGlobe(lat1, lon1, R + 0.024));
            const p2 = orientArg(...latLonToGlobe(lat2, lon2, R + 0.024));
            for (let s = 0; s <= 10; s++) {
              const t = s / 10;
              const x = p1[0] + (p2[0] - p1[0]) * t;
              const y = p1[1] + (p2[1] - p1[1]) * t;
              const z = p1[2] + (p2[2] - p1[2]) * t;
              const invL = 1.0 / (Math.hypot(x, y, z) || 1.0);
              b.push(x, y, z, x * invL, y * invL, z * invL, 3, 0.006, true);
            }
          }

          // 10 Key Glowing Argentinian Cities + Parabolic Service Routing Arcs
          const cityVecs = ARG_CITIES.map((c) => {
            const p = orientArg(...latLonToGlobe(c.lat, c.lon, R + 0.048));
            b.addBeacon(p[0], p[1], p[2], c.major ? 0.088 : 0.060, c.major ? 48 : 30, 4);
            return new THREE.Vector3(...p);
          });
          const links = [[0, 2], [2, 1], [1, 4], [4, 5], [1, 3], [0, 6], [0, 7], [3, 7], [7, 8], [8, 9], [6, 9]];
          for (const [ia, ib] of links) {
            const a = cityVecs[ia], c = cityVecs[ib];
            const mid = new THREE.Vector3().addVectors(a, c).multiplyScalar(0.5).normalize().multiplyScalar(R + 0.22);
            b.addBezierTube([a.x, a.y, a.z], [mid.x, mid.y, mid.z], [mid.x, mid.y, mid.z], [c.x, c.y, c.z], 0.012, 0.036, 4, true);
          }
          data = b.finalize();
          break;
        }

        // 13) Exploded Precision Motor-Gearbox Assembly (Real CNC Gears + Finned Stator + Junction Box)
        case 'exploded_gearbox': {
          const b = new CADBuilder(113, 0.033);
          // Central precision ground drive shaft
          b.addLathe(0, 0, 0, [[0.11, -1.96, 4], [0.11, 1.96, 4]], 0.046, 4, 0, 0, Math.PI * 0.5);
          // Finned induction motor stator + top terminal junction box
          b.addLathe(-1.32, 0, 0, [
            [0.64, -0.58, 1], [0.76, -0.50, 0], [0.76, 0.50, 0], [0.64, 0.58, 1]
          ], 0.052, 0, 0, 0, Math.PI * 0.5);
          b.addRoundedBox(-1.32, 0.86, 0, 0.56, 0.28, 0.48, 0.06, 0.05, 1, 3);
          for (let f = 0; f < 10; f++) {
            const a = (f / 10) * Math.PI * 2;
            b.addTaperedBeam([-1.84, Math.cos(a) * 0.79, Math.sin(a) * 0.79], [-0.80, Math.cos(a) * 0.79, Math.sin(a) * 0.79], 0.018, 0.018, 0.046, 1);
          }
          // Real involute-style CNC gears along exploded shaft
          b.addGearX(-0.18, 0, 0, 0.78, 0.24, 0.22, 18, 0.042, 3, 1);
          b.addGearX( 0.62, 0, 0, 0.56, 0.20, 0.20, 14, 0.042, 1, 4);
          // Front machined mounting flange with 4 corner bolts
          b.addRoundedBox(1.46, 0, 0, 0.16, 1.46, 1.46, 0.24, 0.058, 1, 4);
          for (const sy of [-0.52, 0.52]) {
            for (const sz of [-0.52, 0.52]) {
              b.addBeacon(1.56, sy, sz, 0.058, 22, 3);
            }
          }
          data = b.finalize();
          break;
        }

        // 14) 4-Stage Engineering Pipeline (Sketch -> CAD -> Module -> Equipment)
        case 'pipeline_4step': {
          const b = new CADBuilder(114, 0.035);
          // Stage 1: Blueprint Sketch Frame
          b.addRoundedFrame(-2.15, 0.05, 0, 0.90, 1.32, 0.08, 0.036, 2, null);
          b.addScreenUI(-2.15, 0.05, 0.01, 0.74, 1.10, 'kiosk');
          // Stage 2: 3D CAD Wireframe Enclosure
          b.addRoundedBox(-0.72, 0.05, 0, 0.88, 1.28, 0.54, 0.12, 0.092, 2, 1, 0, 0.28, 0);
          // Stage 3: Functional Electronic Module
          b.addRoundedBox( 0.72, 0.05, 0, 0.84, 1.20, 0.44, 0.12, 0.060, 0, 3);
          b.addBeacon(0.72, 0.26, 0.24, 0.11, 36, 4);
          // Stage 4: Finished Omega Kiosk Equipment
          b.addRoundedBox( 2.15, 0.05, 0, 0.86, 1.88, 0.48, 0.14, 0.058, 0, 1);
          b.addRoundedFrame(2.15, 0.42, 0.26, 0.66, 0.78, 0.07, 0.036, 1, 2);
          b.addScreenUI(2.15, 0.42, 0.27, 0.56, 0.66, 'kiosk');
          // Bottom milestone progress rail
          b.addBezierTube([-2.15, -1.14, 0], [-0.72, -1.14, 0], [0.72, -1.14, 0], [2.15, -1.14, 0], 0.020, 0.044, 3);
          for (const x of [-2.15, -0.72, 0.72, 2.15]) b.addBeacon(x, -1.14, 0, 0.088, 28, 4);
          data = b.finalize();
          break;
        }

        // 15) Payment Flow Station (Flagship EMV Card -> Flagship POS -> Thermal Receipt)
        case 'payment_flow': {
          const b = new CADBuilder(115, 0.033);
          // Left: Sleek Rounded EMV Bank Card with Gold Chip + Contactless Waves + Embossed Lines
          b.addRoundedBox(-1.94, 0.36, 0.16, 1.36, 0.86, 0.045, 0.09, 0.046, 0, 1, 0.10, 0.34, -0.08);
          b.addRoundedFrame(-2.22, 0.42, 0.26, 0.26, 0.20, 0.03, 0.026, 3, 4, 0.10, 0.34, -0.08);
          b.addBezierTube([-2.32, 0.14, 0.24], [-2.05, 0.14, 0.20], [-1.75, 0.14, 0.14], [-1.52, 0.14, 0.08], 0.012, 0.036, 4);
          // Center: Flagship POS Terminal with full UI screen
          appendFlagshipPOS(b, 0.0, -0.08, 0.0, 0.62, -0.14);
          // Right: Issued Thermal Receipt Ticket with crisp printed rows & checkmark
          b.addRoundedBox(1.90, 0.16, 0.08, 0.88, 1.38, 0.035, 0.05, 0.050, 2, 1, 0, -0.24, 0);
          for (let l = 0; l < 5; l++) {
            b.addBezierTube([1.62, 0.56 - l * 0.20, 0.12], [1.80, 0.56 - l * 0.20, 0.10], [1.96, 0.56 - l * 0.20, 0.08], [2.14, 0.56 - l * 0.20, 0.06], 0.012, 0.036, l === 0 ? 3 : 4);
          }
          // Luminous parabolic payment signal arcs
          b.addBezierTube([-1.22, 0.45, 0.18], [-0.82, 0.88, 0.30], [-0.45, 0.92, 0.24], [-0.15, 0.72, 0.18], 0.018, 0.036, 4, true);
          b.addBezierTube([ 0.35, 0.48, 0.16], [ 0.78, 0.78, 0.24], [ 1.15, 0.62, 0.20], [ 1.44, 0.34, 0.12], 0.018, 0.036, 3, true);
          data = b.finalize();
          break;
        }

        // 16) Omega Self-Service Kiosk (Sculpted Pedestal + Tilted Glass Head + Peripheral Deck + UI)
        case 'omega_kiosk': {
          const b = new CADBuilder(116, 0.033);
          b.addRoundedBox(0, -1.96, 0.08, 1.46, 0.14, 1.10, 0.18, 0.058, 1, 3);
          b.addRoundedBox(0, -0.82, -0.06, 1.08, 2.08, 0.60, 0.16, 0.056, 0, 1);
          // Brushed aluminum side accent blades
          b.addRoundedBox(-0.56, 0.08, 0.02, 0.06, 3.20, 0.24, 0.03, 0.058, 1, 3);
          b.addRoundedBox( 0.56, 0.08, 0.02, 0.06, 3.20, 0.24, 0.03, 0.058, 1, 3);
          // Tilted 22" Capacitive Touchscreen Head + Live Kiosk UI
          b.addRoundedBox(0,  0.98,  0.04, 1.22, 1.62, 0.38, 0.16, 0.054, 0, 1, -0.18, 0, 0);
          b.addRoundedFrame(0, 1.00, 0.26, 0.98, 1.28, 0.08, 0.034, 1, 2, -0.18, 0, 0);
          b.addScreenUI(0, 1.00, 0.27, 0.86, 1.12, 'kiosk', -0.18, 0, 0);
          // Protruding Waist-Height Transaction Deck (NFC + QR Scanner + Thermal Printer)
          b.addRoundedBox(0, -0.10, 0.36, 1.10, 0.24, 0.36, 0.08, 0.050, 1, 3);
          b.addBeacon(-0.34, -0.08, 0.55, 0.075, 28, 4);
          b.addBezierTube([0.08, -0.10, 0.56], [0.18, -0.10, 0.56], [0.28, -0.10, 0.56], [0.40, -0.10, 0.56], 0.018, 0.032, 3, true);
          data = b.finalize();
          break;
        }

        // 17) Ω-BOX Smart Parcel Locker Bank (Varied Compartment Sizes + Open Locker Door with Glowing Parcel!)
        case 'omega_box': {
          const b = new CADBuilder(117, 0.035);
          b.addRoundedBox(0, 0, 0, 3.56, 2.44, 0.68, 0.12, 0.070, 0, 1);
          const cols = 5;
          const cw = 3.30 / cols;
          for (let c = 0; c < cols; c++) {
            const cx = -1.65 + (c + 0.5) * cw;
            if (c === 2) {
              // Central Control Column: Touchscreen + QR/NFC Reader + Bottom Parcel Bay
              b.addRoundedFrame(cx, 0.52, 0.36, cw - 0.10, 0.96, 0.06, 0.036, 1, 2);
              b.addScreenUI(cx, 0.52, 0.37, cw - 0.20, 0.82, 'kiosk');
              b.addBeacon(cx, -0.12, 0.37, 0.075, 28, 4);
              b.addRoundedFrame(cx, -0.72, 0.36, cw - 0.08, 0.82, 0.05, 0.044, 1, null);
              continue;
            }
            // Varied realistic locker heights (small top, medium mid, large bottom)
            const rows = [
              { cy:  0.86, h: 0.44 },
              { cy:  0.34, h: 0.48 },
              { cy: -0.22, h: 0.52 },
              { cy: -0.84, h: 0.60 }
            ];
            for (let r = 0; r < rows.length; r++) {
              const isOpenDoor = (c === 3 && r === 1);
              if (isOpenDoor) {
                // Illuminated open locker bay + parcel inside + door swung open 38°!
                b.addRoundedFrame(cx, rows[r].cy, 0.36, cw - 0.08, rows[r].h - 0.06, 0.04, 0.034, 3, null);
                b.addRoundedBox(cx, rows[r].cy - 0.04, 0.26, cw * 0.56, rows[r].h * 0.58, 0.34, 0.04, 0.046, 3, 4);
                b.addRoundedBox(cx + cw * 0.42, rows[r].cy, 0.56, cw - 0.08, rows[r].h - 0.06, 0.04, 0.03, 0.048, 1, 4, 0, -0.68, 0);
              } else {
                b.addRoundedFrame(cx, rows[r].cy, 0.355, cw - 0.08, rows[r].h - 0.06, 0.05, 0.044, 1, null);
              }
            }
          }
          data = b.finalize();
          break;
        }

        // 18) Ω Dispenser (Instant Card Issuing Kiosk with Emerging EMV Card + Visible Card Hopper)
        case 'omega_dispenser': {
          const b = new CADBuilder(118, 0.033);
          b.addRoundedBox(0, -1.88, 0.06, 1.34, 0.14, 1.00, 0.16, 0.058, 1, 3);
          b.addRoundedBox(0,  0.00, 0.00, 1.06, 3.58, 0.58, 0.16, 0.060, 0, 1);
          // Upper Touchscreen + Live UI
          b.addRoundedFrame(0, 0.92, 0.31, 0.84, 1.00, 0.08, 0.034, 1, 2);
          b.addScreenUI(0, 0.92, 0.32, 0.72, 0.86, 'pos');
          // Backlit Card Dispenser Throat + Emerging EMV Bank Card with Gold Chip
          b.addRoundedBox(0, -0.16, 0.34, 0.66, 0.24, 0.20, 0.06, 0.046, 1, 3);
          b.addRoundedBox(0, -0.16, 0.58, 0.44, 0.032, 0.30, 0.04, 0.032, 3, 4);
          b.addBeacon(-0.10, -0.14, 0.64, 0.045, 20, 4);
          // Visible Internal Vertical Card Cartridge Hopper
          b.addRoundedBox(0, -0.84, 0.04, 0.38, 1.00, 0.30, 0.06, 0.054, 2, 3);
          for (let k = 0; k < 5; k++) {
            b.addBezierTube([-0.14, -0.50 - k * 0.16, 0.20], [-0.04, -0.50 - k * 0.16, 0.20], [0.04, -0.50 - k * 0.16, 0.20], [0.14, -0.50 - k * 0.16, 0.20], 0.012, 0.036, 4);
          }
          data = b.finalize();
          break;
        }

        // 19) Ω-47-ABC Border Control Biometric E-Gate (Corridor + Glass Wings + ICAO Scanner + Facial Camera Totem)
        case 'omega_egate': {
          const b = new CADBuilder(119, 0.035);
          // Twin Streamlined Pedestal Lanes
          b.addRoundedBox(-1.20, -0.28, 0, 0.48, 1.58, 2.36, 0.16, 0.064, 0, 1);
          b.addRoundedBox( 1.20, -0.28, 0, 0.48, 1.58, 2.36, 0.16, 0.064, 0, 1);
          // Translucent Illuminated Glass Barrier Wings
          b.addRoundedFrame(-0.48, -0.06, 0.12, 0.88, 1.34, 0.08, 0.038, 4, 2);
          b.addRoundedFrame( 0.48, -0.06, 0.12, 0.88, 1.34, 0.08, 0.038, 4, 2);
          // Angled ICAO Passport Optical Scanner Console (right entry)
          b.addRoundedBox(1.20, 0.62, 0.72, 0.44, 0.22, 0.56, 0.08, 0.050, 1, 3, 0.18, 0, 0);
          b.addBeacon(1.20, 0.80, 0.72, 0.085, 32, 4);
          // Overhead Architectural Biometric Arch + Facial Recognition Camera Ring
          b.addBezierTube([-1.20, 0.50, -0.78], [-1.20, 1.76, -0.78], [1.20, 1.76, -0.78], [1.20, 0.50, -0.78], 0.050, 0.046, 3, true);
          b.addLathe(0, 1.46, -0.74, [[0.18, 0, 1], [0.18, 0.08, 4], [0.09, 0.10, 3]], 0.036, 4, Math.PI * 0.5, 0, 0);
          // Illuminated Directional Floor Lane Chevrons
          for (let c = 0; c < 3; c++) {
            const cz = 0.82 - c * 0.58;
            b.addBezierTube([-0.36, -1.04, cz + 0.16], [-0.18, -1.04, cz], [-0.08, -1.04, cz - 0.08], [0, -1.04, cz - 0.16], 0.016, 0.036, 4, true);
            b.addBezierTube([ 0.36, -1.04, cz + 0.16], [ 0.18, -1.04, cz], [ 0.08, -1.04, cz - 0.08], [0, -1.04, cz - 0.16], 0.016, 0.036, 4, true);
          }
          data = b.finalize();
          break;
        }

        // 20) Ω-1000 Medical Health Check-In Cabin (Acoustic Booth + ECG Screen + Medical Cross + Stool)
        case 'omega_health_booth': {
          const b = new CADBuilder(120, 0.035);
          b.addRoundedBox(0, -1.80, 0, 2.32, 0.14, 1.92, 0.16, 0.070, 1, 1);
          b.addRoundedBox(0,  0.00, -0.88, 2.32, 3.48, 0.14, 0.14, 0.072, 0, 1);
          b.addRoundedBox(0,  1.70, 0, 2.32, 0.14, 1.92, 0.16, 0.070, 0, 3);
          b.addRoundedBox(-1.08, 0.0, -0.12, 0.14, 3.48, 1.56, 0.12, 0.074, 2, 1);
          // Clinical Diagnostic Console + Live ECG Display
          b.addRoundedBox(0.22, -0.14, -0.44, 1.04, 1.60, 0.42, 0.12, 0.058, 1, 3);
          b.addRoundedFrame(0.22, 0.28, -0.22, 0.82, 0.60, 0.06, 0.036, 1, 2);
          b.addScreenUI(0.22, 0.28, -0.21, 0.72, 0.50, 'ecg');
          // Ergonomic Patient Stool
          b.addLathe(-0.42, -1.72, 0.28, [[0.24, 0, 1], [0.07, 0.06, 1], [0.07, 0.52, 1], [0.36, 0.54, 1], [0.36, 0.64, 3]], 0.050, 1);
          // Illuminated Medical Cross Canopy Beacon
          b.addBezierTube([-0.24, 1.70, 0.98], [-0.06, 1.70, 0.98], [0.06, 1.70, 0.98], [0.24, 1.70, 0.98], 0.026, 0.032, 4, true);
          b.addBezierTube([0, 1.46, 0.98], [0, 1.62, 0.98], [0, 1.76, 0.98], [0, 1.94, 0.98], 0.026, 0.032, 4, true);
          data = b.finalize();
          break;
        }

        // 21) ΩMEGA Networked Fleet of Self-Service Kiosks
        case 'kiosk_network': {
          const b = new CADBuilder(121, 0.035);
          b.addRoundedBox(0, 0.58, -0.58, 0.96, 1.32, 0.64, 0.14, 0.058, 1, 3);
          b.addBeacon(0, 0.90, -0.20, 0.15, 48, 4);
          const ks = [[-1.92, -0.35, 0.36, 0.28], [0, -0.45, 0.88, 0], [1.92, -0.35, 0.36, -0.28]];
          for (const [kx, ky, kz, ry] of ks) {
            b.addRoundedBox(kx, ky, kz, 0.76, 1.94, 0.38, 0.12, 0.062, 0, 1, 0, ry, 0);
            b.addRoundedFrame(kx, ky + 0.36, kz + 0.21, 0.56, 0.70, 0.06, 0.038, 1, 2, 0, ry, 0);
            b.addScreenUI(kx, ky + 0.36, kz + 0.22, 0.46, 0.58, 'kiosk', 0, ry, 0);
            b.addBezierTube([0, 0.58, -0.24], [kx * 0.4, 0.98, 0.15], [kx * 0.8, ky + 0.95, kz * 0.8], [kx, ky + 0.58, kz], 0.022, 0.042, 3, true);
          }
          data = b.finalize();
          break;
        }

        // 22) 26-Year Architectural Helical Timeline Totem
        case 'timeline_totem': {
          const b = new CADBuilder(122, 0.034);
          b.addLathe(0, 0, 0, [[0.10, -1.94, 3], [0.10, 1.94, 3]], 0.048, 3);
          for (let i = 0; i < 26; i++) {
            const y = -1.76 + (i / 25) * 3.52;
            const twist = (i / 25) * 0.92;
            const w = 1.72 - Math.abs(i - 13) * 0.028;
            const isKey = i === 0 || i === 12 || i === 25;
            b.addRoundedBox(0, y, 0, w, 0.048, 0.94, 0.10, 0.072, isKey ? 1 : 0, isKey ? 4 : 1, 0, twist, 0);
          }
          b.addBeacon(0, 1.96, 0, 0.16, 56, 4);
          data = b.finalize();
          break;
        }

        // 23) Precision Holographic CAD Metrology Stage (Sculptural 3D Engineering Assembly + Gimbal Rings)
        case 'blueprint_board': {
          const b = new CADBuilder(123, 0.032);
          // 1) Machined rotary metrology pedestal base (tiered graphite + brushed titanium rim + orange index ring)
          b.addLathe(0, -1.55, 0, [
            [1.68, 0.00, 0], [1.72, 0.12, 1], [1.56, 0.24, 0],
            [1.48, 0.28, 3], [1.34, 0.34, 1], [1.18, 0.44, 0],
            [0.92, 0.46, 2], [0.42, 0.46, 2], [0.05, 0.46, 4]
          ], 0.044, 0);
          // Degree calibration ticks & radial laser grid around pedestal top
          for (let i = 0; i < 24; i++) {
            const a = (i / 24) * Math.PI * 2;
            const r0 = i % 3 === 0 ? 1.18 : 1.30;
            const r1 = 1.46;
            const reg = i % 6 === 0 ? 3 : 1;
            b.addTaperedBeam(
              [Math.cos(a) * r0, -1.10, Math.sin(a) * r0],
              [Math.cos(a) * r1, -1.10, Math.sin(a) * r1],
              0.015, 0.015, 0.034, reg
            );
          }
          // 4 precision vertical optical projector pylons around the metrology deck
          for (let i = 0; i < 4; i++) {
            const a = (i / 4) * Math.PI * 2 + Math.PI * 0.25;
            const px = Math.cos(a) * 1.28;
            const pz = Math.sin(a) * 1.28;
            b.addTaperedBeam([px, -1.14, pz], [px * 0.86, -0.58, pz * 0.86], 0.055, 0.034, 0.036, 1);
            b.addBeacon(px * 0.86, -0.56, pz * 0.86, 0.055, 22, 3);
            // Subtle optical projection beams converging toward the floating CAD core
            b.addBezierTube(
              [px * 0.86, -0.55, pz * 0.86],
              [px * 0.52, -0.22, pz * 0.52],
              [px * 0.28,  0.02, pz * 0.28],
              [px * 0.14,  0.14, pz * 0.14],
              0.010, 0.042, 4
            );
          }

          // 2) Floating Sculpted 3D CAD Engineering Core (precision chassis block + internal gear + optical core)
          b.addRoundedBox(0, 0.26, 0, 1.06, 1.18, 0.72, 0.14, 0.052, 0, 1, 0.12, 0.36, -0.06);
          b.addRoundedFrame(0, 0.34, 0.38, 0.76, 0.72, 0.08, 0.034, 1, 2, 0.12, 0.36, -0.06);
          b.addScreenUI(0, 0.34, 0.39, 0.64, 0.60, 'kiosk', 0.12, 0.36, -0.06);
          // Internal exposed precision actuator gear on side + glowing core node
          b.addGearX(0.62, 0.14, 0.02, 0.38, 0.15, 0.14, 14, 0.036, 3, 1);
          b.addBeacon(0, 0.26, 0, 0.14, 42, 4);

          // 3) Dual Counter-Tilted Precision Calibration Gimbal Rings (true 3D aerospace CAD depth)
          const ringSteps = 128;
          for (let i = 0; i < ringSteps; i++) {
            const a = (i / ringSteps) * Math.PI * 2;
            const ca = Math.cos(a), sa = Math.sin(a);
            // Outer brushed-titanium azimuth calibration ring (tilted +24 deg)
            const rOut = 1.56;
            const ox = ca * rOut;
            const oy = 0.24 + sa * rOut * Math.sin(0.42);
            const oz = sa * rOut * Math.cos(0.42);
            b.push(ox, oy, oz, ca, 0.35, sa, i % 8 === 0 ? 4 : 1, 0.018, true);
            b.push(ox * 1.03, oy, oz * 1.03, ca, 0.35, sa, 1, 0.022, true);
            // Inner signature POWER orange precision elevation ring (tilted -52 deg, orthogonal)
            const rIn = 1.24;
            const ix = ca * rIn * Math.cos(0.55);
            const iy = 0.26 + sa * rIn;
            const iz = ca * rIn * Math.sin(0.55);
            b.push(ix, iy, iz, ca, sa, 0.4, i % 10 === 0 ? 4 : 3, 0.014, true);
            b.push(ix * 0.96, iy * 0.98 + 0.01, iz * 0.96, ca, sa, 0.4, 3, 0.02, true);
          }

          // 4) Orthogonal 3D CAD Coordinate Axes + Floating Precision Vernier Nodes
          b.addTaperedBeam([-1.75, 0.26, 0], [1.75, 0.26, 0], 0.012, 0.012, 0.04, 1);
          b.addTaperedBeam([0, -0.95, 0], [0, 1.72, 0], 0.012, 0.012, 0.04, 3);
          b.addBeacon(0, 1.74, 0, 0.075, 28, 3);
          b.addBeacon(-1.76, 0.26, 0, 0.06, 20, 4);
          b.addBeacon(1.76, 0.26, 0, 0.06, 20, 4);

          // 5) Floating Secondary Telemetry Module (exploded CAD assembly verification satellite)
          b.addRoundedBox(-1.18, 1.08, 0.36, 0.58, 0.40, 0.14, 0.06, 0.044, 0, 1, -0.08, 0.38, 0.04);
          b.addRoundedFrame(-1.14, 1.08, 0.44, 0.46, 0.28, 0.04, 0.032, 3, 2, -0.08, 0.38, 0.04);
          b.addBezierTube([-0.86, 0.96, 0.32], [-0.55, 0.84, 0.22], [-0.36, 0.68, 0.16], [-0.24, 0.56, 0.12], 0.013, 0.038, 3, true);

          data = b.finalize();
          break;
        }

        // 24) Modular Configuration (Base Chassis + Orbiting Attachable Peripherals)
        case 'modular_config':
        default: {
          const b = new CADBuilder(124, 0.034);
          b.addRoundedBox(0, 0, 0, 1.16, 2.30, 0.56, 0.16, 0.058, 0, 1);
          b.addRoundedFrame(0, 0.46, 0.30, 0.90, 1.06, 0.08, 0.036, 1, 2);
          b.addScreenUI(0, 0.46, 0.31, 0.78, 0.92, 'kiosk');
          const periphs = [
            { pos: [-1.58,  0.66, 0.16], size: [0.62, 0.44, 0.36], reg: 3 },
            { pos: [ 1.58,  0.56, 0.16], size: [0.60, 0.54, 0.38], reg: 1 },
            { pos: [-1.54, -0.58, 0.14], size: [0.68, 0.48, 0.44], reg: 1 },
            { pos: [ 1.54, -0.62, 0.14], size: [0.72, 0.64, 0.48], reg: 3 }
          ];
          for (const p of periphs) {
            b.addRoundedBox(p.pos[0], p.pos[1], p.pos[2], p.size[0], p.size[1], p.size[2], 0.10, 0.054, 0, p.reg);
            b.addBezierTube(
              [Math.sign(p.pos[0]) * 0.58, p.pos[1], 0.12],
              [Math.sign(p.pos[0]) * 0.88, p.pos[1], 0.14],
              [Math.sign(p.pos[0]) * 1.05, p.pos[1], 0.15],
              [p.pos[0] - Math.sign(p.pos[0]) * 0.34, p.pos[1], p.pos[2]],
              0.018, 0.038, 4, true
            );
          }
          data = b.finalize();
          break;
        }
      }

      modelCache.set(id, data);
      return data;
    }

    // =========================================================================
    // 3. COMPLETE POWER SITEMAP & CONTENT ARCHITECTURE (ALL 30 ROUTES)
    // =========================================================================
    const OMEGA_SOLUTIONS = [
      {
        slug: 'omega-47-abc',
        title: 'Ω-47-ABC',
        tag: 'Cruce automatizado de fronteras',
        heroModel: 'omega_egate',
        image: './assets/equipment/omega/omega-50.webp',
        scope: 'Pasos fronterizos terrestres, puertos, aeropuertos y organismos de Migraciones y Seguridad.',
        summary: 'Control migratorio automatizado con lectores ICAO, reconocimiento facial biométrico e integración con bases de alertas.',
        operatoria: 'El viajero presenta su pasaporte o documento electrónico; el sistema valida autenticidad, compara biometría facial, consulta restricciones migratorias y habilita el paso automáticamente o deriva ante alertas. Admite circuito de Pase Exprés.',
        benefits: [
          'Agilización del tránsito migratorio con reducción drástica de filas y tiempos de procesamiento.',
          'Verificación biométrica automatizada que reduce errores humanos y refuerza la seguridad nacional.',
          'Prevención de delitos transfronterizos con validación contra alertas nacionales e internacionales.',
          'Trazabilidad digital completa y opción de modelo de Pase Exprés arancelado.'
        ],
        strategicValue: 'Modernizar el control fronterizo combinando agilidad migratoria, seguridad nacional y eficiencia operativa con trazabilidad integral.'
      },
      {
        slug: 'omega-acceso',
        title: 'Ω Acceso',
        tag: 'Control de acceso y circulación',
        heroModel: 'omega_egate',
        image: './assets/equipment/omega/omega-500.webp',
        scope: 'Edificios públicos, plantas industriales, infraestructura crítica, centros logísticos y áreas restringidas.',
        summary: 'Plataforma de seguridad inteligente con validación documental, biometría facial, molinetes y monitoreo con visión artificial.',
        operatoria: 'La persona presenta credencial o documento ante la terminal, el sistema valida identidad y permisos por horario/sector, habilita barreras o molinetes y supervisa circulación interna e incluso uso obligatorio de EPP mediante visión artificial.',
        benefits: [
          'Control integral de identidad combinando documento y reconocimiento biométrico.',
          'Seguridad por niveles de autorización según perfil, sector y franja horaria.',
          'Supervisión de circulación y detección preventiva de falta de elementos de protección personal.',
          'Registro auditable de ingresos, visitas, movimientos e incidencias en plataforma central.'
        ],
        strategicValue: 'Transformar la vigilancia tradicional en una plataforma integrada de seguridad preventiva, identificación inteligente y supervisión operativa.'
      },
      {
        slug: 'omega-dispenser',
        title: 'Ω Dispenser',
        tag: 'Entrega automatizada de tarjetas',
        heroModel: 'omega_dispenser',
        image: './assets/equipment/omega/omega-42.webp',
        scope: 'Bancos, entidades financieras, emisores de tarjetas de crédito/débito y organizaciones con credenciales físicas.',
        summary: 'Emisión y entrega inmediata de tarjetas bancarias, reposiciones y credenciales sin intervención presencial ni logística postal.',
        operatoria: 'El usuario se autentica en la terminal, solicita alta, reposición por pérdida/deterioro o retiro; el sistema valida en tiempo real con el emisor, aplica protocolos de seguridad y dispensa la tarjeta activada en minutos.',
        benefits: [
          'Entrega inmediata en minutos sin demoras de correo ni logística física fallida.',
          'Herramienta directa para captación de nuevos clientes e inclusión financiera territorial.',
          'Operación multientidad: una misma red puede atender tarjetas de distintos emisores.',
          'Validación de identidad, autorización electrónica y trazabilidad de cada entrega.'
        ],
        strategicValue: 'Reemplazar la distribución postal costosa y lenta por una red descentralizada de emisión inmediata, segura y escalable.'
      },
      {
        slug: 'omega-nosocomios',
        title: 'Ω Nosocomios',
        tag: 'Autogestión hospitalaria',
        heroModel: 'omega_health_booth',
        image: './assets/equipment/omega/omega-47.webp',
        scope: 'Hospitales, clínicas, sanatorios y centros de atención ambulatoria públicos y privados.',
        summary: 'Admisión autoasistida de pacientes con validación documental, prueba de vida biométrica y confirmación automática de turnos.',
        operatoria: 'El paciente presenta DNI o pasaporte; la terminal valida autenticidad y rostro con prueba de vida, consulta la agenda hospitalaria existente y registra la asistencia automáticamente en el sistema clínico.',
        benefits: [
          'Seguridad del paciente: elimina errores de identificación y suplantación en historias clínicas.',
          'Descongestión de admisión y menor tiempo de espera desde el ingreso.',
          'Integración directa con sistemas hospitalarios existentes sin reemplazarlos.',
          'Trazabilidad, estadísticas y auditoría en tiempo real de toda la demanda.'
        ],
        strategicValue: 'Fortalecer la integridad clínica y transformar la admisión hospitalaria en un circuito digital, seguro y trazable.'
      },
      {
        slug: 'omega-a4',
        title: 'Ω-A4',
        tag: 'Emisión automatizada de certificados',
        heroModel: 'thermal_printer',
        image: './assets/equipment/omega/omega-600.webp',
        scope: 'Registros Civiles, bancos, municipios y organismos emisores de documentación oficial.',
        summary: 'Autoservicio para gestionar, abonar e imprimir certificados en formato A4, oficio o papel de seguridad con tinta ferromagnética.',
        operatoria: 'El ciudadano elige el trámite, valida su identidad, abona electrónicamente si corresponde y retira el documento físico impreso en el acto con integración directa a los sistemas del organismo.',
        benefits: [
          'Emisión inmediata en el punto de atención sin depender de ventanillas.',
          'Versatilidad documental: formatos A4, oficio, cheques y papel de seguridad.',
          'Descentralización territorial en municipios, bancos y hospitales sin abrir nuevas sedes.',
          'Escalable mediante actualizaciones de software para sumar nuevos trámites.'
        ],
        strategicValue: 'Convertir la emisión oficial en un servicio descentralizado donde el ciudadano completa el trámite y retira su documento en una sola operación.'
      },
      {
        slug: 'omega-boarding',
        title: 'Ω Boarding',
        tag: 'Validación de pases de abordar',
        heroModel: 'barcode_scanner',
        image: './assets/equipment/omega/omega-1800.webp',
        scope: 'Aeropuertos, terminales aéreas y operadores de infraestructura aeroportuaria.',
        summary: 'Control automatizado de boarding pass QR/barras con barreras motorizadas para ordenar el flujo hacia seguridad y migraciones.',
        operatoria: 'El pasajero apoya su pase de abordar en el lector; el sistema valida vigencia y sector con los sistemas aeroportuarios y habilita la barrera, bloqueando duplicados o accesos no autorizados con alerta inmediata.',
        benefits: [
          'Ordenamiento del flujo de pasajeros según la capacidad real de los controles.',
          'Reducción de filas y aglomeraciones en zonas de preembarque en horarios pico.',
          'Detección automática de pases inválidos, duplicados o fuera de horario.',
          'Implementación modular sin reformas estructurales mayores en la terminal.'
        ],
        strategicValue: 'Optimizar la capacidad operativa aeroportuaria y ordenar el flujo previo al embarque sin ampliar infraestructura edilicia.'
      },
      {
        slug: 'omega-box',
        title: 'Ω-BOX',
        tag: 'Lockers inteligentes',
        heroModel: 'omega_box',
        image: './assets/equipment/omega/omega-5000m.webp',
        scope: 'Organismos públicos, logística, correos, hospitales, municipios y comercio electrónico.',
        summary: 'Módulos de casilleros con cerraduras electrónicas y trazabilidad centralizada para entrega, recepción y retiro 24/7.',
        operatoria: 'El organismo o proveedor deposita el envío en un compartimiento asignado; el destinatario recibe código QR o clave, valida identidad en la terminal y retira con registro completo de fecha, hora y usuario.',
        benefits: [
          'Eficiencia logística al eliminar entregas fallidas y gestiones manuales repetitivas.',
          'Compartimientos seguros con registro electrónico de depósito y retiro.',
          'Horarios extendidos 24/7 para documentación oficial, insumos, medicamentos o paquetería.',
          'Diseño modular adaptable en cantidad y tamaño de compartimientos.'
        ],
        strategicValue: 'Construir una red territorial automatizada y descentralizada de entrega y retiro con control integral y baja inversión operativa.'
      },
      {
        slug: 'omega',
        title: 'ΩMEGA',
        tag: 'Red de autoservicio institucional',
        heroModel: 'server_rack',
        image: './assets/equipment/omega/omega-5000.webp',
        scope: 'Organismos gubernamentales, empresas de servicios, entidades financieras y redes de atención.',
        summary: 'Plataforma multifuncional de autoservicio y atención remota por videollamada para llevar servicios a todo el territorio sin abrir sucursales.',
        operatoria: 'Desde terminales distribuidas, el usuario realiza consultas, trámites, pagos, validaciones documentales y emisión de comprobantes; cuando requiere asistencia humana, se conecta por videollamada con un operador centralizado.',
        benefits: [
          'Cobertura territorial masiva en ciudades y localidades alejadas sin costo edilicio.',
          'Combina autoservicio autónomo con atención remota asistida por videollamada.',
          'Operación multiinstitucional: una misma red admite múltiples trámites y organismos.',
          'Integración directa con sistemas centrales existentes.'
        ],
        strategicValue: 'Transformar la atención presencial en una red nacional digital y asistida remotamente con costos de operación muy inferiores.'
      },
      {
        slug: 'omega-3600',
        title: 'Ω-3600',
        tag: 'Terminal transaccional antivandálica',
        heroModel: 'cash_vault',
        image: './assets/equipment/omega/omega-3600.webp',
        scope: 'Estaciones ferroviarias, terminales de ómnibus, puertos, peajes, banca y espacios públicos de alta exposición.',
        summary: 'Terminal de recaudación reforzada con pantalla antivandálica, validadores electrónicos de billetes y caja de seguridad interna.',
        operatoria: 'El usuario selecciona el servicio o tarifa, introduce billetes en el validador que autentica denominación y legitimidad, almacena los valores en bóveda interna protegida, emite comprobante y reporta en tiempo real.',
        benefits: [
          'Estructura reforzada y pantalla resistente a impactos para entornos de alta exposición.',
          'Validación electrónica y resguardo protegido del efectivo sin manipulación directa.',
          'Operación extendida hasta 24 horas en puntos donde no es viable mantener cajas.',
          'Monitoreo remoto de recaudación, estado técnico y logística de retiro de valores.'
        ],
        strategicValue: 'Llevar la recaudación automatizada a espacios públicos intensivos combinando resistencia física, resguardo de valores y telemetría centralizada.'
      },
      {
        slug: 'omega-1000',
        title: 'Ω-1000',
        tag: 'Cabina de controles básicos de salud',
        heroModel: 'omega_health_booth',
        image: './assets/equipment/omega/omega-1000.webp',
        scope: 'Salud pública y privada, centros de atención primaria, prepagas, parques industriales, puertos y yacimientos.',
        summary: 'Cabina automatizada de atención primaria con medición de parámetros vitales, historia digital y telemedicina supervisada.',
        operatoria: 'El paciente ingresa, se identifica y sigue la guía en pantalla para medir presión arterial, frecuencia cardíaca, temperatura, saturación de oxígeno y peso; los resultados se envían a la plataforma sanitaria para evaluación o teleconsulta.',
        benefits: [
          'Expansión territorial de la atención primaria hacia zonas rurales, industriales o remotas.',
          'Detección temprana y seguimiento periódico de parámetros vitales con registro digital.',
          'Optimización de profesionales médicos mediante evaluación remota y derivación ordenada.',
          'Integración con plataformas sanitarias y servicios de telemedicina existentes.'
        ],
        strategicValue: 'Acercar la evaluación médica inicial al lugar donde está la persona mediante conectividad, sensores clínicos y supervisión sanitaria.'
      },
      {
        slug: 'cool-pay',
        title: 'Sistema Cool Pay',
        tag: 'Recaudación en efectivo y medios electrónicos',
        heroModel: 'payment_flow',
        image: './assets/equipment/omega/omega-3600.webp',
        scope: 'Telefonía, estacionamientos, cines, clubes, retail, municipios y redes de cobranza 24/7.',
        summary: 'Integra hardware industrial y software de recaudación para cobros en efectivo, tarjetas y billeteras sin colas en caja.',
        operatoria: 'El cliente selecciona el servicio o factura en pantalla, abona en efectivo o medios electrónicos con validación automática y recibe comprobante fiscal o ticket al instante, operando las 24 horas.',
        benefits: [
          'Aumenta bocas de venta y cobro de manera rápida con menor costo de puesto de atención.',
          'Reduce filas en caja y comisiones operativas al integrar efectivo y pagos electrónicos.',
          'Operación continua 24/7 con conciliación digital y monitoreo remoto.',
          'Escalable a estacionamientos, clubes, cines, telefonía y organismos municipales.'
        ],
        strategicValue: 'Expandir los puntos de recaudación presencial 24/7 integrando validación segura de efectivo y pagos electrónicos en una sola plataforma.'
      },
      {
        slug: 'omega-47-identidad',
        title: 'Ω-47-Identidad',
        tag: 'Onboarding y reconocimiento facial',
        heroModel: 'biometric_scanner',
        image: './assets/equipment/omega/omega-47.webp',
        scope: 'Bancos, fintech, telecomunicaciones, organismos públicos y empresas que requieren alta segura de clientes.',
        summary: 'Onboarding presencial y digital con lectura documental, matching de rostros y validación biométrica de identidad.',
        operatoria: 'El usuario presenta su DNI o pasaporte y mira a la cámara; el sistema verifica autenticidad del documento, ejecuta reconocimiento facial biométrico en tiempo real y confirma la identidad antes de habilitar el alta.',
        benefits: [
          'Validación documental y matching facial biométrico en segundos.',
          'Previene suplantación de identidad y reduce fraude en procesos de onboarding.',
          'Integra biometría facial con sistemas centrales bancarios o gubernamentales.',
          'Registro auditable de cada verificación de identidad.'
        ],
        strategicValue: 'Acelerar el alta segura de clientes y usuarios con validación biométrica confiable en puntos de atención y canales digitales.'
      },
      {
        slug: 'totem-turnos',
        title: 'Tótem Turnos Web',
        tag: 'Flujo de personas y gestión de filas',
        heroModel: 'omega_kiosk',
        image: './assets/equipment/omega/omega-1000.webp',
        scope: 'Clínicas, hospitales, bancos, municipios, oficinas comerciales y centros de atención masiva.',
        summary: 'Software y tótems de turnos web para ordenar la circulación de personas, reducir esperas y evitar aglomeraciones.',
        operatoria: 'El visitante reserva turno web o se anuncia en el tótem por documento o QR; la plataforma organiza prioridades por sector, llama en pantallas y registra tiempos de atención para gestión operativa.',
        benefits: [
          'Ordena el flujo de personas y evita aglomeraciones en salas de espera.',
          'Integración de turnos web previos con anuncio rápido en tótem presencial.',
          'Métricas de tiempos de espera, productividad por puesto y demanda horaria.',
          'Escalable a redes multisede con gestión centralizada.'
        ],
        strategicValue: 'Mejorar la experiencia de espera y optimizar el rendimiento de los puestos de atención mediante gestión inteligente de filas.'
      },
      {
        slug: 'sistema-clinicas',
        title: 'Sistema de Clínicas',
        tag: 'Gestión hospitalaria SIFAP',
        heroModel: 'industrial_tablet',
        image: './assets/equipment/omega/omega-600.webp',
        scope: 'Redes de salud pública y privada, centros de atención de primer, segundo y tercer nivel y sanatorios.',
        summary: 'Registración integral centrada en el paciente para coordinar historias clínicas, turnos y derivaciones entre centros.',
        operatoria: 'Centraliza la identificación del paciente, admisión, historia clínica compartida e indicadores asistenciales entre efectores conectados, reduciendo duplicación administrativa.',
        benefits: [
          'Registración integral centrada en el paciente en red de centros de salud.',
          'Articulación fluida entre atención de primer, segundo y tercer nivel.',
          'Compatible con tótems de autogestión hospitalaria y lectura biométrica.',
          'Trazabilidad administrativa y reportes consolidados en tiempo real.'
        ],
        strategicValue: 'Digitalizar e integrar la gestión clínica entre centros de atención para agilizar el cuidado del paciente y la toma de decisiones.'
      },
      {
        slug: 'logistica-inteligente',
        title: 'Logística Inteligente',
        tag: 'Operación aérea Ω-LIA',
        heroModel: 'satellite_dish',
        image: './assets/equipment/omega/omega-5000m.webp',
        scope: 'Redes sanitarias, laboratorios, zonas remotas y logística crítica de insumos de alta prioridad.',
        summary: 'Operación logística con aeronaves autónomas de última generación y software de control y seguimiento en la nube.',
        operatoria: 'Planifica rutas aéreas seguras punto a punto, despacha carga crítica con trazabilidad satelital en la nube y confirma recepción controlada en destino.',
        benefits: [
          'Conexión rápida con zonas remotas o de difícil acceso terrestre.',
          'Control de vuelo, telemetría y trazabilidad completa en plataforma cloud.',
          'Reducción drástica de tiempos de entrega para insumos sanitarios críticos.',
          'Integración con redes de recepción segura y seguimiento en tiempo real.'
        ],
        strategicValue: 'Acortar distancias en logística sanitaria y crítica combinando aeronaves autónomas con control centralizado en la nube.'
      },
      {
        slug: 'linea-salud-accesos',
        title: 'Línea Salud y Bioseguridad',
        tag: 'Accesos biométricos, sensores térmicos y sanitización',
        heroModel: 'omega_health_booth',
        image: './assets/equipment/omega/omega-500.webp',
        scope: 'Hospitales, clínicas, plantas industriales, aeropuertos, edificios corporativos y accesos de alto tránsito.',
        summary: 'Equipamiento integral de control sanitario: Arco Multifunción, Terminal de Acceso facial, Cámara Térmica 1080p, Termómetro Infrarrojo y Desinfección con Ozono.',
        operatoria: 'Integra control de acceso por reconocimiento facial (hasta 50.000 rostros) con medición térmica sin contacto en arcos, terminales o cámaras 1080p multiterminales, complementado con termómetros infrarrojos de precisión alemana y servicio corporativo de desinfección con ozono.',
        benefits: [
          'Terminal de Acceso con reconocimiento facial, registro de hasta 50.000 rostros y monitoreo remoto.',
          'Arco Multifunción con sensor térmico por proximidad, alarma lumínica y dispenser electrónico.',
          'Cámara Térmica 1080p multiterminal y Termómetro Infrarrojo de alta precisión con memoria de 10 lecturas.',
          'Servicio corporativo de Desinfección con Ozono para entornos laborales seguros.'
        ],
        strategicValue: 'Centralizar la provisión, integración y soporte técnico nacional de todo el equipamiento de control sanitario y bioseguridad.'
      }
    ];

    const OMEGA_PRODUCTS = [
      {
        slug: 'omega-1000',
        title: 'Omega 1000',
        category: 'Terminales de autogestión',
        filterKey: 'autogestion',
        thesis: 'Terminal de pie para atención',
        summary: 'Gabinete con pantalla táctil, lectores y superficie para gráfica institucional.',
        image: './assets/equipment/omega/omega-1000.webp',
        imageAlt: 'Terminal de pie Omega 1000 con pantalla táctil y frente de dos tonos',
        installFormat: 'Formato de pie',
        uses: 'Puntos de autogestión, recepción y atención al público',
        configNote: 'La ficha describe periféricos de atención. Consultá las opciones vigentes para tu operación.',
        heroModel: 'omega_kiosk',
        specs: ['Pantalla táctil 19″', 'Dimensiones 156 × 56 × 50 cm', 'Impresora térmica 80 mm']
      },
      {
        slug: 'omega-1800',
        title: 'Omega 1800',
        category: 'Terminales de autogestión',
        filterKey: 'autogestion',
        thesis: 'Terminal de atención e impresión de tickets',
        summary: 'Formato de autoservicio con pantalla táctil y lectores de tarjetas y códigos.',
        image: './assets/equipment/omega/omega-1800.webp',
        imageAlt: 'Terminal de pie Omega 1800 con pantalla y lector al frente',
        installFormat: 'Formato de pie',
        uses: 'Puntos de atención, comercio y gastronomía',
        configNote: 'Consultá la adecuación al flujo de pedidos, atención o cobro de tu operación.',
        heroModel: 'thermal_printer',
        specs: ['Pantalla táctil 15″ o 19″', 'Impresora térmica 60/80 mm', 'Lectura de tarjeta y códigos 1D/2D']
      },
      {
        slug: 'omega-3600',
        title: 'Omega 3600',
        category: 'Cobro y recaudación',
        filterKey: 'efectivo',
        thesis: 'Recaudación con resguardo de valores',
        summary: 'Terminal para recibir billetes y cheques en un gabinete con acceso de servicio.',
        image: './assets/equipment/omega/omega-3600.webp',
        imageAlt: 'Terminal Omega 3600 con pantalla alta y ranuras de recepción al frente',
        installFormat: 'Gabinete protegido',
        uses: 'Banca, servicios y recaudación intensiva',
        configNote: 'La ficha contempla periféricos con retención previa de billetes y cheques.',
        heroModel: 'cash_vault',
        specs: ['Pantalla táctil 15″', 'Aceptador de billetes y escáner de cheques', 'Caja de seguridad integrada']
      },
      {
        slug: 'omega-42',
        title: 'Omega 42',
        category: 'Terminales de autogestión',
        filterKey: 'autogestion',
        thesis: 'Atención con entrega de credenciales',
        summary: 'Terminal vertical de pantalla amplia con periféricos de captura, impresión y dispensación.',
        image: './assets/equipment/omega/omega-42.webp',
        imageAlt: 'Terminal vertical Omega 42 con pantalla vertical y columna lateral',
        installFormat: 'Formato vertical',
        uses: 'Puntos de atención y entrega de credenciales',
        configNote: 'Confirmá con POWER el soporte físico a entregar y los periféricos apropiados.',
        heroModel: 'omega_dispenser',
        specs: ['Pantalla táctil 47″ según ficha', 'Dispensador de credenciales y billetero', 'Escáner 2D y cámara web']
      },
      {
        slug: 'omega-47',
        title: 'Omega 47',
        category: 'Identificación y atención',
        filterKey: 'identificacion',
        thesis: 'Puesto compacto con lectores e impresión',
        summary: 'Equipo de sobremesa con captura de credenciales y emisión de comprobantes.',
        image: './assets/equipment/omega/omega-47.webp',
        imageAlt: 'Terminal de sobremesa Omega 47 con pantalla táctil inclinada',
        installFormat: 'Sobremesa / Countertop',
        uses: 'Mostradores y verificación de credenciales',
        configNote: 'La ficha especifica lectores de tarjetas y proximidad. Consultá la combinación requerida.',
        heroModel: 'pos_terminal',
        specs: ['Pantalla táctil 19″', 'Dimensiones 45 × 50 × 30 cm', 'Impresora térmica 80 mm']
      },
      {
        slug: 'omega-50',
        title: 'Omega 50 (3 en 1)',
        category: 'Identificación y atención',
        filterKey: 'identificacion',
        thesis: 'Identificación en formato compacto',
        summary: 'Formato 3 en 1 con periféricos de lectura, captura biométrica e impresión.',
        image: './assets/equipment/omega/omega-50.webp',
        imageAlt: 'Terminal Omega 50 con pantalla inclinada y pedestal',
        installFormat: 'Pedestal compacto',
        uses: 'Mostradores y puestos de identificación',
        configNote: 'Confirmá los medios de lectura requeridos para tu operación.',
        heroModel: 'emv_card',
        specs: ['Pantalla táctil 10″', 'Escáner 2D y lector de banda magnética', 'Sensor biométrico y cámara web']
      },
      {
        slug: 'omega-500',
        title: 'Omega 500',
        category: 'Identificación y atención',
        filterKey: 'identificacion',
        thesis: 'Terminal de atención con lectura de credenciales',
        summary: 'Terminal de perfil compacto con pantalla táctil, lectores y módulo de impresión.',
        image: './assets/equipment/omega/omega-500.webp',
        imageAlt: 'Terminal Omega 500 con pantalla táctil y frente curvo de aluminio',
        installFormat: 'Montaje mural / compacto',
        uses: 'Puntos de atención e identificación',
        configNote: 'La selección de periféricos y montaje depende del flujo de atención.',
        heroModel: 'barcode_scanner',
        specs: ['Pantalla táctil 19″', 'Escáner 2D, banda magnética y chip', 'Sensor biométrico multiespectral']
      },
      {
        slug: 'omega-600',
        title: 'Omega 600',
        category: 'Terminales de autogestión',
        filterKey: 'autogestion',
        thesis: 'Recepción e impresión de documentos',
        summary: 'Terminal con impresión A4 y buzón para recepción de documentos o sobres.',
        image: './assets/equipment/omega/omega-600.webp',
        imageAlt: 'Gabinete Omega 600 con pantalla inclinada y módulos de recepción documental',
        installFormat: 'Gabinete documental',
        uses: 'Trámites municipales, administrativos y atención documental',
        configNote: 'La ficha también enumera periféricos para billetes y cheques. Consultá vigencia y configuración.',
        heroModel: 'thermal_printer',
        specs: ['Pantalla táctil 15″', 'Impresora A4 y buzón de documentos', 'Lectura de tarjeta y códigos 1D/2D']
      },
      {
        slug: 'omega-5000',
        title: 'Omega 5000',
        category: 'Cobro y recaudación',
        filterKey: 'efectivo',
        thesis: 'Recepción de billetes y cheques',
        summary: 'Gabinete de alta robustez con acceso frontal y trasero para operaciones de recaudación.',
        image: './assets/equipment/omega/omega-5000.webp',
        imageAlt: 'Gabinete oscuro Omega 5000 con vista frontal y lateral',
        installFormat: 'Gabinete recaudador',
        uses: 'Sucursales bancarias y puntos de recaudación',
        configNote: 'La ficha enumera módulos de retención previa y caja de seguridad.',
        heroModel: 'cash_vault',
        specs: ['Pantalla táctil 15″ o 19″', 'Aceptador de billetes y escáner de cheques', 'Acceso de servicio frontal y trasero']
      },
      {
        slug: 'omega-5000m',
        title: 'Omega 5000M',
        category: 'Cobro y recaudación',
        filterKey: 'efectivo',
        thesis: 'Recepción de efectivo a granel',
        summary: 'Valida y cuenta billetes en fajo para depósitos corporativos de alto volumen.',
        image: './assets/equipment/omega/omega-5000m.webp',
        imageAlt: 'Terminal Omega 5000M de depósito masivo de efectivo',
        installFormat: 'Gabinete high-volume',
        uses: 'Bancos, recaudadoras y transporte de valores',
        configNote: 'Operación autónoma o conexión directa con sistemas centrales.',
        heroModel: 'omega_box',
        specs: ['Ingreso por fajo hasta 500 billetes', 'Lectura 720 billetes/min', 'Capacidad hasta 30.000 billetes']
      },
      {
        slug: 'omega-5000d',
        title: 'Omega 5000D',
        category: 'Cajeros y ATM',
        filterKey: 'cajeros',
        thesis: 'Depósito de efectivo, cheques y dispensación',
        summary: 'Cajero en gabinete metálico con pintura termoplástica para depósito de efectivo y cheques, dispensación de billetes, divisas y tarjetas.',
        image: './assets/equipment/omega/omega-5000d.webp',
        imageAlt: 'Cajero Omega 5000D en gabinete metálico con teclado EPP, dispensador de efectivo y tarjetas',
        installFormat: 'Cajero / Depósito bancario',
        uses: 'Bancos, casas de cambio y sucursales de alta operatoria',
        configNote: 'Puerta de acceso frontal y trasera con cerradura de seguridad, monitor touch 15″ o 19″ y soporte nacional POWER.',
        heroModel: 'cash_vault',
        specs: ['Monitor touch / multi touch 15″ o 19″', 'Depósito efectivo/cheques y dispensación', 'Acceso frontal y trasero con cerradura de seguridad']
      },
      {
        slug: 'grg-h22',
        title: 'GRG H22',
        category: 'Cajeros y ATM',
        filterKey: 'cajeros',
        thesis: 'Cajero automático compacto serie H22N',
        summary: 'Cajero automático compacto GRGBanking serie H22N diseñado para operación intuitiva, alta disponibilidad y mantenimiento ágil.',
        image: './assets/equipment/cajeros/grg-h22.webp',
        imageAlt: 'Cajero automático compacto GRG H22 serie H22N',
        installFormat: 'ATM compacto',
        uses: 'Sucursales bancarias, lobbies y puntos de dispensación de efectivo',
        configNote: 'Equipamiento GRGBanking integrado y mantenido en toda Argentina con servicio técnico certificado ISO 9001 de POWER.',
        heroModel: 'cash_vault',
        specs: ['Serie compacta GRGBanking H22N', 'Dispensación de efectivo de alta confiabilidad', 'Servicio técnico nacional ISO 9001 POWER']
      },
      {
        slug: 'grg-h34',
        title: 'GRG H34',
        category: 'Cajeros y ATM',
        filterKey: 'cajeros',
        thesis: 'Cajero multifunción de alta capacidad',
        summary: 'Cajero automático multifunción GRGBanking serie H34N con alta capacidad de dispensación de billetes y aceptación de depósitos.',
        image: './assets/equipment/cajeros/grg-h34.webp',
        imageAlt: 'Cajero automático multifunción GRG H34 serie H34N',
        installFormat: 'ATM multifunción',
        uses: 'Entidades financieras y centros de alta transaccionalidad',
        configNote: 'Solución integral de dispensación y depósito GRGBanking con soporte técnico en campo de Jujuy a Ushuaia.',
        heroModel: 'cash_vault',
        specs: ['Serie multifunción GRGBanking H34N', 'Alta capacidad de dispensación y depósitos', 'Respaldo y repuestos en toda Argentina']
      },
      {
        slug: 'grg-video-teller',
        title: 'GRG Video Teller',
        category: 'Cajeros y ATM',
        filterKey: 'cajeros',
        thesis: 'Terminal bancaria asistida por video (VTM)',
        summary: 'Cajero VTM con videoconferencia en vivo y diseño modular que ofrece una experiencia bancaria completa en menor espacio físico.',
        image: './assets/equipment/cajeros/grg-video-teller.webp',
        imageAlt: 'Terminal bancaria modular GRG Video Teller VTM con videoconferencia',
        installFormat: 'Video Teller modular (VTM)',
        uses: 'Sucursales digitales, bancos y centros de atención remota asistida',
        configNote: 'Permite resolver operaciones complejas por videollamada con un asesor remoto manteniendo emisión y gestión física en sitio.',
        heroModel: 'omega_kiosk',
        specs: ['Atención bancaria asistida por video en vivo', 'Diseño modular compacto para sucursal digital', 'Integración y soporte nacional POWER']
      },
      {
        slug: 'cajero-express',
        title: 'Cajero Express',
        category: 'Cajeros y ATM',
        filterKey: 'cajeros',
        thesis: 'Cajero automático para comercios y empresas',
        summary: 'Incorpora retiro de efectivo y servicios bancarios dentro del local comercial, atrayendo clientes e incrementando transacciones.',
        image: './assets/equipment/cajeros/cajero-express.webp',
        imageAlt: 'Cajero Express instalado para comercios y puntos de venta',
        installFormat: 'ATM comercial',
        uses: 'Comercios, estaciones de servicio, supermercados, shoppings y empresas',
        configNote: 'Solución llave en mano con instalación, monitoreo y mantenimiento preventivo y correctivo en todo el país.',
        heroModel: 'cash_vault',
        specs: ['Formato pensado para comercios y retail', 'Dispensación de efectivo y servicios bancarios', 'Soporte y mantenimiento integral POWER']
      }
    ];

    const POWER_CLIENTS = [
      ['BBVA.webp', 'BBVA'],
      ['ypf.webp', 'YPF'],
      ['aerolineas.webp', 'Aerolíneas Argentinas'],
      ['anses.webp', 'ANSES'],
      ['movistar.webp', 'Movistar'],
      ['brinks.webp', "Brink's"],
      ['cencosud.webp', 'Cencosud'],
      ['allianz.webp', 'Allianz'],
      ['cemic.webp', 'CEMIC'],
      ['banelco.webp', 'Banelco'],
      ['bancoProvincia.webp', 'Banco Provincia'],
      ['bancoCiudad.webp', 'Banco Ciudad'],
      ['bancoPatagonia.webp', 'Banco Patagonia'],
      ['supervielle.webp', 'Supervielle'],
      ['itau.webp', 'Itaú'],
      ['telefonica.webp', 'Telefónica'],
      ['ternium.webp', 'Ternium'],
      ['siderca.webp', 'Siderca'],
      ['atos.webp', 'Atos'],
      ['bancoChaco.webp', 'Nuevo Banco del Chaco'],
      ['bancoChubut.webp', 'Banco del Chubut'],
      ['bancoCoinag.webp', 'Banco Coinag'],
      ['bancoColumbia.webp', 'Banco Columbia'],
      ['bancoCorrientes.webp', 'Banco de Corrientes'],
      ['bancoIndustrial.webp', 'Banco Industrial'],
      ['bancoPiano.webp', 'Banco Piano'],
      ['bancoTierraDelFuego.webp', 'Banco Tierra del Fuego'],
      ['codere.webp', 'Codere'],
      ['cordial.webp', 'Cordial'],
      ['fadel.webp', 'Fadel'],
      ['globalBlue.webp', 'Global Blue'],
      ['rapidoArgentino.webp', 'Rápido Argentino'],
      ['univPalermo.webp', 'Universidad de Palermo']
    ];

    const EDITORIAL_CASES = [
      {
        tag: 'Ilustración conceptual · Despliegue',
        title: 'Despliegue de terminales en redes de atención',
        desc: 'Relevamiento de sitios, piloto operativo, validación de periféricos y puesta en marcha escalonada sin interrumpir la atención.',
        image: './assets/projects/deployment.webp',
        alt: 'Ilustración conceptual de despliegue de terminales de autogestión en hall de atención'
      },
      {
        tag: 'Ilustración conceptual · Ingeniería',
        title: 'Arquitectura modular e integración interna',
        desc: 'Diseño mecánico y electrónico desacoplado con cableado estructurado y acceso frontal para servicio rápido en campo.',
        image: './assets/projects/engineering.webp',
        alt: 'Ilustración conceptual de vista explosionada de ingeniería e integración interna de kiosco'
      },
      {
        tag: 'Ilustración conceptual · Servicio técnico',
        title: 'Mantenimiento preventivo y soporte en sitio',
        desc: 'Intervención instrumental, reemplazo modular en primera visita y trazabilidad de SLA a nivel nacional.',
        image: './assets/projects/support.webp',
        alt: 'Ilustración conceptual de técnico realizando mantenimiento interno en terminal'
      }
    ];

    // Helper to build standard Omega Solution page grounded in Modernización v3.pdf
    function createSolutionPage(sol) {
      const flowSteps = [
        { num: '1', title: 'Identificación', desc: 'Presentación de documento, credencial, QR o biometría según normativa.' },
        { num: '2', title: 'Validación', desc: 'Consulta en tiempo real contra plataformas institucionales o bancarias.' },
        { num: '3', title: 'Ejecución', desc: 'Habilitación de paso, cobro, emisión física o registro asistencial.' },
        { num: '4', title: 'Auditoría', desc: 'Trazabilidad completa, monitoreo remoto y soporte técnico nacional.' }
      ];
      return {
        title: `${sol.title} — ${sol.tag} | POWER`,
        sections: [
          { id: 's0', label: sol.title, side: 'right', model: sol.heroModel, contextLabel: sol.tag, heading: sol.title, lead: sol.summary, quoteCta: { label: `Cotizar ${sol.title}`, area: 'Soluciones Ω', item: sol.title }, secondaryCta: { label: `Ver las ${OMEGA_SOLUTIONS.length} soluciones`, route: 'soluciones' } },
          { id: 'desafio', label: 'Ámbito', side: 'left', model: 'open_cabinet', heading: 'Ámbito de aplicación y alcance operativo', lead: sol.scope },
          { id: 'funciona', label: 'Operatoria', side: 'right', model: 'emv_card', heading: 'Cómo opera la plataforma en campo', lead: sol.operatoria, flowSteps },
          { id: 'beneficios', label: 'Beneficios', side: 'left', model: 'pcb_motherboard', heading: 'Principales beneficios para la operación', lead: sol.strategicValue, bullets: sol.benefits },
          { id: 'cobertura', label: 'Respaldo', side: 'center', model: 'argentina_network', heading: 'Cobertura técnica certificada ISO 9001 en toda Argentina', lead: 'Implementación llave en mano, integración con sistemas existentes y soporte nacional gestionado mediante Help Desk TITANIUM.', showCities: true },
          { id: 'equipamiento', label: 'Hardware', side: 'left', model: 'omega_lineup', heading: 'Hardware industrial compatible con la línea Omega', lead: 'Escala desde un piloto de validación hasta redes territoriales completas con repuestos y mantenimiento unificado.', cta: { label: 'Explorar Equipos Omega', route: 'equipos' } },
          { id: 'cta', label: 'Consulta', side: 'center', model: 'signal_envelope', heading: `Evaluá ${sol.title} para tu organización`, lead: 'Antes de cada despliegue analizamos factibilidad, integración con sistemas actuales, normativa y métricas de piloto.', quoteCta: { label: 'Hablar con ingeniería', area: 'Soluciones Ω', item: sol.title } }
        ]
      };
    }

    // Helper to build standard 4-section Omega Product page with frameless cosmic photo-to-particle hero + interactive subsystem callouts
    function createProductPage(prod) {
      const specCallouts = [
        { tab: 'Interfaz', val: prod.specs[0] || prod.thesis, sub: `Configuración estándar en ${prod.title} para operación continua en punto de atención.` },
        { tab: 'Arquitectura', val: prod.specs[1] || prod.installFormat, sub: prod.configNote },
        { tab: 'Periféricos', val: prod.specs[2] || prod.category, sub: `Integración modular orientada a ${prod.uses.toLowerCase()}.` },
        { tab: 'Despliegue', val: prod.installFormat, sub: 'Fabricación, puesta en marcha y mantenimiento ISO 9001 con Help Desk TITANIUM en toda Argentina.' }
      ];
      return {
        title: `${prod.title} — Equipos POWER | Argentina`,
        sections: [
          {
            id: 's0',
            label: prod.title,
            side: 'right',
            model: `photo:${prod.slug}`,
            photoSlug: prod.slug,
            contextLabel: `${prod.category} — ${prod.installFormat}`,
            heading: prod.title,
            lead: `${prod.thesis}. ${prod.summary}`,
            specCallouts,
            quoteCta: { label: `Cotizar ${prod.title}`, area: 'Equipos Omega y Cajeros', item: prod.title },
            secondaryCta: { label: 'Volver a Equipos', route: 'equipos' },
            lightboxSlug: prod.slug
          },
          { id: 'caracteristicas', label: 'Arquitectura', side: 'left', model: 'pcb_motherboard', heading: 'Electrónica e ingeniería orientada al servicio', lead: `${prod.configNote} Cableado estructurado, componentes industriales y módulos reemplazables en campo.` },
          { id: 'configuracion', label: 'Aplicación', side: 'right', model: 'thermal_printer', heading: prod.uses, lead: 'Admite lectores EMV/NFC, escáneres 2D, impresoras térmicas o A4, biometría y módulos de efectivo según el flujo operativo.' },
          { id: 'documentacion', label: 'Ficha técnica', side: 'center', model: 'blueprint_board', dimScene: true, heading: 'Planos, especificaciones y soporte de integración', lead: 'La ficha corresponde a la línea publicada por POWER. Consultanos por la configuración vigente, planos mecánicos y disponibilidad.', quoteCta: { label: `Solicitar ficha de ${prod.title}`, area: 'Equipos Omega y Cajeros', item: prod.title }, relatedProducts: prod.slug }
        ]
      };
    }

    const HOME_ROSTER_CLIENTS = [
      { name: 'ANSES', sector: 'Sector público', outline: true },
      { name: 'BBVA', sector: 'Banca', outline: false },
      { name: 'Movistar', sector: 'Telecomunicaciones', outline: true },
      { name: 'Allianz', sector: 'Seguros', outline: false },
      { name: 'CEMIC', sector: 'Salud', outline: true },
      { name: "Brink's", sector: 'Logística', outline: false },
      { name: 'Cencosud', sector: 'Comercio', outline: false },
      { name: 'Aerolíneas', sector: 'Transporte', outline: true },
      { name: 'YPF', sector: 'Energía', outline: false }
    ];

    const HOME_FEATURED_OMEGA = ['omega-1000', 'omega-3600', 'omega-47', 'omega-5000m', 'omega-42'];

    const MAIN_PAGES = {
      // 1) HOME — Pure editorial presentation, clean routing, and 100% continuous particle transitions (3D CAD <-> Text <-> Real Photos)
      home: {
        title: 'POWER — Tecnología en acción',
        sections: [
          {
            id: 's0', label: 'Inicio', side: 'right', model: 'power_engine',
            heading: 'POWER en acción.',
            lead: 'Fabricamos terminales de autogestión Línea Omega, integramos sistemas de pago y brindamos servicio técnico multimarca en toda Argentina.',
            cta: { label: 'Ver equipos Omega', route: 'equipos' },
            secondaryLink: { label: 'Explorar soluciones Ω', route: 'soluciones' }
          },
          {
            id: 'fortalezas', label: 'Capacidades', side: 'right', model: 'server_rack',
            heading: 'Tres capacidades. Una sola compañía.',
            lead: 'Resolvemos el ciclo operativo completo: diseño e ingeniería propios, equipamiento transaccional y mantenimiento multimarca en todo el país.',
            strengths: [
              { title: 'Servicio técnico multimarca', desc: 'Instalación, reparación y mantenimiento preventivo ISO 9001 para equipos de distintos fabricantes y redes distribuidas.', route: 'servicio-tecnico' },
              { title: 'Ingeniería y fabricación propia', desc: 'Diseñamos y fabricamos equipos a medida, adaptamos hardware e integramos electrónica y software en planta propia.', route: 'ingenieria-fabricacion' },
              { title: 'Soluciones y Línea Omega', desc: 'Plataformas llave en mano de autogestión, recaudación, identificación y atención conectada para bancos, salud y Estado.', route: 'soluciones' }
            ]
          },
          {
            id: 'clientes', label: 'Clientes', side: 'center', model: 'text:CLIENTES|QUE|CONFÍAN.', textStage: true,
            heading: 'Clientes que confían.',
            lead: 'Organizaciones de banca, salud, energía, transporte y sector público operan en toda Argentina con respaldo técnico de POWER.',
            clientRoster: HOME_ROSTER_CLIENTS,
            secondaryLink: { label: 'Conocer nuestra trayectoria', route: 'nosotros' }
          },
          {
            id: 'servicio', label: 'Servicio técnico', side: 'left', model: 'diagnostic_meter',
            heading: 'Servicio técnico multimarca.',
            lead: 'Instalamos, reparamos y mantenemos equipamiento tecnológico de múltiples fabricantes en toda Argentina con trazabilidad mediante Help Desk TITANIUM.',
            facts: [
              { value: '26 años', label: 'Trayectoria en Argentina' },
              { value: 'ISO 9001', label: 'Procesos certificados' },
              { value: 'Federal', label: 'Jujuy a Ushuaia' }
            ],
            cta: { label: 'Solicitar servicio técnico', route: 'contacto' },
            secondaryLink: { label: 'Conocer servicio técnico', route: 'servicio-tecnico' }
          },
          {
            id: 'ingenieria', label: 'Ingeniería', side: 'right', model: 'robot_arm',
            heading: 'Diseño y fabricación propios.',
            lead: 'Desarrollamos equipos para operaciones reales. Partimos de un diseño nuevo o adaptamos el hardware que ya utilizás.',
            storyList: [
              'Diseño industrial, CAD 3D y electrónica embebida',
              'Fabricación metalmecánica e integración de periféricos',
              'Modernización de parques y equipos existentes'
            ],
            cta: { label: 'Consultar un desarrollo', route: 'contacto' },
            secondaryLink: { label: 'Conocer ingeniería', route: 'ingenieria-fabricacion' }
          },
          {
            id: 'transaccional', label: 'Pagos', side: 'left', model: 'pos_terminal',
            heading: 'Pagos, efectivo y autogestión.',
            lead: 'Combinamos terminales, medios de pago EMV/NFC, validación de efectivo y software para simplificar operaciones presenciales.',
            inlineMeta: ['Terminales', 'Medios de pago', 'Efectivo', 'Integración'],
            cta: { label: 'Explorar soluciones Ω', route: 'soluciones' },
            secondaryLink: { label: 'Ver soluciones transaccionales', route: 'soluciones-transaccionales' }
          },
          {
            id: 'equipos', label: 'Equipos Omega', side: 'right', model: 'photo:omega-1000', photoSlug: 'omega-1000',
            heading: 'Línea Omega',
            lead: 'Terminales de autogestión, identificación y recaudación diseñadas para operación intensiva.',
            homePhotoShowcase: HOME_FEATURED_OMEGA
          },
          {
            id: 'proyectos', label: 'Proyectos', side: 'left', model: 'omega_box',
            heading: 'De la necesidad a la implementación.',
            lead: 'Relevamos la operación, validamos piloto en laboratorio, fabricamos los equipos y acompañamos la puesta en marcha nacional.',
            cta: { label: 'Contanos tu proyecto', route: 'contacto' },
            secondaryLink: { label: 'Cómo abordamos cada proyecto', route: 'proyectos' }
          },
          {
            id: 's5', label: 'Contacto', side: 'center', model: 'argentina_network',
            heading: 'Contanos qué necesitás.',
            lead: 'Atención directa con ingeniería, servicio técnico y cuentas corporativas desde Buenos Aires hacia todo el país.',
            cta: { label: 'Ir al formulario', route: 'contacto' },
            showOffices: true
          }
        ]
      },

      // 3) SERVICIO TÉCNICO
      'servicio-tecnico': {
        title: 'Servicio Técnico Nacional ISO 9001 | POWER',
        sections: [
          { id: 's0', label: 'Servicio', side: 'right', model: 'diagnostic_meter', heading: 'Servicio técnico multimarca.', lead: 'Instalamos, reparamos y mantenemos infraestructura crítica con diagnóstico instrumental, laboratorios propios y gestión mediante Help Desk TITANIUM.', cta: { label: 'Consultar por mi equipo', route: 'contacto' } },
          { id: 's1', label: 'Operación', side: 'left', model: 'open_cabinet', heading: 'Preventivo, correctivo y laboratorio.', lead: 'Intervenimos cajeros, terminales transaccionales, equipos Omega y equipamiento electromecánico de distintos fabricantes con protocolos estandarizados.' },
          { id: 's2', label: 'Cobertura', side: 'center', model: 'argentina_network', heading: 'Cobertura técnica de Jujuy a Ushuaia.', lead: 'Nodos operativos y rutas técnicas activas desde el norte argentino hasta Buenos Aires, Córdoba, Mendoza, Bariloche y Tierra del Fuego.', showCities: true },
          {
            id: 's3', label: 'Campo', side: 'right', model: 'toolkit_case',
            heading: 'Soporte en campo preparado para resolver en primera visita.',
            lead: 'Registro en Help Desk TITANIUM, diagnóstico remoto, despacho con repuesto verificado y cierre auditado en sitio.',
            storyList: [
              'Trazabilidad completa de incidentes y SLA en Help Desk TITANIUM',
              'Despacho técnico con instrumental calibrado y repuestos verificados',
              'Reemplazo modular en primera visita y cierre auditado en sitio'
            ]
          },
          { id: 's4', label: 'Telemetría', side: 'left', model: 'industrial_tablet', heading: 'Monitoreo preventivo y stock de respaldo.', lead: 'Seguimiento proactivo de incidentes, refurbishing en laboratorio y contratos de mantenimiento adaptados a cada parque.' },
          { id: 's5', label: 'Contacto', side: 'center', model: 'satellite_dish', heading: 'Activá el respaldo técnico de POWER.', lead: 'Dimensionamos el esquema de mantenimiento según tu parque de equipos, distribución geográfica y criticidad operativa.', cta: { label: 'Solicitar soporte', route: 'contacto' }, showOffices: true }
        ]
      },

      // 4) INGENIERÍA Y FABRICACIÓN
      'ingenieria-fabricacion': {
        title: 'Ingeniería y Fabricación Propia | POWER',
        sections: [
          { id: 's0', label: 'Ingeniería', side: 'right', model: 'robot_arm', heading: 'De una necesidad a una solución real.', lead: 'Unimos ingeniería mecánica, electrónica embebida y producción metalmecánica en nuestra planta de Buenos Aires.', cta: { label: 'Conversar sobre un desarrollo', route: 'contacto' } },
          { id: 's1', label: 'Mecánica', side: 'left', model: 'exploded_gearbox', heading: 'Precisión en cada conjunto y mecanismo.', lead: 'Modelado CAD 3D, análisis térmico y estructural, diseño de gabinetes de seguridad y ergonomía para uso público intensivo.' },
          {
            id: 's2', label: 'Manufactura', side: 'right', model: 'cnc_spindle',
            heading: 'Mecanizado industrial y ensamble seriado.',
            lead: 'Controlamos tolerancias, terminaciones y calidad directamente en nuestra planta productiva.',
            storyList: [
              'Mecanizado CNC y metalmecánica con tolerancias industriales',
              'Arquitectura modular con cableado estructurado y acceso frontal',
              'Ensamble seriado y pruebas funcionales antes del despacho'
            ]
          },
          { id: 's3', label: 'Electrónica', side: 'left', model: 'pcb_motherboard', heading: 'Placas, controladores e interfaces durables.', lead: 'Diseño de hardware, cableado estructurado, integración de periféricos transaccionales y pantallas de alto brillo.' },
          { id: 's4', label: 'Brief', side: 'right', model: 'blueprint_board', heading: 'Especificación clara desde el día uno.', lead: 'Definimos entorno de uso, volumen de producción, certificaciones requeridas y mantenibilidad en campo.' },
          { id: 's5', label: 'Contacto', side: 'center', model: 'signal_envelope', heading: 'Traé tu requerimiento de ingeniería.', lead: 'Evaluamos factibilidad técnica y te devolvemos una hoja de ruta concreta.', cta: { label: 'Enviar brief técnico', route: 'contacto' }, showOffices: true }
        ]
      },

      // 5) SOLUCIONES TRANSACCIONALES
      'soluciones-transaccionales': {
        title: 'Soluciones Transaccionales y Efectivo | POWER',
        sections: [
          { id: 's0', label: 'Terminal POS', side: 'right', model: 'pos_terminal', heading: 'Cada transacción, más simple.', lead: 'Terminales transaccionales, cajeros automáticos, validación de billetes y kioscos autónomos diseñados para operación continua.', cta: { label: 'Explorar una solución', route: 'contacto' }, secondaryAction: { label: 'Probar impulso NFC' } },
          { id: 's1', label: 'Tarjeta EMV', side: 'left', model: 'emv_card', heading: 'Chip EMV, Contactless NFC y QR.', lead: 'Integración directa con redes de tarjetas, billeteras digitales y sistemas de facturación en el punto de cobro.' },
          { id: 's2', label: 'Autogestión', side: 'right', model: 'omega_kiosk', heading: 'Kioscos que amplían tu atención.', lead: 'Experiencias guiadas paso a paso para cobro de servicios, depósitos, turnos y emisión de comprobantes.' },
          { id: 's3', label: 'Impresión', side: 'left', model: 'thermal_printer', heading: 'Emisión instantánea de comprobantes.', lead: 'Impresoras térmicas de 80 mm e impresoras A4 preparadas para jornadas de miles de operaciones.' },
          { id: 's4', label: 'Periféricos', side: 'right', model: 'barcode_scanner', heading: 'Escáneres 2D, biometría y puestos integrados.', lead: 'Armamos el puesto transaccional exacto con periféricos homogéneos y soporte técnico unificado.', secondaryLink: { label: 'Explorar Equipos Omega', route: 'equipos' } },
          { id: 's5', label: 'Contacto', side: 'center', model: 'signal_envelope', heading: 'Escalá tu red transaccional con POWER.', lead: 'Te asesoramos en hardware, integración y despliegue nacional.', cta: { label: 'Solicitar propuesta', route: 'contacto' }, showOffices: true }
        ]
      },

      // 6) EQUIPOS
      equipos: {
        title: 'Catálogo de Equipos — Línea Omega y Cajeros | POWER',
        sections: [
          { id: 's0', label: 'Catálogo', side: 'right', model: 'omega_lineup', heading: 'Equipos diseñados para durar en campo.', lead: 'Línea Omega de autogestión, recaudación e identificación junto a nuestra familia de cajeros automáticos GRG y Cajero Express.', secondaryLink: { label: 'Ver portafolio de soluciones', route: 'soluciones' } },
          { id: 's1', label: '15 Modelos', side: 'center', model: 'photo:omega-1000', photoSlug: 'omega-1000', heading: 'Línea Omega y Cajeros', lead: 'Seleccioná un modelo para inspeccionar su formato y especificaciones.', equiposStage: true },
          { id: 's2', label: 'Periféricos', side: 'left', model: 'barcode_scanner', heading: 'Chasis base más periféricos industriales.', lead: 'Combiná escáneres 2D, lectores biométricos, validadores de billetes, escáneres de cheques y módulos EMV/NFC.' },
          { id: 's3', label: 'Impresión', side: 'right', model: 'thermal_printer', heading: 'Componentes para miles de ciclos diarios.', lead: 'Evaluamos tránsito diario, espacio físico, manejo de efectivo y tipo de documento a emitir.' },
          { id: 's5', label: 'Contacto', side: 'center', model: 'signal_envelope', heading: 'Pedí una recomendación técnica.', lead: 'Recibí comparativa de modelos vigentes y propuesta llave en mano.', cta: { label: 'Consultar equipos', route: 'contacto' }, showOffices: true }
        ]
      },

      // 7) INDUSTRIAS
      industrias: {
        title: 'Industrias | POWER',
        sections: [
          { id: 's0', label: 'Industrias', side: 'right', model: 'server_rack', heading: 'Infraestructura adaptada a cada sector.', lead: 'Adecuamos hardware, integración de software y soporte de campo a las exigencias regulatorias de cada industria.' },
          { id: 's1', label: 'Salud', side: 'left', model: 'omega_health_booth', heading: 'Hospitales y cabinas de salud.', lead: 'Admisión biométrica de pacientes con Ω Nosocomios y medición de parámetros vitales con Ω-1000.' },
          { id: 's2', label: 'Fronteras', side: 'right', model: 'biometric_scanner', heading: 'Control migratorio y seguridad física.', lead: 'Lectura ICAO, reconocimiento facial, validación de boarding pass y control de acceso con visión artificial.' },
          { id: 's3', label: 'Logística', side: 'left', model: 'omega_box', heading: 'Lockers inteligentes 24/7.', lead: 'Redes de casilleros Ω-BOX para documentación oficial, insumos, paquetería y comercio electrónico.' },
          { id: 's4', label: 'Banca', side: 'right', model: 'cash_vault', heading: 'Banca, recaudación y tarjetas.', lead: 'Terminales blindados de efectivo Omega 3600 / 5000M, dispensación inmediata Ω Dispenser y soporte ISO 9001.' },
          { id: 's5', label: 'Contacto', side: 'center', model: 'satellite_dish', heading: 'Hablemos de tu industria.', lead: 'Compartinos el contexto de tu operación para evaluar la configuración adecuada.', cta: { label: 'Contactar especialista', route: 'contacto' }, showOffices: true }
        ]
      },

      // 8) PROYECTOS
      proyectos: {
        title: 'Proyectos Llave en Mano | POWER',
        sections: [
          { id: 's0', label: 'Proyectos', side: 'right', model: 'toolkit_case', heading: 'Del requerimiento al despliegue nacional.', lead: 'Ejecutamos proyectos integrales con control de ingeniería, fabricación, logística y puesta en marcha.' },
          { id: 's1', label: 'Método', side: 'left', model: 'blueprint_board', heading: 'Planificación técnica verificable.', lead: 'Relevamiento de sitios, alcance cerrado, validación de integración y cronograma por etapas.' },
          { id: 's2', label: 'Piloto', side: 'right', model: 'oscilloscope_bench', heading: 'Validación en laboratorio antes de escalar.', lead: 'Pruebas de periféricos, conectividad con sistemas existentes y estrés operativo antes del despliegue masivo.' },
          { id: 's3', label: 'Producción', side: 'left', model: 'robot_arm', heading: 'Capacidad fabril para series y grandes redes.', lead: 'Control directo de calidad, tiempos de entrega y disponibilidad de repuestos.' },
          { id: 's4', label: 'Despliegue', side: 'center', model: 'argentina_network', heading: 'Instalación en todo el país.', lead: 'Logística dedicada y técnicos propios hasta dejar cada sitio operando.', showCities: true },
          {
            id: 'casos', label: 'Enfoque', side: 'right', model: 'project_crate',
            heading: 'Del diseño al despliegue en campo.',
            lead: 'Cada implementación combina ingeniería propia, logística dedicada y soporte técnico continuo sin interrumpir la atención.',
            storyList: [
              'Despliegue de terminales en redes de atención con piloto operativo previo',
              'Arquitectura modular e integración interna para servicio rápido en campo',
              'Mantenimiento preventivo, correctivo y trazabilidad de SLA a nivel nacional'
            ]
          },
          { id: 's5', label: 'Contacto', side: 'center', model: 'signal_envelope', heading: 'Armemos el plan de tu proyecto.', lead: 'Coordiná una sesión técnica con nuestro equipo de proyecto.', cta: { label: 'Presentar proyecto', route: 'contacto' }, showOffices: true }
        ]
      },

      // 9) NOSOTROS
      nosotros: {
        title: 'Nosotros — 26 Años de POWER | Argentina',
        sections: [
          { id: 's0', label: '26 Años', side: 'right', model: 'timeline_totem', heading: '26 años construyendo tecnología que responde.', lead: 'Más de dos décadas en ingeniería, fabricación de terminales de autoservicio, soluciones transaccionales y soporte técnico nacional.' },
          { id: 's1', label: 'Núcleo', side: 'left', model: 'power_engine', heading: 'Ingeniería, planta y servicio bajo un mismo techo.', lead: 'Equipo multidisciplinario, planta productiva en Buenos Aires y red técnica certificada ISO 9001 en todo el país.' },
          { id: 's2', label: 'Laboratorio', side: 'right', model: 'oscilloscope_bench', heading: 'Rigor técnico y continuidad operativa.', lead: 'Acompañamos cada despliegue con mantenimiento preventivo, trazabilidad en TITANIUM y soporte en campo.' },
          { id: 's3', label: 'Clientes', side: 'center', model: 'plates_wall', dimScene: true, heading: 'Organizaciones que confían en POWER.', lead: 'Colaboramos con entidades financieras, organismos públicos y empresas líderes de toda Argentina.', clientWall: true },
          { id: 's4', label: 'Cobertura', side: 'center', model: 'argentina_network', heading: 'Operación activa en toda Argentina.', lead: 'Acompañamos el crecimiento de cada cliente en todo el territorio nacional.', showCities: true },
          { id: 's5', label: 'Contacto', side: 'center', model: 'signal_envelope', heading: 'Conocé nuestra planta y equipo.', lead: 'Te invitamos a conversar sobre tu próximo desafío tecnológico.', cta: { label: 'Contactar a POWER', route: 'contacto' }, showOffices: true }
        ]
      },

      // 10) CONTACTO
      contacto: {
        title: 'Contacto | POWER Argentina',
        sections: [
          {
            id: 's0',
            label: 'Contacto',
            side: 'right',
            model: 'support_headset',
            heading: 'Iniciá una conversación técnica con POWER.',
            accentWord: 'técnica',
            lead: 'Atención directa con el equipo correspondiente: Servicio Técnico ISO 9001, Ingeniería, Equipos Omega, Cajeros o Soluciones Ω.',
            contactChannels: true,
            scrollCta: { label: 'Escribir consulta', target: 'sec-s1' },
            scrollSecondary: { label: 'Sede y cobertura nacional', target: 'sec-s5' }
          },
          {
            id: 's1',
            label: 'Mensaje',
            side: 'left',
            model: 'signal_envelope',
            heading: 'Enviá tu consulta ahora.',
            accentWord: 'consulta',
            lead: 'Elegí el área, detallá tu operación y generá un correo prearmado hacia info@pc-sa.com.ar o escribinos por WhatsApp.',
            contactForm: true
          },
          {
            id: 's5',
            label: 'Sede',
            side: 'center',
            model: 'argentina_network',
            heading: 'Buenos Aires hacia todo el país.',
            accentWord: 'país.',
            lead: 'Planta productiva, laboratorio propio y Help Desk TITANIUM certificado ISO 9001 con despliegue técnico de Jujuy a Ushuaia.',
            showOffices: true,
            showCities: true
          }
        ]
      },

      // 11) CATÁLOGO DE SOLUCIONES /soluciones/
      soluciones: {
        title: 'Portafolio Completo de Soluciones | POWER',
        sections: [
          { id: 's0', label: 'Soluciones', side: 'right', model: 'power_engine', heading: 'Soluciones integrales listas para desplegar.', lead: 'Desde las diez plataformas Ω hasta Cool Pay, Onboarding biométrico, Turnos Web, SIFAP y Línea Salud integradas con tus sistemas.', secondaryLink: { label: 'Ver Equipos y Cajeros', route: 'equipos' } },
          { id: 'omega-47-abc', label: 'Ω-47-ABC', side: 'left', model: 'omega_egate', heading: 'Ω-47-ABC para cruce automatizado de fronteras.', lead: 'Control migratorio biométrico con lectores ICAO, consulta de alertas y opción de Pase Exprés.', secondaryLink: { label: 'Abrir propuesta Ω-47-ABC', route: 'solucion-omega-47-abc' } },
          { id: 'omega-dispenser', label: 'Ω Dispenser', side: 'right', model: 'omega_dispenser', heading: 'Ω Dispenser para entrega inmediata de tarjetas.', lead: 'Emisión y reposición autónoma de tarjetas bancarias y credenciales sin demoras postales.', secondaryLink: { label: 'Abrir propuesta Ω Dispenser', route: 'solucion-omega-dispenser' } },
          { id: 'omega-box', label: 'Ω-BOX', side: 'left', model: 'omega_box', heading: 'Ω-BOX de lockers inteligentes con trazabilidad.', lead: 'Entrega, recepción y retiro 24/7 de documentación, insumos y paquetería con apertura por QR.', secondaryLink: { label: 'Abrir propuesta Ω-BOX', route: 'solucion-omega-box' } },
          { id: 'omega-3600', label: 'Ω-3600', side: 'right', model: 'cash_vault', heading: 'Ω-3600 terminal transaccional antivandálica.', lead: 'Recaudación segura en estaciones, peajes y espacios públicos de alta exposición.', secondaryLink: { label: 'Abrir propuesta Ω-3600', route: 'solucion-omega-3600' } },
          { id: 'catalogo', label: '16 Soluciones', side: 'center', model: 'omega_lineup', dimScene: true, heading: 'Portafolio completo de soluciones POWER.', lead: 'Seleccioná cualquier plataforma para revisar ámbito de aplicación, operatoria, beneficios y valor estratégico.', solutionTable: true },
          { id: 's5', label: 'Contacto', side: 'center', model: 'signal_envelope', heading: '¿Necesitás una solución combinada?', lead: 'Integramos módulos de distintas soluciones Ω en un despliegue unificado adaptado a tu organización.', cta: { label: 'Hablar con ingeniería', route: 'contacto' }, showOffices: true }
        ]
      }
    };

    // Register all 10 Solution routes and 9 Product routes
    const ALL_ROUTES = { ...MAIN_PAGES };
    for (const sol of OMEGA_SOLUTIONS) {
      ALL_ROUTES[`solucion-${sol.slug}`] = createSolutionPage(sol);
    }
    for (const prod of OMEGA_PRODUCTS) {
      ALL_ROUTES[`equipo-${prod.slug}`] = createProductPage(prod);
    }

    // =========================================================================
    // 4. THREE.JS SCENE, DYNAMIC DOUBLE-BUFFERED PARTICLE ENGINE & HDR BLOOM
    // =========================================================================
    const container = document.getElementById('canvas-container');
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x020306);

    const DEFAULT_CAM_POS = new THREE.Vector3(0.0, 0.12, 8.95);
    const DEFAULT_TARGET = new THREE.Vector3(0.0, 0.0, 0.0);

    const camera = new THREE.PerspectiveCamera(38, window.innerWidth / window.innerHeight, 0.1, 160);
    function updateCameraFraming() {
      const aspect = window.innerWidth / Math.max(window.innerHeight, 1);
      const baseZ = aspect < 0.85 ? 11.2 : aspect < 1.2 ? 9.8 : 8.95;
      DEFAULT_CAM_POS.set(0.0, 0.12, baseZ);
    }
    updateCameraFraming();
    camera.position.copy(DEFAULT_CAM_POS);

    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance', alpha: false });
    renderer.setPixelRatio(pixelRatio);
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.1;
    container.appendChild(renderer.domElement);

    const heroGroup = new THREE.Group();
    scene.add(heroGroup);

    // Double-buffered InstancedBufferGeometry (swaps cleanly between ANY two 3D models)
    const baseQuad = new THREE.PlaneGeometry(1, 1);
    const instGeo = new THREE.InstancedBufferGeometry();
    instGeo.index = baseQuad.index;
    instGeo.attributes.position = baseQuad.attributes.position;
    instGeo.attributes.uv = baseQuad.attributes.uv;
    function updateParticleBudget() {
      instGeo.instanceCount = window.innerWidth < 768 ? MOBILE_PARTICLE_COUNT : PARTICLE_COUNT;
    }
    updateParticleBudget();

    const aPosA = new Float32Array(PARTICLE_COUNT * 3);
    const aNormA = new Float32Array(PARTICLE_COUNT * 3);
    const aPosB = new Float32Array(PARTICLE_COUNT * 3);
    const aNormB = new Float32Array(PARTICLE_COUNT * 3);
    const aColorA = new Float32Array(PARTICLE_COUNT * 3);
    const aColorB = new Float32Array(PARTICLE_COUNT * 3);
    const aUseColor = new Float32Array(PARTICLE_COUNT * 2); // x=useColA, y=useColB
    const aRegPrio = new Float32Array(PARTICLE_COUNT * 4);  // regA, regB, prioA, prioB
    const aMeta = new Float32Array(PARTICLE_COUNT * 4);     // phase, flip, sizeScale, swirlEnergy

    resetSeed(88177);
    for (let i = 0; i < PARTICLE_COUNT; i++) {
      aMeta[i * 4]     = rand();
      aMeta[i * 4 + 1] = i % 2 === 0 ? 1.0 : -1.0;
      // Cosmic stardust size hierarchy: 62% ultra-fine dust, 29% crisp body, 9% bright specular glints
      const szR = rand();
      aMeta[i * 4 + 2] = szR < 0.62
        ? randRange(0.50, 0.84)
        : (szR < 0.91 ? randRange(0.84, 1.18) : randRange(1.22, 1.58));
      aMeta[i * 4 + 3] = randRange(0.62, 1.72);
    }

    const attrPosA = new THREE.InstancedBufferAttribute(aPosA, 3);
    const attrNormA = new THREE.InstancedBufferAttribute(aNormA, 3);
    const attrPosB = new THREE.InstancedBufferAttribute(aPosB, 3);
    const attrNormB = new THREE.InstancedBufferAttribute(aNormB, 3);
    const attrColorA = new THREE.InstancedBufferAttribute(aColorA, 3);
    const attrColorB = new THREE.InstancedBufferAttribute(aColorB, 3);
    const attrUseColor = new THREE.InstancedBufferAttribute(aUseColor, 2);
    const attrRegPrio = new THREE.InstancedBufferAttribute(aRegPrio, 4);

    instGeo.setAttribute('aPosA', attrPosA);
    instGeo.setAttribute('aNormA', attrNormA);
    instGeo.setAttribute('aPosB', attrPosB);
    instGeo.setAttribute('aNormB', attrNormB);
    instGeo.setAttribute('aColorA', attrColorA);
    instGeo.setAttribute('aColorB', attrColorB);
    instGeo.setAttribute('aUseColor', attrUseColor);
    instGeo.setAttribute('aRegPrio', attrRegPrio);
    instGeo.setAttribute('aMeta', new THREE.InstancedBufferAttribute(aMeta, 4));

    // Frameless 3D Photo Plane in open space (matches photo-particle cloud 1:1 and dissolves into pixels on scroll)
    const photoPlaneMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      alphaTest: 0.015,
      opacity: 0.0,
      depthWrite: false,
      side: THREE.DoubleSide
    });
    const photoPlane = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), photoPlaneMat);
    photoPlane.visible = false;
    photoPlane.renderOrder = 2;
    heroGroup.add(photoPlane);

    // Subtle Studio Floor Reflection Plinth beneath real hardware photos (grounds kiosks physically without neon glow)
    const photoStageFloorTex = (() => {
      const c = document.createElement('canvas');
      c.width = 512;
      c.height = 512;
      const g = c.getContext('2d');
      // Soft cool-neutral architectural studio floor pool + subtle contact core
      const rad = g.createRadialGradient(256, 256, 8, 256, 256, 248);
      rad.addColorStop(0.0, 'rgba(206, 214, 228, 0.20)');
      rad.addColorStop(0.28, 'rgba(155, 166, 184, 0.10)');
      rad.addColorStop(0.58, 'rgba(92, 102, 120, 0.03)');
      rad.addColorStop(1.0, 'rgba(0, 0, 0, 0.0)');
      g.fillStyle = rad;
      g.fillRect(0, 0, 512, 512);
      // Whisper-thin architectural calibration ring around base
      g.strokeStyle = 'rgba(220, 224, 232, 0.12)';
      g.lineWidth = 1.5;
      g.beginPath();
      g.arc(256, 256, 168, 0, Math.PI * 2);
      g.stroke();
      const t = new THREE.CanvasTexture(c);
      t.colorSpace = THREE.SRGBColorSpace;
      return t;
    })();
    const photoStageFloorMat = new THREE.MeshBasicMaterial({
      map: photoStageFloorTex,
      transparent: true,
      opacity: 0.0,
      depthWrite: false,
      side: THREE.DoubleSide
    });
    const photoStageFloor = new THREE.Mesh(new THREE.PlaneGeometry(2.65, 2.65), photoStageFloorMat);
    photoStageFloor.rotation.x = -Math.PI * 0.5;
    photoStageFloor.position.set(0, -1.96, -0.05);
    photoStageFloor.visible = false;
    photoStageFloor.renderOrder = 1;
    heroGroup.add(photoStageFloor);

    const photoTextureCache = new Map();
    const photoLoadingSet = new Set();
    const textureLoader = new THREE.TextureLoader();
    const maxAniso = Math.min(8, renderer.capabilities.getMaxAnisotropy());

    function requestPhotoModel(slug) {
      const key = `photo:${slug}`;
      if (modelCache.has(key) || photoLoadingSet.has(key)) return;
      const prod = OMEGA_PRODUCTS.find((p) => p.slug === slug);
      if (!prod) return;
      photoLoadingSet.add(key);

      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        const tex = textureLoader.load(prod.image);
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.anisotropy = maxAniso;
        tex.minFilter = THREE.LinearMipmapLinearFilter;
        tex.magFilter = THREE.LinearFilter;
        tex.generateMipmaps = true;
        const aspect = img.naturalWidth / Math.max(img.naturalHeight, 1);
        const worldH = aspect > 1.15 ? 2.85 : 3.95;
        const worldW = worldH * aspect;
        photoTextureCache.set(slug, { tex, worldW, worldH });

        // Sample opaque pixels of the transparent cutout into a dense 52k 3D volumetric particle cloud
        const maxDim = 280;
        const cw = aspect >= 1 ? maxDim : Math.max(48, Math.round(maxDim * aspect));
        const ch = aspect >= 1 ? Math.max(48, Math.round(maxDim / aspect)) : maxDim;
        const cvs = document.createElement('canvas');
        cvs.width = cw;
        cvs.height = ch;
        const ctx = cvs.getContext('2d', { willReadFrequently: true });
        ctx.drawImage(img, 0, 0, cw, ch);
        const rgba = ctx.getImageData(0, 0, cw, ch).data;

        const pts = [];
        for (let y = 0; y < ch; y++) {
          for (let x = 0; x < cw; x++) {
            const idx = (y * cw + x) * 4;
            const a = rgba[idx + 3];
            if (a < 42) continue;
            const r = rgba[idx] / 255;
            const g = rgba[idx + 1] / 255;
            const b = rgba[idx + 2] / 255;
            const lum = r * 0.299 + g * 0.587 + b * 0.114;
            const nx = (x / (cw - 1) - 0.5) * worldW;
            const ny = (0.5 - y / (ch - 1)) * worldH;
            // Subtle volumetric depth relief so the photo disintegrates as a true 3D object
            const nz = (lum - 0.42) * 0.28 + Math.sin((x / cw) * Math.PI) * 0.14 - 0.06;
            const isOrange = r > 0.55 && g < 0.45 && b < 0.22;
            pts.push({ x: nx, y: ny, z: nz, r, g, b, prio: isOrange ? 0.02 : (0.06 + (pts.length % 91) / 100) });
          }
        }

        // Deterministic shuffle and map to full PARTICLE_COUNT with fine sub-pixel jitter
        resetSeed(9001 + slug.length * 131);
        const n = pts.length;
        const order = new Uint32Array(n);
        for (let i = 0; i < n; i++) order[i] = i;
        for (let i = n - 1; i > 0; i--) {
          const j = Math.floor(rand() * (i + 1));
          const tmp = order[i]; order[i] = order[j]; order[j] = tmp;
        }
        const pos = new Float32Array(PARTICLE_COUNT * 3);
        const norm = new Float32Array(PARTICLE_COUNT * 3);
        const col = new Float32Array(PARTICLE_COUNT * 3);
        const reg = new Float32Array(PARTICLE_COUNT);
        const prio = new Float32Array(PARTICLE_COUNT);
        const usable = Math.min(n, PARTICLE_COUNT);
        const pixX = worldW / Math.max(cw, 1);
        const pixY = worldH / Math.max(ch, 1);

        for (let i = 0; i < PARTICLE_COUNT; i++) {
          const p = pts[order[i % usable]];
          const isExtra = i >= usable;
          pos[i * 3] = p.x + (rand() - 0.5) * pixX * (isExtra ? 1.25 : 0.45);
          pos[i * 3 + 1] = p.y + (rand() - 0.5) * pixY * (isExtra ? 1.25 : 0.45);
          pos[i * 3 + 2] = p.z + (isExtra ? (rand() - 0.5) * 0.04 : 0.0);
          norm[i * 3] = 0.0;
          norm[i * 3 + 1] = 0.0;
          norm[i * 3 + 2] = 1.0;
          col[i * 3] = p.r;
          col[i * 3 + 1] = p.g;
          col[i * 3 + 2] = p.b;
          reg[i] = 1;
          prio[i] = isExtra ? (0.35 + ((i - usable) / Math.max(PARTICLE_COUNT - usable, 1)) * 0.62) : p.prio * 0.72;
        }
        modelCache.set(key, { pos, norm, reg, prio, col, isPhoto: true, slug });
        photoLoadingSet.delete(key);
        // Force refresh if currently bound
        if (loadedModelA === key || loadedModelB === key) {
          const a = loadedModelA, b = loadedModelB;
          loadedModelA = null;
          loadedModelB = null;
          loadMorphPair(a, b);
        }
      };
      img.src = prod.image;
    }

    function getDomHeadingWorldMetrics(el) {
      const rect = el.getBoundingClientRect();
      const vw = Math.max(window.innerWidth, 1);
      const vh = Math.max(window.innerHeight, 1);
      const dist = DEFAULT_CAM_POS.z;
      const visibleH = 2.0 * Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5)) * dist;
      const visibleW = visibleH * (vw / vh);
      const ndcX = ((rect.left + rect.width * 0.5) / vw) * 2.0 - 1.0;
      const ndcY = 1.0 - ((rect.top + rect.height * 0.5) / vh) * 2.0;
      return {
        rect,
        worldX: ndcX * (visibleW * 0.5),
        worldY: ndcY * (visibleH * 0.5),
        worldW: (rect.width / vw) * visibleW,
        worldH: (rect.height / vh) * visibleH
      };
    }

    function buildTextParticleModel(textSpec) {
      const key = `text:${textSpec}`;
      if (modelCache.has(key)) return modelCache.get(key);

      const domEl = document.getElementById('particle-text-target');
      const cvs = document.createElement('canvas');
      const ctx = cvs.getContext('2d', { willReadFrequently: true });
      let cw = 640;
      let ch = 300;
      let worldW = 4.6;
      let worldH = 2.4;

      if (domEl && domEl.getBoundingClientRect().width > 20) {
        // Rasterize the EXACT live vector HTML <h2> pixel-for-pixel so particles peel straight off real text
        const m = getDomHeadingWorldMetrics(domEl);
        cw = Math.max(4, Math.ceil(m.rect.width));
        ch = Math.max(4, Math.ceil(m.rect.height));
        worldW = m.worldW;
        worldH = m.worldH;
        cvs.width = cw;
        cvs.height = ch;
        ctx.clearRect(0, 0, cw, ch);

        const spans = Array.from(domEl.querySelectorAll('span'));
        for (const sp of spans) {
          const r = sp.getBoundingClientRect();
          const st = getComputedStyle(sp);
          const txt = sp.textContent.trim().toLocaleUpperCase('es');
          ctx.font = `${st.fontWeight} ${st.fontSize} ${st.fontFamily}`;
          if ('letterSpacing' in ctx) ctx.letterSpacing = st.letterSpacing;
          ctx.textAlign = 'left';
          ctx.textBaseline = 'alphabetic';
          const metrics = ctx.measureText(txt);
          const x = r.left - m.rect.left;
          const y = (r.top - m.rect.top) + (r.height + metrics.fontBoundingBoxAscent - metrics.fontBoundingBoxDescent) * 0.5;
          if (sp.classList.contains('power-heading-outline')) {
            ctx.lineWidth = parseFloat(st.webkitTextStrokeWidth) || 1.8;
            ctx.strokeStyle = '#ff5700';
            ctx.strokeText(txt, x, y);
          } else {
            ctx.fillStyle = '#eeeff1';
            ctx.fillText(txt, x, y);
          }
        }
      } else {
        const lines = textSpec.split('|').map((s) => s.trim()).filter(Boolean);
        cvs.width = cw;
        cvs.height = ch;
        ctx.clearRect(0, 0, cw, ch);
        const fontSize = 84;
        ctx.font = `400 ${fontSize}px "POWER Anton", "Arial Narrow", Impact, sans-serif`;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        lines.forEach((line, idx) => {
          const y = 60 + idx * 86;
          if (idx === lines.length - 1) {
            ctx.lineWidth = 2;
            ctx.strokeStyle = '#ff5700';
            ctx.strokeText(line.toUpperCase(), 20, y);
          } else {
            ctx.fillStyle = '#eeeff1';
            ctx.fillText(line.toUpperCase(), 20, y);
          }
        });
      }

      const rgba = ctx.getImageData(0, 0, cw, ch).data;
      const pts = [];
      const step = cw > 520 ? 2 : 1;
      for (let y = 0; y < ch; y += step) {
        for (let x = 0; x < cw; x += step) {
          const idx = (y * cw + x) * 4;
          if (rgba[idx + 3] < 80) continue;
          const nx = ((x + 0.5) / cw - 0.5) * worldW;
          const ny = (0.5 - (y + 0.5) / ch) * worldH;
          const isAccent = rgba[idx] > 200 && rgba[idx + 1] < 140 && rgba[idx + 2] < 70;
          pts.push({ x: nx, y: ny, z: 0.0, isAccent });
        }
      }

      const pos = new Float32Array(PARTICLE_COUNT * 3);
      const norm = new Float32Array(PARTICLE_COUNT * 3);
      const col = new Float32Array(PARTICLE_COUNT * 3);
      const reg = new Float32Array(PARTICLE_COUNT);
      const prio = new Float32Array(PARTICLE_COUNT);

      if (pts.length > 0) {
        resetSeed(4419 + textSpec.length * 97);
        const n = pts.length;
        const order = new Uint32Array(n);
        for (let i = 0; i < n; i++) order[i] = i;
        for (let i = n - 1; i > 0; i--) {
          const j = Math.floor(rand() * (i + 1));
          const tmp = order[i]; order[i] = order[j]; order[j] = tmp;
        }
        const pixW = worldW / Math.max(cw, 1);
        const pixH = worldH / Math.max(ch, 1);
        for (let i = 0; i < PARTICLE_COUNT; i++) {
          const p = pts[order[i % n]];
          pos[i * 3] = p.x + (rand() - 0.5) * pixW * 1.15;
          pos[i * 3 + 1] = p.y + (rand() - 0.5) * pixH * 1.15;
          pos[i * 3 + 2] = (rand() - 0.5) * 0.018;
          norm[i * 3] = 0.0;
          norm[i * 3 + 1] = 0.0;
          norm[i * 3 + 2] = 1.0;
          // Preserve crisp POWER accent orange for outlined word + brushed silver-white for filled words
          if (p.isAccent) {
            col[i * 3] = 1.24;
            col[i * 3 + 1] = 0.44;
            col[i * 3 + 2] = 0.06;
          } else {
            const warm = (i % 11 === 0);
            col[i * 3] = warm ? 1.02 : 0.92;
            col[i * 3 + 1] = warm ? 0.58 : 0.91;
            col[i * 3 + 2] = warm ? 0.30 : 0.90;
          }
          reg[i] = p.isAccent ? 3 : 1;
          prio[i] = (i % 100) / 100;
        }
      }

      const result = { pos, norm, reg, prio, col, isPhoto: true, isText: true };
      modelCache.set(key, result);
      return result;
    }

    function invalidateTextParticleModels() {
      for (const k of Array.from(modelCache.keys())) {
        if (k.startsWith('text:')) modelCache.delete(k);
      }
      if ((loadedModelA && loadedModelA.startsWith('text:')) || (loadedModelB && loadedModelB.startsWith('text:'))) {
        const a = loadedModelA, b = loadedModelB;
        loadedModelA = null;
        loadedModelB = null;
        loadMorphPair(a, b);
      }
    }

    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(invalidateTextParticleModels);
    }

    function resolveModelData(id) {
      if (id && id.startsWith('text:')) {
        return buildTextParticleModel(id.slice(5));
      }
      if (id && id.startsWith('photo:')) {
        const slug = id.slice(6);
        if (modelCache.has(id)) return modelCache.get(id);
        requestPhotoModel(slug);
        const prod = OMEGA_PRODUCTS.find((p) => p.slug === slug);
        return buildModel(prod ? prod.heroModel : 'omega_kiosk');
      }
      return buildModel(id);
    }

    let loadedModelA = null;
    let loadedModelB = null;

    function loadMorphPair(idA, idB) {
      if (loadedModelA === idA && loadedModelB === idB) return;
      const mA = resolveModelData(idA);
      const mB = resolveModelData(idB);
      aPosA.set(mA.pos);
      aNormA.set(mA.norm);
      aPosB.set(mB.pos);
      aNormB.set(mB.norm);
      const useA = mA.isPhoto ? 1.0 : 0.0;
      const useB = mB.isPhoto ? 1.0 : 0.0;
      if (mA.col) aColorA.set(mA.col);
      if (mB.col) aColorB.set(mB.col);
      for (let i = 0; i < PARTICLE_COUNT; i++) {
        aRegPrio[i * 4]     = mA.reg[i];
        aRegPrio[i * 4 + 1] = mB.reg[i];
        aRegPrio[i * 4 + 2] = mA.prio[i];
        aRegPrio[i * 4 + 3] = mB.prio[i];
        aUseColor[i * 2]     = useA;
        aUseColor[i * 2 + 1] = useB;
      }
      attrPosA.needsUpdate = true;
      attrNormA.needsUpdate = true;
      attrPosB.needsUpdate = true;
      attrNormB.needsUpdate = true;
      attrColorA.needsUpdate = true;
      attrColorB.needsUpdate = true;
      attrUseColor.needsUpdate = true;
      attrRegPrio.needsUpdate = true;
      loadedModelA = idA;
      loadedModelB = idB;
    }

    const particleUniforms = {
      uTime: { value: 0.0 },
      uMorph: { value: 0.0 }, // 0.0 .. 1.0 between active pair A -> B
      uShape: { value: 1.0 }, // Default: 1.0 = Estelar volumetric stardust
      uColorMode: { value: 0.0 },
      uDensity: { value: 1.0 },
      uSizeScale: { value: 1.0 },
      uHoverPos: { value: new THREE.Vector3() },
      uHoverActive: { value: 0.0 },
      uPulseTime: { value: -10.0 },
      uOpacityScale: { value: 1.0 },
      uStageSeed: { value: 0.0 },
      uTempoStyle: { value: 0.0 },
      uFlightStrength: { value: 1.0 },
      uFlightDir: { value: 1.0 },
      uScatterScale: { value: 1.0 }
    };

    const vertexShader = /* glsl */ `
      attribute vec3 aPosA;
      attribute vec3 aNormA;
      attribute vec3 aPosB;
      attribute vec3 aNormB;
      attribute vec3 aColorA;
      attribute vec3 aColorB;
      attribute vec2 aUseColor;
      attribute vec4 aRegPrio; // x=regA, y=regB, z=prioA, w=prioB
      attribute vec4 aMeta;    // x=phase, y=flip, z=sizeScale, w=swirlEnergy

      uniform float uTime;
      uniform float uMorph;
      uniform float uShape;
      uniform float uDensity;
      uniform float uSizeScale;
      uniform vec3 uHoverPos;
      uniform float uHoverActive;
      uniform float uPulseTime;
      uniform float uStageSeed;
      uniform float uTempoStyle;
      uniform float uFlightStrength;
      uniform float uFlightDir;
      uniform float uScatterScale;

      varying vec2 vUv;
      varying float vRegA;
      varying float vRegB;
      varying vec3 vPhotoColA;
      varying vec3 vPhotoColB;
      varying vec2 vUseCol;
      varying float vMix;
      varying float vPhase;
      varying float vFlip;
      varying float vFacing;
      varying float vFresnel;
      varying float vKeyLight;
      varying float vRimLight;
      varying float vHover;
      varying float vScan;
      varying float vDissolve;
      varying float vFlightFocus;
      varying float vGlint;
      varying float vVisible;
      varying vec3 vWorldPos;

      mat2 rot2(float a) {
        float c = cos(a), s = sin(a);
        return mat2(c, -s, s, c);
      }

      // Smooth 3D trigonometric curl-like field for sweeping cosmic ribbons
      vec3 curlField(vec3 p, float t) {
        return vec3(
          sin(p.y * 1.12 + t * 0.68) * cos(p.z * 0.92 - t * 0.45),
          cos(p.z * 1.04 + t * 0.58) * sin(p.x * 0.98 + t * 0.42),
          sin(p.x * 1.06 - t * 0.52) * cos(p.y * 0.94 + t * 0.64)
        );
      }

      void main() {
        vUv = uv;
        vPhase = aMeta.x;
        vFlip = aMeta.y;
        vPhotoColA = aColorA;
        vPhotoColB = aColorB;
        vUseCol = aUseColor;
        vGlint = aMeta.z;

        // Laminar directional echelon waves: every particle departs organically and ALL 52,000 reach exact zero-velocity rest simultaneously at uMorph = 1.0
        float radNorm = clamp(length(aPosA.xy) * 0.28, 0.0, 1.0);
        float heightNorm = clamp((aPosA.y + 2.2) / 4.4, 0.0, 1.0);
        float diagNorm = clamp((aPosA.x * 0.42 + aPosA.y * 0.58 + 2.4) / 4.8, 0.0, 1.0);
        float waveMix = fract(uStageSeed * 0.41);
        float dirWave = mix(mix(heightNorm, radNorm, waveMix), diagNorm, fract(uStageSeed * 0.67));
        float echelon = floor(aMeta.x * 5.0) * 0.022;
        float delay = clamp(dirWave * 0.16 + echelon + aMeta.x * 0.09, 0.0, 0.34);
        float tLinear = clamp((uMorph - delay) / max(1.0 - delay, 0.001), 0.0, 1.0);

        // Pure C2 quintic smootherstep (zero harsh stutter/jitter, feather-soft velocity=0 crystallization!)
        float tSmooth = tLinear * tLinear * tLinear * (tLinear * (tLinear * 6.0 - 15.0) + 10.0);
        vMix = tSmooth;
        vRegA = aRegPrio.x;
        vRegB = aRegPrio.y;

        float prio = mix(aRegPrio.z, aRegPrio.w, tSmooth);
        float vis = 1.0 - smoothstep(uDensity - 0.04, uDensity + 0.015, prio);
        vVisible = vis;

        // Silky, symmetrical bell-curve dispersion envelope (zero abrupt snap at start or landing)
        float sinT = sin(tSmooth * 3.14159265);
        float dissolve = sinT * sinT * (1.22 - 0.22 * sinT);
        vDissolve = dissolve;

        vec3 center = mix(aPosA, aPosB, tSmooth);
        vec3 norm = normalize(mix(aNormA, aNormB, tSmooth) + vec3(0.0001));

        // Sweeping laminar tangential spiral + wide graceful 3D curl currents across the cosmos
        float energy = aMeta.w;
        float photoAny = max(aUseColor.x, aUseColor.y);
        float flight = uFlightStrength * smoothstep(0.0, 0.26, uMorph) * (1.0 - smoothstep(0.72, 1.0, uMorph));
        float areaScale = (1.14 + 0.24 * sin(uStageSeed * 2.1)) * mix(1.0, 0.84, photoAny * 0.55);

        float swirl = dissolve * (1.75 * energy + (heightNorm - 0.5) * 1.65) * aMeta.y * uFlightDir * mix(0.18, 1.0, uScatterScale);
        center.xz = rot2(swirl * 0.78) * center.xz;

        vec3 curl = curlField(center * 0.46 + vec3(aMeta.x * 4.4 + uStageSeed * 1.7), uTime * 0.26 + uMorph * 1.85);
        vec3 spreadDir = normalize(vec3(
          sin(aMeta.x * 63.1 + uStageSeed * 3.1),
          cos(aMeta.x * 47.7 - uStageSeed * 2.3) * 0.78,
          sin(aMeta.x * 31.3 + uStageSeed * 1.7) * 0.90
        ));

        vec3 scatterOffset = (curl * (dissolve * (2.25 + 1.35 * energy) * areaScale)
                            + spreadDir * (dissolve * (1.80 + 1.35 * energy) * areaScale)) * uScatterScale;
        scatterOffset.x *= 1.0 + dissolve * 0.42 * areaScale * uScatterScale;
        scatterOffset.y *= 1.0 + dissolve * 0.26 * areaScale * uScatterScale;
        scatterOffset.z += (aMeta.x - 0.5) * dissolve * 3.35 * uScatterScale;

        if (flight > 0.001) {
          float gather = smoothstep(0.45, 0.96, tSmooth);
          float curve = mix(0.52, -0.34, tSmooth) * uFlightDir;
          vec2 tangentXY = vec2(-scatterOffset.y, scatterOffset.x);
          scatterOffset.xy = scatterOffset.xy * (1.0 - flight * (0.04 + 0.30 * gather))
                           + tangentXY * curve * flight;
        }
        center += scatterOffset;

        // Subtle organic living shimmer (resting energy without losing crisp CAD precision)
        float breath = sin(uTime * 0.95 + aMeta.x * 6.28318) * 0.0020 * (1.0 - photoAny * 0.65);
        center += norm * breath;

        // Ambient hover wave
        float distHover = distance(center, uHoverPos);
        float hover = smoothstep(0.95, 0.0, distHover) * uHoverActive * (1.0 - dissolve * 0.6);
        vHover = hover;
        center += norm * (hover * 0.075);

        // Periodic subtle laser scanline + manual signal pulse
        float autoScanY = -2.6 + mod(uTime * 0.42, 6.4);
        float autoScan = exp(-pow((center.y - autoScanY) * 5.6, 2.0)) * 0.28;
        float pulseAge = uTime - uPulseTime;
        float pulseWave = 0.0;
        if (pulseAge >= 0.0 && pulseAge < 2.4) {
          float dPulse = length(center);
          pulseWave = exp(-pow((dPulse - pulseAge * 2.2) * 3.6, 2.0)) * (1.0 - pulseAge / 2.4) * 1.15;
        }
        vScan = clamp(autoScan + pulseWave, 0.0, 1.25);

        vWorldPos = center;
        vec4 mvCenter = modelViewMatrix * vec4(center, 1.0);

        // Slanted view-space depth travel & optical bokeh (foreground rushes past lens, background recedes)
        float flightFocus = 0.0;
        if (flight > 0.001) {
          vec3 viewScatter = mat3(modelViewMatrix) * scatterOffset;
          float distToCam = max(0.6, -mvCenter.z);
          float depthTravel = clamp(dot(viewScatter, vec3(-0.32 * uFlightDir, 0.22, 1.24)), -2.35, 2.05) * flight;
          depthTravel = min(depthTravel, max(0.0, distToCam - 2.35));
          mvCenter.z += depthTravel;
          mvCenter.xy *= 1.0 - 0.56 * depthTravel / distToCam;
          float relDepth = mvCenter.z - modelViewMatrix[3].z;
          flightFocus = clamp(relDepth / 2.55, -1.0, 1.0) * flight * smoothstep(0.0, 0.44, dissolve);
        }
        vFlightFocus = flightFocus;

        // Camera-facing optical stardust billboard (zero edge-on slivers/aliasing) vs rotated geometric quads
        float isStardust = (uShape > 0.5 && uShape < 1.5) ? 1.0 : 0.0;
        float billboardMix = max(isStardust, smoothstep(0.06, 0.35, dissolve));
        float photoActive = mix(aUseColor.x, aUseColor.y, tSmooth);
        float photoBoost = mix(1.0, mix(0.92, 1.15, uScatterScale) * (1.0 - dissolve * 0.34), photoActive);
        float baseCell = mix(0.0225, 0.0290, isStardust);
        float bokehScale = 1.0 + 0.38 * max(flightFocus, -0.45) + dissolve * mix(0.28, 0.04, photoAny) * uScatterScale;
        float cellSize = baseCell * photoBoost * aMeta.z * uSizeScale * (1.0 + hover * 0.28) * bokehScale * vis;

        vec2 q = rot2(dissolve * (aMeta.x * 6.28 + uTime * 1.1 * aMeta.y) * (1.0 - isStardust)) * position.xy;

        vec3 refUp = (abs(norm.y) > 0.92) ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
        vec3 tangent = normalize(cross(refUp, norm));
        vec3 bitangent = normalize(cross(norm, tangent));
        vec3 localQuadOffset = (tangent * q.x + bitangent * q.y) * cellSize;
        vec3 viewQuadOffset = mat3(modelViewMatrix) * localQuadOffset;
        vec3 billboardOffset = vec3(q * cellSize, 0.0);

        vec4 mvPos = mvCenter;
        mvPos.xyz += mix(viewQuadOffset, billboardOffset, billboardMix);
        gl_Position = projectionMatrix * mvPos;

        vec3 viewNormal = normalize(normalMatrix * norm);
        vec3 viewDir = normalize(-mvCenter.xyz);
        float ndv = dot(viewNormal, viewDir);
        vFacing = ndv;
        vFresnel = pow(1.0 - abs(ndv), 2.15);

        vec3 keyDir = normalize(vec3(0.56, 0.72, 0.44));
        vec3 rimDir = normalize(vec3(-0.78, -0.22, -0.58));
        vKeyLight = clamp(dot(viewNormal, keyDir) * 0.5 + 0.5, 0.0, 1.0);
        vRimLight = pow(clamp(dot(viewNormal, rimDir) * 0.5 + 0.5, 0.0, 1.0), 2.1) * vFresnel;
      }
    `;

    const fragmentShader = /* glsl */ `
      precision highp float;

      uniform float uTime;
      uniform float uShape;
      uniform float uColorMode;
      uniform float uOpacityScale;
      uniform float uScatterScale;

      varying vec2 vUv;
      varying float vRegA;
      varying float vRegB;
      varying vec3 vPhotoColA;
      varying vec3 vPhotoColB;
      varying vec2 vUseCol;
      varying float vMix;
      varying float vPhase;
      varying float vFlip;
      varying float vFacing;
      varying float vFresnel;
      varying float vKeyLight;
      varying float vRimLight;
      varying float vHover;
      varying float vScan;
      varying float vDissolve;
      varying float vFlightFocus;
      varying float vGlint;
      varying float vVisible;
      varying vec3 vWorldPos;

      float sdEquilateralTriangle(vec2 p, float r) {
        const float k = 1.7320508;
        p.x = abs(p.x) - r;
        p.y = p.y + r / k;
        if (p.x + k * p.y > 0.0) p = vec2(p.x - k * p.y, -k * p.x - p.y) / 2.0;
        p.x -= clamp(p.x, -2.0 * r, 0.0);
        return -length(p) * sign(p.y);
      }

      float sdDiamond(vec2 p, float r) {
        p = abs(p);
        return (p.x + p.y - r) * 0.70710678;
      }

      vec3 paletteForRegion(float reg, float mode, float phase, vec3 wPos, float fresnel, float keyL, float rimL) {
        float brushed = 0.85 + 0.15 * sin(wPos.y * 68.0 + wPos.x * 8.0 + phase * 3.14);
        float microGrain = 0.90 + 0.10 * sin(wPos.x * 44.0 + wPos.z * 26.0) * cos(wPos.y * 44.0 - wPos.x * 13.0);
        float glassSweep = sin((wPos.x * 1.45 - wPos.y * 1.15) + 0.35 + sin(uTime * 0.28) * 0.15);
        float glassSheen = smoothstep(0.30, 0.96, glassSweep);
        float scanGrid = 0.93 + 0.07 * sin(wPos.y * 92.0);
        // Sculptural 3-point holographic lighting (deep slate shadow -> luminous brushed silver highlight)
        float shade = 0.44 + 0.64 * pow(keyL, 1.15);
        vec3 rimTint = vec3(0.76, 0.86, 1.0) * rimL * 0.55;

        vec3 colSig = mix(vec3(0.18, 0.23, 0.32), vec3(0.56, 0.64, 0.78), fresnel * 0.78) * microGrain * shade + rimTint;
        if (reg > 0.5 && reg < 1.5) colSig = mix(vec3(0.80, 0.85, 0.94), vec3(1.12, 1.09, 1.04), keyL * 0.68) * brushed + rimTint * 0.4;
        else if (reg >= 1.5 && reg < 2.5) colSig = mix(vec3(0.06, 0.18, 0.34), vec3(0.32, 0.66, 0.94), glassSheen * 0.60 + fresnel * 0.42) * scanGrid;
        else if (reg >= 2.5 && reg < 3.5) colSig = mix(vec3(1.26, 0.42, 0.05), vec3(1.64, 0.72, 0.22), brushed * 0.42 + fresnel * 0.42);
        else if (reg >= 3.5 && reg < 4.5) colSig = vec3(1.42, 1.48, 1.60);
        else if (reg >= 4.5) colSig = vec3(0.05, 0.06, 0.10);

        vec3 colFin = vec3(0.24, 0.28, 0.35) * microGrain * (0.58 + fresnel * 0.52) * shade + rimTint * 0.5;
        if (reg > 0.5 && reg < 1.5) colFin = vec3(0.92, 0.95, 1.02) * brushed * shade;
        else if (reg >= 1.5 && reg < 2.5) colFin = mix(vec3(0.05, 0.12, 0.24), vec3(0.26, 0.48, 0.72), glassSheen * 0.55 + fresnel * 0.42) * scanGrid;
        else if (reg >= 2.5 && reg < 3.5) colFin = vec3(1.44, 0.46, 0.07) * (0.90 + 0.10 * brushed);
        else if (reg >= 3.5 && reg < 4.5) colFin = vec3(1.36, 1.40, 1.50);
        else if (reg >= 4.5) colFin = vec3(0.04, 0.05, 0.08);

        vec3 colMono = mix(vec3(0.30, 0.34, 0.42), vec3(0.86, 0.90, 0.96), fresnel * 0.72) * microGrain * shade + rimTint * 0.4;
        if (reg > 0.5 && reg < 1.5) colMono = vec3(0.98, 1.00, 1.06) * brushed;
        else if (reg >= 1.5 && reg < 2.5) colMono = mix(vec3(0.12, 0.20, 0.32), vec3(0.48, 0.64, 0.82), glassSheen * 0.58) * scanGrid;
        else if (reg >= 2.5 && reg < 3.5) colMono = vec3(1.26, 1.32, 1.44);
        else if (reg >= 3.5 && reg < 4.5) colMono = vec3(1.44, 1.48, 1.58);
        else if (reg >= 4.5) colMono = vec3(0.07, 0.09, 0.12);

        float wSpec = clamp(1.0 - mode, 0.0, 1.0);
        float wFin  = clamp(1.0 - abs(mode - 1.0), 0.0, 1.0);
        float wMono = clamp(mode - 1.0, 0.0, 1.0);
        return colSig * wSpec + colFin * wFin + colMono * wMono;
      }

      void main() {
        if (vVisible < 0.02 || uOpacityScale < 0.01) discard;

        vec2 p = (vUv - 0.5) * 2.0;
        p.y *= vFlip;

        float aa = max(fwidth(length(p)), 0.024);
        float stroke = max(0.064, aa * 1.08);
        float shapeAlpha = 0.0;
        float coreBoost = 1.0;

        if (uShape < 0.5) {
          float d = sdEquilateralTriangle(p + vec2(0.0, 0.06), 0.70);
          shapeAlpha = 1.0 - smoothstep(stroke - aa, stroke + aa, abs(d));
        } else if (uShape < 1.5) {
          // Volumetric Optical Stardust: pinpoint bright core + soft optical bokeh halo
          float r = length(p);
          if (r > 1.0) discard;
          float bokehSoft = clamp(max(vFlightFocus, 0.0) * 0.35 + vDissolve * 0.14, 0.0, 0.42);
          float core = exp(-r * r * mix(10.5, 4.8, bokehSoft));
          float halo = (1.0 - smoothstep(0.18, 0.96, r)) * mix(0.46, 0.62, bokehSoft);
          // Delicate 4-point specular glint on hero stardust particles
          float glintMask = smoothstep(1.22, 1.54, vGlint) * (1.0 - bokehSoft * 0.7);
          float starCross = exp(-abs(p.x) * 14.0) * exp(-r * 2.6) + exp(-abs(p.y) * 14.0) * exp(-r * 2.6);
          shapeAlpha = clamp(core * 0.92 + halo * 0.48 + starCross * 0.24 * glintMask, 0.0, 1.0);
          coreBoost = 1.0 + core * 0.42 + starCross * 0.35 * glintMask;
        } else if (uShape < 2.5) {
          float d = length(p) - 0.66;
          shapeAlpha = 1.0 - smoothstep(stroke - aa, stroke + aa, abs(d));
        } else {
          float d = sdDiamond(p, 0.74);
          shapeAlpha = 1.0 - smoothstep(stroke - aa, stroke + aa, abs(d));
        }

        if (shapeAlpha < 0.018) discard;

        vec3 procA = paletteForRegion(vRegA, uColorMode, vPhase, vWorldPos, vFresnel, vKeyLight, vRimLight);
        vec3 procB = paletteForRegion(vRegB, uColorMode, vPhase, vWorldPos, vFresnel, vKeyLight, vRimLight);
        float photoGain = mix(0.76, 1.18, uScatterScale);
        vec3 colA = mix(procA, vPhotoColA * photoGain, vUseCol.x);
        vec3 colB = mix(procB, vPhotoColB * photoGain, vUseCol.y);
        vec3 col = mix(colA, colB, vMix);

        float isBeacon = mix(
          step(3.5, vRegA) * step(vRegA, 4.5) * (1.0 - vUseCol.x),
          step(3.5, vRegB) * step(vRegB, 4.5) * (1.0 - vUseCol.y),
          vMix
        );
        float microTwinkle = 0.90 + 0.14 * sin(uTime * (1.6 + vPhase * 2.8) + vPhase * 31.4);
        col *= mix(microTwinkle, (0.90 + 0.22 * sin(uTime * 2.8 + vPhase * 12.56)) * 1.12, isBeacon);

        // Clean optical shimmer in mid-flight + depth-of-field bokeh luminance grading (gentle & glare-free during product swaps)
        col += vec3(0.96, 0.72, 0.46) * vDissolve * 0.22 * uScatterScale;
        col += vec3(0.86, 0.94, 1.0) * vScan * 0.40;
        col = mix(col, vec3(1.36, 1.42, 1.54), vHover * 0.60);

        // Foreground particles approaching camera gain crisp warm brilliance; deep receding particles cool down
        float focusGain = 1.0 + vFlightFocus * (vFlightFocus < 0.0 ? 0.48 : 0.30);
        col *= max(focusGain, 0.35);

        float isPhotoActive = mix(vUseCol.x, vUseCol.y, vMix);
        float frontMask = mix(smoothstep(-0.18, 0.28, vFacing), 1.0, isPhotoActive);
        // Open up back-facing particles while exploding through space so the full 52k cloud stays luminous
        frontMask = mix(frontMask, 1.0, smoothstep(0.06, 0.44, vDissolve));
        float depthShade = mix(0.28, 1.0, frontMask);
        col = mix(col * vec3(0.36, 0.45, 0.62), col, frontMask);

        float alpha = shapeAlpha * vVisible * mix(0.16, 0.98, frontMask);
        alpha = clamp(alpha + vFresnel * 0.18 * shapeAlpha + isBeacon * 0.26 * shapeAlpha, 0.0, 1.0);
        float calmSwapAtten = mix(1.0 - vDissolve * 0.42, 1.0, uScatterScale);
        alpha *= (1.0 - vDissolve * mix(0.08, 0.34, isPhotoActive) - max(vFlightFocus, 0.0) * 0.14) * calmSwapAtten * uOpacityScale;
        float finalCoreBoost = mix(1.0 + (coreBoost - 1.0) * mix(0.28, 1.0, uScatterScale), coreBoost, 1.0 - isPhotoActive);

        gl_FragColor = vec4(col * finalCoreBoost * (0.76 + 0.24 * depthShade + vFresnel * 0.20), alpha);
      }
    `;

    const particleMesh = new THREE.Mesh(
      instGeo,
      new THREE.ShaderMaterial({
        vertexShader,
        fragmentShader,
        uniforms: particleUniforms,
        transparent: true,
        depthWrite: false,
        depthTest: true,
        side: THREE.DoubleSide,
        blending: THREE.NormalBlending
      })
    );
    particleMesh.frustumCulled = false;
    heroGroup.add(particleMesh);

    // Pure Orbital Warp-Streak Deep-Space Starfield (zero lines/grids, 3 spherical shells + velocity warp streaks)
    const STAR_COUNTS = { desktop: 1650, mobile: 680 };
    const starGroup = new THREE.Group();
    scene.add(starGroup);

    const orbitalStarfield = (() => {
      resetSeed(0x504f5745);
      const count = STAR_COUNTS.desktop;
      const pos = new Float32Array(count * 3);
      const scale = new Float32Array(count);
      const phase = new Float32Array(count);
      const col = new Float32Array(count * 3);
      const depth = new Float32Array(count);

      for (let i = 0; i < count; i++) {
        const band = i % 10;
        const near = band < 3;
        const mid = band < 6;
        depth[i] = near ? 1.0 : mid ? 0.5 : 0.0;
        const radius = near ? 18.0 + rand() * 12.0 : mid ? 38.0 + rand() * 24.0 : 78.0 + rand() * 44.0;
        const z = rand() * 2.0 - 1.0;
        const radial = Math.sqrt(Math.max(0.0, 1.0 - z * z));
        let angle = rand() * Math.PI * 2.0;
        angle += Math.sin(angle * 3.0) * 0.18;
        pos[i * 3]     = Math.cos(angle) * radial * radius;
        pos[i * 3 + 1] = Math.sin(angle) * radial * radius;
        pos[i * 3 + 2] = z * radius;

        const sz = rand();
        scale[i] = near ? 2.75 + sz * 1.65 : mid ? 1.85 + sz * 0.85 : 1.35 + sz * 0.65;
        phase[i] = rand();

        const q = rand();
        const rgb = q < 0.04 ? [1.0, 0.58, 0.28] : q < 0.20 ? [0.58, 0.76, 1.0] : [0.85, 0.89, 0.95];
        const light = rand();
        const brightness = (near ? 0.68 : mid ? 0.48 : 0.34) + light * (near ? 0.30 : mid ? 0.32 : 0.36);
        col[i * 3]     = rgb[0] * brightness;
        col[i * 3 + 1] = rgb[1] * brightness;
        col[i * 3 + 2] = rgb[2] * brightness;
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      geo.setAttribute('aScale', new THREE.BufferAttribute(scale, 1));
      geo.setAttribute('aSeed', new THREE.BufferAttribute(phase, 1));
      geo.setAttribute('aColor', new THREE.BufferAttribute(col, 3));
      geo.setAttribute('aDepth', new THREE.BufferAttribute(depth, 1));

      const uniforms = {
        uTime: { value: 0.0 },
        uPixelRatio: { value: pixelRatio },
        uNearOrbit: { value: 0.0 },
        uFraming: { value: 1.0 },
        uFlight: { value: 0.0 },
        uTrailOrbit: { value: 0.0 },
        uTravel: { value: new THREE.Vector3() },
        uTrailTravel: { value: new THREE.Vector3() },
        uTrailModel: { value: new THREE.Matrix4() },
        uViewport: { value: new THREE.Vector2(window.innerWidth, window.innerHeight) }
      };

      const mat = new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        uniforms,
        vertexShader: /* glsl */ `
          uniform float uTime, uPixelRatio, uNearOrbit, uFraming;
          uniform float uFlight, uTrailOrbit;
          uniform vec3 uTravel;
          uniform vec3 uTrailTravel;
          uniform vec2 uViewport;
          uniform mat4 uTrailModel;
          attribute float aScale, aSeed, aDepth;
          attribute vec3 aColor;
          varying vec3 vC;
          varying float vA;
          varying vec2 vTrailAxis;
          varying float vTrailStretch;

          vec3 displace(vec3 travel, float orbit) {
            vec3 p = position;
            float angle = orbit * aDepth;
            float ca = cos(angle), sa = sin(angle);
            p.xz = mat2(ca, -sa, sa, ca) * p.xz;
            float layerTravel = 0.06 + 1.34 * aDepth * aDepth;
            return p + travel * layerTravel;
          }

          void main() {
            vec4 mv = modelViewMatrix * vec4(displace(uTravel, uNearOrbit), 1.0);
            mv.x *= uFraming;
            gl_Position = projectionMatrix * mv;

            float distToCam = max(0.5, -mv.z);
            float nominalDepth = mix(98.0, 26.0, aDepth);
            float perspective = clamp(nominalDepth / distToCam, 0.72, 1.65);
            float diameter = clamp(aScale * perspective, 1.35, 4.9);

            vTrailAxis = vec2(1.0, 0.0);
            vTrailStretch = 1.0;
            if (aDepth > 0.42 && uFlight > 0.01 && -mv.z > 7.5) {
              vec4 trail = viewMatrix * uTrailModel * vec4(displace(uTrailTravel, uTrailOrbit), 1.0);
              trail.x *= uFraming;
              vec4 projected = projectionMatrix * trail;
              vec2 delta = (projected.xy / max(7.5, projected.w) - gl_Position.xy / gl_Position.w) * uViewport * 0.5;
              float travelPx = length(delta);
              if (travelPx > 0.1) {
                vTrailAxis = delta / travelPx;
                float layerStrength = smoothstep(0.2, 1.0, aDepth);
                vTrailStretch += 2.35 * layerStrength * uFlight * smoothstep(0.1, 6.0, travelPx);
              }
            }

            gl_PointSize = min(13.5, diameter * vTrailStretch) * uPixelRatio;
            float twinkle = 0.88 + 0.12 * sin(uTime * (0.45 + aSeed * 0.75) + aSeed * 60.0);
            vA = twinkle * smoothstep(6.5, 15.0, -mv.z) * mix(1.0, 0.86, clamp(vTrailStretch - 1.0, 0.0, 1.0)) * (1.0 + uFlight * 0.22);
            vC = aColor;
          }
        `,
        fragmentShader: /* glsl */ `
          precision highp float;
          varying vec3 vC;
          varying float vA;
          varying vec2 vTrailAxis;
          varying float vTrailStretch;
          void main() {
            vec2 uv = gl_PointCoord - 0.5;
            vec2 axis = vec2(vTrailAxis.x, -vTrailAxis.y);
            float radius = length(vec2(dot(uv, axis), dot(uv, vec2(-axis.y, axis.x)) * vTrailStretch));
            if (radius > 0.5) discard;
            float core = 1.0 - smoothstep(0.10, 0.38, radius);
            float halo = 1.0 - smoothstep(0.14, 0.50, radius);
            gl_FragColor = vec4(vC, (core * 0.88 + halo * 0.16) * vA);
          }
        `
      });

      const points = new THREE.Points(geo, mat);
      points.frustumCulled = false;
      starGroup.add(points);

      const easeQ = (t) => t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
      const orbitKey = (i, mobile) => {
        const s = mobile ? 0.72 : 1.0;
        return {
          yaw: (i * 0.245 + Math.sin(i * 0.82) * 0.058) * s,
          pitch: (Math.sin(i * 0.94) * 0.142 + Math.sin(i * 1.76) * 0.033) * s,
          roll: (Math.sin(i * 1.24) * 0.164 - Math.sin(i * 0.68) * 0.045) * s,
          x: Math.sin(i * 0.94) * 5.2 * s,
          y: Math.sin(i * 1.17) * 2.9 * s,
          z: Math.sin(i * 0.76) * 3.7 * s
        };
      };

      function samplePose(section, morphOverride, mobile, reduced) {
        const s = reduced ? 0.0 : THREE.MathUtils.clamp(Number.isFinite(section) ? section : 0.0, 0.0, 64.0);
        const i = Math.floor(s);
        const phase = s - i;
        const t = easeQ(THREE.MathUtils.clamp((phase - 0.06) / 0.88, 0.0, 1.0));
        const a = orbitKey(i, mobile);
        const b = orbitKey(i + 1, mobile);
        const out = {
          yaw: THREE.MathUtils.lerp(a.yaw, b.yaw, t),
          pitch: THREE.MathUtils.lerp(a.pitch, b.pitch, t),
          roll: THREE.MathUtils.lerp(a.roll, b.roll, t),
          x: THREE.MathUtils.lerp(a.x, b.x, t),
          y: THREE.MathUtils.lerp(a.y, b.y, t),
          z: THREE.MathUtils.lerp(a.z, b.z, t)
        };
        if (!reduced) {
          const progress = morphOverride !== undefined ? morphOverride : phase;
          const arc = Math.pow(4.0 * progress * (1.0 - progress), 2.0) * (mobile ? 0.72 : 1.0);
          const bank = Math.cos(i * 1.06 + 0.36) >= 0 ? 1 : -1;
          const side = Math.sign(b.x - a.x) || bank;
          out.roll += bank * 0.135 * arc;
          out.pitch -= 0.105 * arc;
          out.x += side * 2.85 * arc;
          out.y += 1.95 * arc;
          out.z += 6.6 * arc;
        }
        return out;
      }

      const trailEuler = new THREE.Euler();
      const trailPos = new THREE.Vector3();

      function update(section, elapsed, morph, mouseX, mouseY, reduced, dirSign = 1.0) {
        const isMobile = window.innerWidth < 768;
        geo.setDrawRange(0, isMobile ? STAR_COUNTS.mobile : STAR_COUNTS.desktop);
        uniforms.uTime.value = reduced ? 0.0 : elapsed;
        uniforms.uFraming.value = isMobile ? THREE.MathUtils.clamp((camera.aspect || 1) / 0.72, 0.62, 1.0) : 1.0;

        const pose = samplePose(section, morph, isMobile, reduced);
        const subtleDriftYaw = reduced ? 0.0 : elapsed * 0.0045 + mouseX * 0.022;
        const subtleDriftPitch = reduced ? 0.0 : -mouseY * 0.016;
        points.rotation.set(pose.pitch + subtleDriftPitch, pose.yaw + subtleDriftYaw, pose.roll);
        points.position.set(0, 0, 0);
        uniforms.uTravel.value.set(pose.x, pose.y, pose.z);
        uniforms.uNearOrbit.value = pose.yaw * 0.11;

        const env = reduced ? 0.0 : Math.pow(4.0 * morph * (1.0 - morph), 2.0) * (isMobile ? 0.76 : 1.0);
        uniforms.uFlight.value = env;
        if (env > 0.01) {
          const stepDelta = 0.024 * (dirSign >= 0 ? 1 : -1);
          const trailPose = samplePose(Math.max(0.0, section + stepDelta), THREE.MathUtils.clamp(morph + stepDelta, 0, 1), isMobile, false);
          trailEuler.set(trailPose.pitch + subtleDriftPitch, trailPose.yaw + subtleDriftYaw, trailPose.roll);
          trailPos.set(trailPose.x, trailPose.y, trailPose.z);
          uniforms.uTrailModel.value.makeRotationFromEuler(trailEuler);
          uniforms.uTrailTravel.value.copy(trailPos);
          uniforms.uTrailOrbit.value = trailPose.yaw * 0.11;
          uniforms.uViewport.value.set(window.innerWidth, window.innerHeight);
        }
        return env;
      }

      return { points, mat, uniforms, update };
    })();

    const proxyMesh = new THREE.Mesh(
      new THREE.SphereGeometry(2.35, 20, 20),
      new THREE.MeshBasicMaterial({ visible: false })
    );
    heroGroup.add(proxyMesh);

    // HDR EffectComposer + Refined Selective Bloom + Cinematic Optics
    const renderTarget = new THREE.WebGLRenderTarget(
      window.innerWidth * pixelRatio,
      window.innerHeight * pixelRatio,
      { type: THREE.HalfFloatType, samples: 4 }
    );
    const composer = new EffectComposer(renderer, renderTarget);
    composer.addPass(new RenderPass(scene, camera));

    const bloomPass = new UnrealBloomPass(
      new THREE.Vector2(window.innerWidth, window.innerHeight),
      0.34,
      0.30,
      0.88
    );
    composer.addPass(bloomPass);

    const cinematicPass = new ShaderPass({
      uniforms: { tDiffuse: { value: null }, uTime: { value: 0.0 } },
      vertexShader: /* glsl */ `
        varying vec2 vUv;
        void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }
      `,
      fragmentShader: /* glsl */ `
        precision highp float;
        uniform sampler2D tDiffuse;
        uniform float uTime;
        varying vec2 vUv;
        float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123); }
        void main() {
          vec2 c = vUv - 0.5;
          float d = length(c);
          vec2 ca = c * d * 0.0018;
          vec3 col = vec3(
            texture2D(tDiffuse, vUv + ca).r,
            texture2D(tDiffuse, vUv).g,
            texture2D(tDiffuse, vUv - ca).b
          );
          col *= mix(0.74, 1.0, smoothstep(1.22, 0.36, d));
          col += (hash(vUv * 800.0 + fract(uTime)) - 0.5) * 0.007;
          gl_FragColor = vec4(max(col, 0.0), 1.0);
        }
      `
    });
    composer.addPass(cinematicPass);
    composer.addPass(new OutputPass());

    // =========================================================================
    // 5. DYNAMIC PAGE RENDERER & SPA ROUTER
    // =========================================================================
    document.documentElement.classList.add('js');

    const pageRoot = document.getElementById('page-root');
    const scrollNavInner = document.getElementById('scroll-nav-inner');
    const activeModelBadge = document.getElementById('active-model-badge');
    let currentActiveLabel = 'POWER Core';
    function setActiveModelLabel(label) {
      currentActiveLabel = label || '';
      if (activeModelBadge) activeModelBadge.textContent = currentActiveLabel;
    }
    let pendingQuote = null; // { area, item } passed from product/solution pages -> Contacto form
    let routeMorph = null;   // { fromModel, toModel, elapsedSec, duration, fromSide, fromPos, fromScale, fromRotX, fromRotY }
    let routeSwapTimer = null;
    let hasBootedRoute = false;
    const mobileMenu = document.getElementById('mobile-menu');
    const mobileMenuBtn = document.getElementById('mobile-menu-btn');
    const toastBox = document.getElementById('toast-box');
    const toastText = document.getElementById('toast-text');

    const ARROW_ICON = `<svg aria-hidden="true" class="w-4 h-4 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><line x1="5" y1="12" x2="19" y2="12"></line><polyline points="12 5 19 12 12 19"></polyline></svg>`;

    let toastTimer = null;
    function showToast(msg) {
      toastText.textContent = msg;
      toastBox.classList.remove('opacity-0', 'translate-y-2');
      toastBox.classList.add('opacity-100', 'translate-y-0');
      clearTimeout(toastTimer);
      toastTimer = setTimeout(() => {
        toastBox.classList.add('opacity-0', 'translate-y-2');
        toastBox.classList.remove('opacity-100', 'translate-y-0');
      }, 3600);
    }

    let currentRouteId = 'home';
    let currentSections = [];
    let stageButtons = [];
    let scrollProgressBar = null;
    let targetScrollStage = 0.0;
    let currentScrollStage = 0.0;
    let activeStageIdx = 0;

    const TYPOGRAPHY_SKIP_WORDS = new Set([
      'a', 'al', 'ante', 'bajo', 'cada', 'como', 'cómo', 'con', 'cualquier', 'de', 'del', 'desde', 'diez', 'dos',
      'el', 'en', 'entre', 'esa', 'ese', 'esta', 'este', 'hacia', 'hasta', 'la', 'las', 'lo', 'los', 'más', 'mi',
      'nuestra', 'nuestro', 'o', 'para', 'pero', 'por', 'que', 'qué', 'se', 'sin', 'sobre', 'sola', 'solo', 'su',
      'sus', 'toda', 'todas', 'todo', 'todos', 'tres', 'tu', 'tus', 'un', 'una', 'unas', 'uno', 'unos', 'y', 'ya', 'Ω'
    ]);

    const SEMANTIC_IMPACT_WORDS = new Set([
      'acción', 'capacidades', 'multimarca', 'fabricación', 'autogestión', 'implementación', 'necesitás',
      'verificable', 'confían', 'industrial', 'transacción', 'transaccionales', 'recaudación', 'biométrico',
      'fronteras', 'tarjetas', 'lockers', 'antivandálica', 'despliegue', 'ingeniería', 'nacional', 'campo',
      'durar', 'argentina', 'ushuaia', 'laboratorio', 'resolver', 'primera', 'tecnología', 'responde',
      'precisión', 'mecanizado', 'seriado', 'durables', 'especificación', 'requerimiento', 'instantánea',
      'integrados', 'escalá', 'recomendación', 'sector', 'salud', 'migratorio', 'inteligentes', 'banca',
      'industria', 'fabril', 'instalación', 'proyecto', 'continuidad', 'consulta', 'país', 'integrales',
      'desplegar', 'power', 'omega', 'cajeros', 'propios', 'propia', 'preventivo', 'respaldo', 'periféricos',
      'solución', 'soluciones', 'beneficios', 'operatoria', 'alcance', 'hardware', 'arquitectura', 'integración',
      'contactless', 'comprobantes', 'electrónica', 'conversación', 'clara', 'plan', 'techo', 'planta', 'real', 'simple'
    ]);

    function decorateTypographyHeading(value, emphasisClass, preferredWord = null) {
      const raw = String(value);
      const tokenRe = /[\p{L}\p{N}]+(?:-[\p{L}\p{N}]+)*/gu;
      const matches = [...raw.matchAll(tokenRe)];
      if (matches.length < 2) return raw;

      let chosen = null;
      if (preferredWord) {
        const target = preferredWord.toLocaleLowerCase('es');
        chosen = matches.find((m) => m[0].toLocaleLowerCase('es') === target) || null;
      }
      if (!chosen) {
        let bestScore = -1;
        matches.forEach((m, idx) => {
          const w = m[0];
          const low = w.toLocaleLowerCase('es');
          if (TYPOGRAPHY_SKIP_WORDS.has(low) || /^\d+$/.test(low) || low.length < 3) return;
          let score = w.length * 1.15;
          if (SEMANTIC_IMPACT_WORDS.has(low)) score += 28;
          // Slightly favor climactic middle/end anchor words over generic lead words
          if (idx > 0) score += 4.5;
          if (idx === matches.length - 1) score += 3.5;
          if (low === 'power' && matches.length > 2) score -= 8;
          if (score > bestScore) {
            bestScore = score;
            chosen = m;
          }
        });
      }
      if (!chosen) return raw;
      const start = chosen.index;
      const end = start + chosen[0].length;
      return `${raw.slice(0, start)}<span class="${emphasisClass}">${chosen[0]}</span>${raw.slice(end)}`;
    }

    let activeHomePhotoSlug = HOME_FEATURED_OMEGA[0];
    let activeEquiposSlug = OMEGA_PRODUCTS[0].slug;
    let activeEquiposFilter = 'all';
    let homePhotoSwap = null;

    const PREV_ICON = `<svg aria-hidden="true" class="w-4 h-4 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><line x1="19" y1="12" x2="5" y2="12"></line><polyline points="12 19 5 12 12 5"></polyline></svg>`;
    const CHEV_LEFT_ICON = `<svg aria-hidden="true" class="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="15 18 9 12 15 6"></polyline></svg>`;
    const CHEV_RIGHT_ICON = `<svg aria-hidden="true" class="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"></polyline></svg>`;

    function getShortModelLabel(title) {
      if (/video teller/i.test(title)) return 'VTM';
      if (/cajero express/i.test(title)) return 'Express';
      return title.replace(/^Omega\s+/i, '').replace(/^GRG\s+/i, '').replace(/\s*\(3 en 1\)/i, '');
    }

    function renderEquiposSpecsHTML(prod) {
      const rows = [
        { k: 'Formato', v: prod.installFormat },
        { k: 'Interfaz', v: prod.specs[0] || prod.thesis },
        { k: 'Arquitectura', v: prod.specs[1] || prod.category },
        { k: 'Periféricos', v: prod.specs[2] || prod.uses }
      ];
      return rows.map((r) => `
        <li>
          <span class="power-hw-spec-k">${r.k}</span>
          <span class="power-hw-spec-v">${r.v}</span>
        </li>
      `).join('');
    }

    function renderEquiposStageHTML(prod) {
      const idx = Math.max(0, OMEGA_PRODUCTS.findIndex((p) => p.slug === prod.slug));
      const numStr = String(idx + 1).padStart(2, '0');
      const totalStr = String(OMEGA_PRODUCTS.length).padStart(2, '0');
      const countByCat = (key) => OMEGA_PRODUCTS.filter((p) => p.filterKey === key).length;
      return `
        <div class="power-hw-stage pointer-events-auto">
          <div class="power-hw-topbar">
            <div class="power-hw-brand">
              <span class="power-hw-brand__label">Equipos POWER</span>
              <span id="eq-stage-counter" class="power-hw-brand__counter font-mono-tech">${numStr} / ${totalStr}</span>
            </div>
            <div class="power-eq-filters" role="tablist" aria-label="Filtrar equipos y cajeros">
              <button type="button" data-eq-filter="all" class="active">Todos (${OMEGA_PRODUCTS.length})</button>
              <button type="button" data-eq-filter="autogestion">Autogestión (${countByCat('autogestion')})</button>
              <button type="button" data-eq-filter="efectivo">Cobro (${countByCat('efectivo')})</button>
              <button type="button" data-eq-filter="identificacion">Identificación (${countByCat('identificacion')})</button>
              <button type="button" data-eq-filter="cajeros">Cajeros (${countByCat('cajeros')})</button>
            </div>
          </div>

          <div class="power-hw-arena">
            <div class="power-hw-info power-swap-block space-y-3 lg:space-y-4 mobile-readability-scrim">
              <div id="eq-stage-cat" class="text-xs font-semibold text-[#ffad79]">${prod.category}</div>
              <h2 id="eq-stage-title" class="power-heading power-heading--section text-[#eeeff1]">${prod.title}</h2>
              <p id="eq-stage-thesis" class="text-sm sm:text-base text-[#eeeff1] font-medium leading-snug">${prod.thesis}</p>
              <p id="eq-stage-desc" class="power-hw-desc text-sm text-[#a7a7ad] leading-relaxed">${prod.summary}</p>
              <div class="power-chapter-actions pt-1">
                <button id="eq-stage-detail-btn" type="button" data-route="equipo-${prod.slug}" class="power-cta">
                  <span>Abrir ficha ${prod.title}</span>
                </button>
                <button id="eq-stage-zoom-btn" type="button" data-lightbox-slug="${prod.slug}" class="power-editorial-link">
                  <span>Ampliar vista</span>${ARROW_ICON}
                </button>
              </div>
            </div>

            <div class="power-hw-center" data-swipe-stage="equipos">
              <button type="button" data-eq-step="-1" class="power-stage-nav power-stage-nav--prev lg:hidden" aria-label="Modelo anterior">${CHEV_LEFT_ICON}</button>
              <button type="button" data-eq-step="1" class="power-stage-nav power-stage-nav--next lg:hidden" aria-label="Siguiente modelo">${CHEV_RIGHT_ICON}</button>
            </div>

            <div class="power-hw-aside power-swap-block mobile-readability-scrim">
              <ul id="eq-stage-specs" class="power-hw-specs">
                ${renderEquiposSpecsHTML(prod)}
              </ul>
              <div class="power-hw-stepper">
                <button type="button" data-eq-step="-1" class="power-hw-step-btn">
                  ${PREV_ICON}<span>Anterior</span>
                </button>
                <button type="button" data-eq-step="1" class="power-hw-step-btn">
                  <span>Siguiente</span>${ARROW_ICON}
                </button>
              </div>
            </div>
          </div>

          <div class="power-hw-dock-wrap">
            <div id="eq-stage-dock" class="power-hw-dock" role="tablist" aria-label="Seleccionar modelo Omega">
              ${OMEGA_PRODUCTS.map((p, i) => `
                <button
                  type="button"
                  role="tab"
                  aria-selected="${i === 0 ? 'true' : 'false'}"
                  data-eq-select="${p.slug}"
                  data-eq-cat="${p.filterKey}"
                  class="${i === 0 ? 'active' : ''}"
                  title="${p.title} — ${p.thesis}"
                >
                  ${getShortModelLabel(p.title)}
                </button>
              `).join('')}
            </div>
          </div>
        </div>
      `;
    }

    function renderOfficesHTML() {
      return `
        <div class="power-offices mx-auto">
          <div class="power-office">
            <h3>Sede</h3>
            <div class="power-office__main">Buenos Aires</div>
            <p class="power-office__sub">Grito de Asencio 3544<br>Ciudad Autónoma de Buenos Aires</p>
          </div>
          <div class="power-office">
            <h3>Teléfono</h3>
            <div class="power-office__main"><a href="tel:+5491152779500">+54 9 11 5277-9500</a></div>
            <p class="power-office__sub">Atención comercial y soporte</p>
          </div>
          <div class="power-office">
            <h3>WhatsApp</h3>
            <div class="power-office__main"><a href="https://wa.me/5491128252850" target="_blank" rel="noopener noreferrer">+54 9 11 2825-2850</a></div>
            <p class="power-office__sub">Consulta directa con POWER</p>
          </div>
          <div class="power-office">
            <h3>Correo</h3>
            <div class="power-office__main"><a href="mailto:info@pc-sa.com.ar">info@pc-sa.com.ar</a></div>
            <p class="power-office__sub">Help Desk TITANIUM, ISO 9001</p>
          </div>
        </div>
      `;
    }

    function renderSectionHTML(sec, idx) {
      const isHero = idx === 0;
      const isCenter = sec.side === 'center';
      const isRightObj = sec.side === 'right';

      const wordCount = String(sec.heading || '').trim().split(/\s+/).filter(Boolean).length;
      const isLongEditorial = !isHero && !sec.textStage && wordCount >= 6;
      const headingTypeClass = isHero
        ? 'power-heading--hero'
        : (isLongEditorial ? 'power-heading--editorial' : 'power-heading--section');
      const headingMarkup = decorateTypographyHeading(sec.heading, 'power-heading-outline', sec.accentWord || null);
      const headingTag = sec.textStage
        ? `<h2 class="sr-only">${sec.heading}</h2>`
        : isHero
          ? `<h1 class="power-heading ${headingTypeClass} text-[#eeeff1]">${headingMarkup}</h1>`
          : `<h2 class="power-heading ${headingTypeClass} text-[#eeeff1]">${headingMarkup}</h2>`;

      // Context label ONLY on specific solution / product detail heroes
      const contextHTML = sec.contextLabel
        ? `<div class="text-xs sm:text-sm font-semibold text-[#ffad79]">${sec.contextLabel}</div>`
        : '';

      const strengthsHTML = sec.strengths ? `
        <div class="power-strength-list">
          ${sec.strengths.map((row) => `
            <button type="button" data-route="${row.route}" class="power-strength-row">
              <div class="power-strength-row__head">
                <span>${row.title}</span>
                ${ARROW_ICON}
              </div>
              <p class="power-strength-row__desc">${row.desc}</p>
            </button>
          `).join('')}
        </div>
      ` : '';

      const clientRosterHTML = sec.clientRoster ? `
        <div class="power-client-roster mx-auto">
          ${sec.clientRoster.map((c) => `
            <div class="power-client-item">
              <span class="power-client-name ${c.outline ? 'power-client-name--outline' : ''}">${c.name}</span>
              <span class="power-client-sector">${c.sector}</span>
            </div>
          `).join('')}
        </div>
      ` : '';

      const factsHTML = sec.facts ? `
        <div class="power-facts-row">
          ${sec.facts.map((f) => `
            <div>
              <span class="power-fact-val">${f.value}</span>
              <span class="power-fact-lbl">${f.label}</span>
            </div>
          `).join('')}
        </div>
      ` : '';

      const storyListHTML = sec.storyList ? `
        <ul class="power-story-list">
          ${sec.storyList.map((item) => `<li>${item}</li>`).join('')}
        </ul>
      ` : '';

      const inlineMetaHTML = sec.inlineMeta ? `
        <div class="power-inline-meta ${isCenter ? 'justify-center' : ''}">
          ${sec.inlineMeta.map((m) => `<span>${m}</span>`).join('')}
        </div>
      ` : '';

      const homePhotoShowcaseHTML = sec.homePhotoShowcase ? (() => {
        const featured = sec.homePhotoShowcase
          .map((slug) => OMEGA_PRODUCTS.find((p) => p.slug === slug))
          .filter(Boolean);
        const first = featured[0] || OMEGA_PRODUCTS[0];
        return `
          <div class="power-home-stage-mobile lg:hidden" data-swipe-stage="home">
            <button type="button" data-home-photo-step="-1" class="power-stage-nav power-stage-nav--prev" aria-label="Equipo anterior">${CHEV_LEFT_ICON}</button>
            <button type="button" data-home-photo-step="1" class="power-stage-nav power-stage-nav--next" aria-label="Siguiente equipo">${CHEV_RIGHT_ICON}</button>
          </div>
          <div class="power-home-showcase-body mobile-readability-scrim flex flex-col gap-3 lg:gap-4">
            <div class="power-home-showcase-meta power-swap-block space-y-2.5 lg:space-y-4">
              <div class="text-xs font-semibold text-[#ffad79]">Línea Omega — Hardware propio</div>
              <h2 id="home-photo-title" class="power-heading power-heading--section text-[#eeeff1]">${first.title}</h2>
              <p id="home-photo-thesis" class="text-sm sm:text-lg text-[#eeeff1] font-medium">${first.thesis}</p>
              <p id="home-photo-desc" class="power-copy power-home-showcase-desc">${first.summary}</p>
              <div class="power-chapter-actions">
                <button id="home-photo-detail-btn" type="button" data-route="equipo-${first.slug}" class="power-cta">
                  <span>Ver ficha ${first.title}</span>
                </button>
                <button type="button" data-route="equipos" class="power-editorial-link">
                  <span>Explorar los ${OMEGA_PRODUCTS.length} equipos</span>${ARROW_ICON}
                </button>
                <button id="home-photo-zoom-btn" type="button" data-lightbox-slug="${first.slug}" class="power-editorial-link">
                  <span>Ampliar</span>${ARROW_ICON}
                </button>
              </div>
            </div>
            <div class="power-photo-switch" role="tablist" aria-label="Cambiar modelo Omega en 3D">
              ${featured.map((p, i) => `
                <button
                  type="button"
                  role="tab"
                  aria-selected="${i === 0 ? 'true' : 'false'}"
                  data-home-photo-slug="${p.slug}"
                  class="${i === 0 ? 'active' : ''}"
                >
                  ${p.title}
                </button>
              `).join('')}
            </div>
          </div>
        `;
      })() : '';

      const bulletsHTML = sec.bullets ? `
        <ul class="power-story-list">
          ${sec.bullets.map((b) => `<li>${b}</li>`).join('')}
        </ul>
      ` : '';

      const citiesHTML = sec.showCities ? `
        <div class="power-inline-meta justify-center max-w-4xl mx-auto">
          ${ARG_CITIES.map((c) => `<span>${c.name}</span>`).join('')}
        </div>
      ` : '';

      const equipmentBrowserHTML = '';

      const solutionTableHTML = sec.solutionTable ? `
        <ul class="power-omega-results pt-3">
          ${OMEGA_SOLUTIONS.map((s) => `
            <li>
              <button type="button" data-route="solucion-${s.slug}">
                <span class="power-omega-results__name">${s.title}</span>
                <span>
                  <span class="power-omega-results__tag">${s.tag}</span>
                  <span class="power-omega-results__desc">${s.summary}</span>
                </span>
                <span class="power-omega-results__scope">${s.scope}</span>
                <span class="power-omega-results__arrow">${ARROW_ICON}</span>
              </button>
            </li>
          `).join('')}
        </ul>
      ` : '';

      const flowStepsHTML = sec.flowSteps ? `
        <ol class="power-workflow">
          ${sec.flowSteps.map((st) => `
            <li>
              <span class="power-workflow__num">0${st.num}</span>
              <div>
                <div class="text-sm font-semibold text-[#eeeff1]">${st.title}</div>
                <p class="text-xs sm:text-sm text-[#a7a7ad] mt-1 leading-relaxed">${st.desc}</p>
              </div>
            </li>
          `).join('')}
        </ol>
      ` : '';

      const clientWallHTML = sec.clientWall ? `
        <div class="pt-4 w-full max-w-5xl mx-auto">
          <div class="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-6 gap-2.5">
            ${POWER_CLIENTS.map(([file, name]) => `
              <div class="power-client-tile" title="${name}">
                <img src="./assets/clients/${file}" alt="${name}" loading="lazy" decoding="async" />
              </div>
            `).join('')}
          </div>
        </div>
      ` : '';

      const editorialGridHTML = sec.editorialGrid ? `
        <div class="grid grid-cols-1 md:grid-cols-3 gap-7 pt-5 w-full">
          ${sec.editorialGrid.map((item) => `
            <figure class="power-editorial-fig">
              <div class="power-editorial-fig__media">
                <img src="${item.image}" alt="${item.alt}" loading="lazy" decoding="async" />
              </div>
              <figcaption class="power-editorial-fig__body">
                <div class="text-xs text-[#ffad79] font-medium">${item.tag}</div>
                <h3 class="power-heading text-xl text-[#eeeff1] mt-1.5">${item.title}</h3>
                <p class="text-xs sm:text-sm text-[#a7a7ad] mt-2 leading-relaxed">${item.desc}</p>
              </figcaption>
            </figure>
          `).join('')}
        </div>
      ` : '';

      const relatedProductsHTML = sec.relatedProducts ? `
        <div class="pt-6 w-full max-w-5xl mx-auto text-left">
          <div class="text-xs font-semibold text-[#a7a7ad] mb-3">Otros modelos de la línea Omega</div>
          <div class="power-related-grid">
            ${OMEGA_PRODUCTS.filter((p) => p.slug !== sec.relatedProducts).slice(0, 4).map((p) => `
              <button type="button" data-route="equipo-${p.slug}" class="power-related-item group">
                <img src="${p.image}" alt="${p.imageAlt}" loading="lazy" decoding="async" />
                <span class="text-xs text-[#ffad79] truncate">${p.installFormat}</span>
                <span class="power-heading text-xl text-[#eeeff1] mt-0.5 group-hover:text-[#ffad79] transition-colors">${p.title}</span>
              </button>
            `).join('')}
          </div>
        </div>
      ` : '';

      const contactChannelsHTML = sec.contactChannels ? `
        <div class="power-contact-channels">
          <a href="tel:+5491152779500" class="power-contact-channel">
            <span class="power-contact-channel__kicker">Mesa comercial y soporte</span>
            <span class="power-contact-channel__val font-mono-tech">+54 9 11 5277-9500</span>
            ${ARROW_ICON}
          </a>
          <a href="https://wa.me/5491128252850?text=Hola%20POWER%2C%20necesito%20asesoramiento%20t%C3%A9cnico." target="_blank" rel="noopener noreferrer" class="power-contact-channel">
            <span class="power-contact-channel__kicker">WhatsApp directo</span>
            <span class="power-contact-channel__val font-mono-tech">+54 9 11 2825-2850</span>
            ${ARROW_ICON}
          </a>
          <a href="mailto:info@pc-sa.com.ar" class="power-contact-channel">
            <span class="power-contact-channel__kicker">Correo técnico</span>
            <span class="power-contact-channel__val">info@pc-sa.com.ar</span>
            ${ARROW_ICON}
          </a>
        </div>
      ` : '';

      const specCalloutsHTML = sec.specCallouts ? `
        <div class="power-spec-callouts" data-spec-callouts>
          <div class="power-spec-tabs" role="tablist" aria-label="Subsistemas del equipo">
            ${sec.specCallouts.map((c, i) => `
              <button
                type="button"
                role="tab"
                aria-selected="${i === 0 ? 'true' : 'false'}"
                data-spec-tab="${i}"
                data-spec-val="${c.val.replace(/"/g, '&quot;')}"
                data-spec-sub="${c.sub.replace(/"/g, '&quot;')}"
                class="${i === 0 ? 'active' : ''}"
              >${c.tab}</button>
            `).join('')}
          </div>
          <div class="power-spec-panel power-swap-block" data-spec-panel>
            <div class="power-spec-panel__val">${sec.specCallouts[0].val}</div>
            <div class="power-spec-panel__sub">${sec.specCallouts[0].sub}</div>
          </div>
        </div>
      ` : '';

      const contactFormHTML = sec.contactForm ? `
        <div id="power-contact-wrap">
          <div id="power-quote-chip-slot" class="mb-3"></div>
          <form id="power-contact-form" class="power-open-form">
            <div class="power-open-form__full">
              <span class="power-form-group-label">Área de consulta</span>
              <div class="power-area-tabs" role="radiogroup" aria-label="Área de consulta">
                <button type="button" role="radio" aria-checked="true" data-contact-area="Servicio Técnico Nacional (ISO 9001)" class="active">Servicio técnico</button>
                <button type="button" role="radio" aria-checked="false" data-contact-area="Ingeniería y Fabricación">Ingeniería</button>
                <button type="button" role="radio" aria-checked="false" data-contact-area="Equipos Omega y Cajeros">Equipos y cajeros</button>
                <button type="button" role="radio" aria-checked="false" data-contact-area="Soluciones Ω">Soluciones Ω</button>
                <button type="button" role="radio" aria-checked="false" data-contact-area="Proyecto Llave en Mano">Proyectos</button>
              </div>
              <input id="cf-area" name="area" type="hidden" value="Servicio Técnico Nacional (ISO 9001)" />
            </div>
            <div>
              <label for="cf-name">Nombre y empresa</label>
              <input id="cf-name" name="name" type="text" required placeholder="Ej. Laura Gómez — Banco Sur" />
            </div>
            <div>
              <label for="cf-email">Correo corporativo</label>
              <input id="cf-email" name="email" type="email" required placeholder="nombre@empresa.com.ar" />
            </div>
            <div>
              <label for="cf-phone">Teléfono o WhatsApp</label>
              <input id="cf-phone" name="phone" type="tel" placeholder="+54 9 11 ..." />
            </div>
            <div>
              <label for="cf-city">Ciudad o provincia</label>
              <input id="cf-city" name="city" type="text" placeholder="Ej. CABA, Córdoba, Mendoza" />
            </div>
            <div class="power-open-form__full">
              <label for="cf-msg">Detalle de operación</label>
              <textarea id="cf-msg" name="message" rows="3" required placeholder="Cantidad de sitios, modelos de equipos o requerimiento técnico..."></textarea>
            </div>
            <div class="power-open-form__full power-chapter-actions">
              <button type="submit" class="power-cta">Preparar solicitud técnica</button>
              <a href="https://wa.me/5491128252850?text=Hola%20POWER%2C%20quiero%20realizar%20una%20consulta%20t%C3%A9cnica." target="_blank" rel="noopener noreferrer" class="power-editorial-link">
                <span>Escribir por WhatsApp</span>${ARROW_ICON}
              </a>
            </div>
            <p class="power-open-form__full text-xs text-[#87888d]">Genera el resumen técnico para enviar directo por correo (info@pc-sa.com.ar) o WhatsApp sin perder tus datos.</p>
          </form>
          <div id="power-form-receipt" class="power-form-receipt hidden"></div>
        </div>
      ` : '';

      const officesHTML = sec.showOffices ? renderOfficesHTML() : '';

      const actionsHTML = (sec.cta || sec.quoteCta || sec.secondaryCta || sec.secondaryLink || sec.secondaryAction || sec.lightboxSlug || sec.scrollCta || sec.scrollSecondary) ? `
        <div class="power-chapter-actions ${isCenter ? 'justify-center' : ''}">
          ${sec.cta ? `<button type="button" data-route="${sec.cta.route}" class="power-cta"><span>${sec.cta.label}</span></button>` : ''}
          ${sec.quoteCta ? `<button type="button" data-quote-area="${sec.quoteCta.area}" data-quote-item="${sec.quoteCta.item}" class="power-cta"><span>${sec.quoteCta.label}</span></button>` : ''}
          ${sec.scrollCta ? `<button type="button" data-scroll-to="${sec.scrollCta.target}" class="power-cta"><span>${sec.scrollCta.label}</span></button>` : ''}
          ${sec.secondaryLink ? `<button type="button" data-route="${sec.secondaryLink.route}" class="power-editorial-link"><span>${sec.secondaryLink.label}</span>${ARROW_ICON}</button>` : ''}
          ${sec.scrollSecondary ? `<button type="button" data-scroll-to="${sec.scrollSecondary.target}" class="power-editorial-link"><span>${sec.scrollSecondary.label}</span>${ARROW_ICON}</button>` : ''}
          ${sec.secondaryCta ? `<button type="button" data-route="${sec.secondaryCta.route}" class="power-editorial-link"><span>${sec.secondaryCta.label}</span>${ARROW_ICON}</button>` : ''}
          ${sec.secondaryAction ? `<button type="button" data-action="pulse" class="power-editorial-link"><span>${sec.secondaryAction.label}</span>${ARROW_ICON}</button>` : ''}
          ${sec.lightboxSlug ? `<button type="button" data-lightbox-slug="${sec.lightboxSlug}" class="power-editorial-link"><span>Ampliar vista</span>${ARROW_ICON}</button>` : ''}
        </div>
      ` : '';

      if (sec.equiposStage) {
        return `
          <section id="sec-${sec.id}" class="reveal-section power-section--stage min-h-[100dvh] flex items-stretch pt-20 pb-6 px-5 sm:px-10">
            ${renderEquiposStageHTML(OMEGA_PRODUCTS[0])}
          </section>
        `;
      }

      if (isCenter) {
        const hasHeavyGrid = Boolean(sec.solutionTable || sec.clientWall || sec.editorialGrid);
        if (sec.textStage) {
          // Real crisp vector DOM <h2> dissolves pixel-for-pixel into 30,000 particles on scroll and reassembles cleanly on arrival
          return `
            <section id="sec-${sec.id}" class="reveal-section power-section--center min-h-[100dvh] flex flex-col justify-center items-center py-24 px-6 sm:px-10">
              <div class="w-full max-w-[1080px] mx-auto pointer-events-auto">
                <div class="power-client-head">
                  <h2 id="particle-text-target" class="power-particle-title">
                    <span>Clientes</span>
                    <span>que</span>
                    <span class="power-heading-outline">confían.</span>
                  </h2>
                  <div class="power-client-side reveal-item">
                    <p class="power-copy">${sec.lead}</p>
                    ${actionsHTML}
                  </div>
                </div>
                <div class="reveal-item" data-delay="1">
                  ${clientRosterHTML}
                </div>
              </div>
            </section>
          `;
        }
        return `
          <section id="sec-${sec.id}" class="reveal-section power-section--center ${isHero ? 'is-hero' : ''} min-h-[100dvh] flex flex-col justify-between items-center text-center pt-28 pb-20 px-6 sm:px-10">
            ${hasHeavyGrid ? `
              <div class="max-w-3xl mx-auto space-y-3 pointer-events-auto reveal-item">
                ${contextHTML}
                ${headingTag}
                <p class="power-copy mx-auto">${sec.lead}</p>
              </div>
              <div class="h-6 sm:h-8"></div>
            ` : `
              <div class="power-globe-spacer flex-1 min-h-[36dvh]"></div>
              <div class="max-w-3xl mx-auto space-y-3 pointer-events-auto reveal-item">
                ${contextHTML}
                ${headingTag}
                <p class="power-copy mx-auto">${sec.lead}</p>
              </div>
            `}
            <div class="max-w-6xl mx-auto w-full pointer-events-auto space-y-5 pt-4 reveal-item" data-delay="1">
              ${equipmentBrowserHTML}
              ${solutionTableHTML}
              ${citiesHTML}
              ${clientWallHTML}
              ${editorialGridHTML}
              ${actionsHTML}
              ${officesHTML}
              ${relatedProductsHTML}
            </div>
          </section>
        `;
      }

      let visualStageHTML = '';
      if (sec.editorialMedia) {
        const em = sec.editorialMedia;
        visualStageHTML = `
          <div class="lg:col-span-6 pointer-events-auto reveal-item" data-delay="2">
            <figure class="power-editorial-fig">
              <div class="power-editorial-fig__media">
                <img src="${em.image}" alt="${em.alt}" loading="lazy" decoding="async" />
              </div>
              <figcaption class="power-editorial-fig__body flex items-center justify-between gap-4">
                <span class="text-xs text-[#d6d7dc]">${em.title}</span>
                <span class="text-xs text-[#ffad79] shrink-0">${em.tag}</span>
              </figcaption>
            </figure>
          </div>
        `;
      }

      const isSingleProductHero = Boolean(sec.photoSlug && !sec.homePhotoShowcase && !sec.equiposStage);
      const textBlock = sec.homePhotoShowcase
        ? `<div class="lg:col-span-6 pointer-events-auto reveal-item lg:pr-8">${homePhotoShowcaseHTML}</div>`
        : isSingleProductHero
          ? `
            <div class="lg:col-span-6 pointer-events-auto reveal-item ${isRightObj ? 'lg:pr-8' : 'lg:pl-8 xl:pl-10'}">
              <div class="power-product-stage-mobile lg:hidden" aria-hidden="true"></div>
              <div class="power-product-detail-body space-y-4 lg:space-y-5 mobile-readability-scrim">
                ${contextHTML}
                ${headingTag}
                <p class="power-copy">${sec.lead}</p>
                ${specCalloutsHTML}
                ${actionsHTML}
              </div>
            </div>
          `
          : `
            <div class="lg:col-span-6 space-y-5 pointer-events-auto mobile-readability-scrim reveal-item ${isRightObj ? 'lg:pr-8' : 'lg:pl-8 xl:pl-10'}">
              ${contextHTML}
              ${headingTag}
              <p class="power-copy">${sec.lead}</p>
              ${strengthsHTML}
              ${factsHTML}
              ${storyListHTML}
              ${inlineMetaHTML}
              ${bulletsHTML}
              ${specCalloutsHTML}
              ${flowStepsHTML}
              ${contactChannelsHTML}
              ${contactFormHTML}
              ${actionsHTML}
            </div>
          `;
      const visualCol = visualStageHTML || `<div class="hidden lg:block lg:col-span-6"></div>`;

      return `
        <section id="sec-${sec.id}" class="reveal-section ${sec.contactForm ? 'power-section--form' : ''} ${isHero ? 'is-hero' : ''} min-h-[100dvh] flex items-center ${(sec.homePhotoShowcase || isSingleProductHero) ? 'pt-20 pb-20 lg:pt-24 lg:pb-24' : 'pt-24 pb-24'} px-5 sm:px-10">
          <div class="max-w-7xl mx-auto w-full grid grid-cols-1 lg:grid-cols-12 gap-8 lg:gap-6 items-center">
            ${isRightObj ? textBlock + visualCol : visualCol + textBlock}
          </div>
        </section>
      `;
    }

    function commitRouteMount(safeId, updateHash, opts = {}, prevVisual = null) {
      currentRouteId = safeId;
      const page = ALL_ROUTES[safeId];
      currentSections = page.sections;
      document.title = page.title;

      if (updateHash) {
        const nextHash = safeId === 'home' ? '#/' : `#/${safeId}`;
        if (window.location.hash !== nextHash) {
          history.replaceState(null, '', nextHash);
        }
      }

      mobileMenu.classList.add('hidden');
      if (mobileMenuBtn) mobileMenuBtn.setAttribute('aria-expanded', 'false');

      document.querySelectorAll('.nav-link').forEach((el) => {
        const r = el.dataset.route;
        const isActive = r === safeId || (r === 'soluciones' && safeId.startsWith('solucion-')) || (r === 'equipos' && safeId.startsWith('equipo-'));
        el.classList.toggle('active', isActive);
      });

      pageRoot.innerHTML = currentSections.map((sec, i) => renderSectionHTML(sec, i)).join('') + `
        <footer class="relative z-10 pointer-events-auto border-t border-white/10 py-8 px-6 sm:px-10 pb-24 sm:pb-12">
          <div class="max-w-7xl mx-auto flex flex-col md:flex-row items-start md:items-center justify-between gap-5 text-xs text-[#87888d]">
            <span>© POWER 2026 — Todos los derechos reservados</span>
            <div class="flex flex-wrap gap-x-6 gap-y-2 text-[#a7a7ad]">
              <button type="button" data-route="servicio-tecnico" class="hover:text-[#ffad79] cursor-pointer">Servicio técnico</button>
              <button type="button" data-route="ingenieria-fabricacion" class="hover:text-[#ffad79] cursor-pointer">Ingeniería</button>
              <button type="button" data-route="soluciones" class="hover:text-[#ffad79] cursor-pointer">Soluciones Ω</button>
              <button type="button" data-route="equipos" class="hover:text-[#ffad79] cursor-pointer">Equipos</button>
              <button type="button" data-route="proyectos" class="hover:text-[#ffad79] cursor-pointer">Proyectos</button>
              <button type="button" data-route="contacto" class="hover:text-[#ffad79] cursor-pointer">Contacto</button>
            </div>
            <button type="button" data-action="to-top" class="text-[#a7a7ad] hover:text-[#ffad79] font-semibold cursor-pointer">Volver arriba</button>
          </div>
        </footer>
      `;

      // Rebuild right-side vertical stage indicator
      scrollNavInner.innerHTML = `
        <div class="absolute right-[3px] top-1.5 bottom-1.5 w-[1px] bg-white/15 rounded-full overflow-hidden">
          <div id="scroll-progress-bar" class="w-full" style="height: 0%"></div>
        </div>
        ${currentSections.map((sec, idx) => `
          <button type="button" data-stage="${idx}" class="stage-btn ${idx === 0 ? 'active' : ''} group flex items-center gap-2 cursor-pointer text-right">
            <span class="stage-label hidden md:inline text-xs font-medium text-[#b5b7be] group-hover:text-[#eeeff1] transition-colors">
              ${sec.label}
            </span>
            <span class="stage-dot w-2 h-2 rounded-full bg-white/30 group-hover:bg-white/75"></span>
          </button>
        `).join('')}
      `;

      scrollProgressBar = document.getElementById('scroll-progress-bar');
      stageButtons = Array.from(scrollNavInner.querySelectorAll('.stage-btn'));
      stageButtons.forEach((btn) => {
        btn.addEventListener('click', () => {
          const idx = Number(btn.dataset.stage);
          if (scrollMode === 'chapters' && !prefersReducedMotion) {
            goToChapter(idx);
          } else {
            const el = document.getElementById(`sec-${currentSections[idx].id}`);
            if (el) el.scrollIntoView({ behavior: prefersReducedMotion ? 'instant' : 'smooth', block: 'start' });
          }
        });
      });

      // Bind Contacto form + interactive area tabs + prefilled quote context + in-page confirmation receipt
      const form = document.getElementById('power-contact-form');
      const receiptEl = document.getElementById('power-form-receipt');
      const chipSlot = document.getElementById('power-quote-chip-slot');
      if (form) {
        const areaInput = form.querySelector('#cf-area');
        const msgInput = form.querySelector('#cf-msg');
        const areaButtons = Array.from(form.querySelectorAll('[data-contact-area]'));
        const selectArea = (targetVal) => {
          if (areaInput) areaInput.value = targetVal;
          areaButtons.forEach((b) => {
            const active = b.dataset.contactArea === targetVal;
            b.classList.toggle('active', active);
            b.setAttribute('aria-checked', String(active));
          });
        };
        areaButtons.forEach((btn) => {
          btn.addEventListener('click', () => selectArea(btn.dataset.contactArea || 'Consulta general'));
        });

        // Apply prefilled model/solution context if coming from a product or solution CTA
        if (pendingQuote && chipSlot) {
          const { area, item } = pendingQuote;
          if (area) selectArea(area);
          chipSlot.innerHTML = `
            <div class="power-quote-context">
              <span>Consulta por: <strong class="text-[#ffad79]">${item}</strong></span>
              <button type="button" id="clear-quote-chip" aria-label="Quitar referencia">&times;</button>
            </div>
          `;
          if (msgInput && !msgInput.value.trim()) {
            msgInput.value = `Solicito cotización y especificación técnica para ${item}. `;
          }
          const clrBtn = document.getElementById('clear-quote-chip');
          if (clrBtn) {
            clrBtn.addEventListener('click', () => {
              pendingQuote = null;
              chipSlot.innerHTML = '';
            });
          }
        }

        form.addEventListener('submit', (e) => {
          e.preventDefault();
          const fd = new FormData(form);
          const name = String(fd.get('name') || '').trim();
          const email = String(fd.get('email') || '').trim();
          const phone = String(fd.get('phone') || '').trim();
          const city = String(fd.get('city') || '').trim();
          const area = String(fd.get('area') || 'Consulta general');
          const msg = String(fd.get('message') || '').trim();
          const refItem = pendingQuote?.item || null;
          const subjectRaw = `[POWER Web] ${refItem ? `${refItem} — ` : ''}${area} - ${name}`;
          const bodyLines = [
            `Nombre/Empresa: ${name}`,
            `Email: ${email}`,
            phone ? `Teléfono/WhatsApp: ${phone}` : null,
            city ? `Ciudad/Provincia: ${city}` : null,
            `Área: ${area}`,
            refItem ? `Referencia: ${refItem}` : null,
            '',
            'Consulta:',
            msg
          ].filter((l) => l !== null);
          const plainSummary = bodyLines.join('\n');
          const mailHref = `mailto:info@pc-sa.com.ar?subject=${encodeURIComponent(subjectRaw)}&body=${encodeURIComponent(plainSummary)}`;
          const waHref = `https://wa.me/5491128252850?text=${encodeURIComponent(`Hola POWER, envío consulta técnica:\n${plainSummary}`)}`;

          if (receiptEl) {
            form.classList.add('hidden');
            if (chipSlot) chipSlot.innerHTML = '';
            receiptEl.classList.remove('hidden');
            receiptEl.innerHTML = `
              <div>
                <div class="text-xs font-semibold text-[#ffad79]">Solicitud técnica lista para envío</div>
                <p class="text-sm text-[#a7a7ad] mt-1">Elegí el canal directo para despachar tu resumen hacia el equipo de POWER:</p>
              </div>
              <div class="power-form-receipt__meta">
                <div><span>Contacto</span><strong>${name}</strong></div>
                <div><span>Área</span><strong>${area}</strong></div>
                <div><span>Correo</span><strong>${email}</strong></div>
                <div><span>Ubicación / Ref.</span><strong>${refItem || city || 'Argentina'}</strong></div>
              </div>
              <div class="power-chapter-actions">
                <a href="${mailHref}" class="power-cta"><span>Enviar por correo</span></a>
                <a href="${waHref}" target="_blank" rel="noopener noreferrer" class="power-editorial-link"><span>Enviar por WhatsApp</span>${ARROW_ICON}</a>
                <button type="button" id="copy-quote-btn" class="power-editorial-link"><span>Copiar resumen</span></button>
              </div>
              <div>
                <button type="button" id="reset-quote-form-btn" class="text-xs text-[#87888d] hover:text-[#eeeff1] cursor-pointer underline">Editar o cargar otra consulta</button>
              </div>
            `;
            document.getElementById('copy-quote-btn')?.addEventListener('click', () => {
              navigator.clipboard?.writeText(plainSummary);
              showToast('Resumen técnico copiado al portapapeles.');
            });
            document.getElementById('reset-quote-form-btn')?.addEventListener('click', () => {
              receiptEl.classList.add('hidden');
              form.classList.remove('hidden');
            });
          } else {
            window.location.href = mailHref;
          }
          showToast('Resumen técnico preparado — elegí Correo o WhatsApp.');
        });
      }

      // Observe sections for smooth GPU-composited reveal animations
      if (window._powerRevealObserver) window._powerRevealObserver.disconnect();
      window._powerRevealObserver = new IntersectionObserver((entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            entry.target.classList.add('is-visible');
            window._powerRevealObserver.unobserve(entry.target);
          }
        }
      }, { threshold: 0.1, rootMargin: '0px 0px -4% 0px' });
      pageRoot.querySelectorAll('.reveal-section:not(.is-hero)').forEach((el) => {
        window._powerRevealObserver.observe(el);
      });

      // Preload WebGL photo-to-particle models referenced by this route
      homePhotoSwap = null;
      activeHomePhotoSlug = HOME_FEATURED_OMEGA[0];
      activeEquiposSlug = OMEGA_PRODUCTS[0].slug;
      activeEquiposFilter = 'all';
      invalidateTextParticleModels();
      for (const sec of currentSections) {
        if (sec.photoSlug) requestPhotoModel(sec.photoSlug);
        if (sec.homePhotoShowcase) {
          sec.model = `photo:${HOME_FEATURED_OMEGA[0]}`;
          sec.photoSlug = HOME_FEATURED_OMEGA[0];
          for (const slug of sec.homePhotoShowcase) requestPhotoModel(slug);
        }
        if (sec.equiposStage) {
          sec.model = `photo:${OMEGA_PRODUCTS[0].slug}`;
          sec.photoSlug = OMEGA_PRODUCTS[0].slug;
          for (const prod of OMEGA_PRODUCTS) requestPhotoModel(prod.slug);
        }
      }

      // Reset chapter flight, scroll & prime target morph
      chapterFlight = null;
      wheelAccum = 0;
      const scrollTargetEl = opts.scrollToId ? document.getElementById(opts.scrollToId) : null;
      if (scrollTargetEl) {
        window.scrollTo({ top: scrollTargetEl.offsetTop, behavior: 'instant' });
        syncScrollTarget();
        currentScrollStage = targetScrollStage;
        activeStageIdx = Math.round(targetScrollStage);
      } else {
        window.scrollTo({ top: 0, behavior: 'instant' });
        targetScrollStage = 0.0;
        currentScrollStage = 0.0;
        activeStageIdx = 0;
      }

      const landIdx = Math.min(activeStageIdx, currentSections.length - 1);
      const secLand = currentSections[landIdx];
      const m0 = secLand.model;
      const m1 = currentSections[Math.min(landIdx + 1, currentSections.length - 1)].model;
      setActiveModelLabel(MODEL_LABELS[m0] || (secLand.photoSlug ? secLand.label : m0));

      const isDeskInit = window.innerWidth >= 1024;
      if (prevVisual && !prefersReducedMotion && prevVisual.model && prevVisual.model !== m0 && !secLand.dimScene && !secLand.textStage) {
        // Launch silky 3D particle morph from previous page's model -> new page's landing model!
        loadMorphPair(prevVisual.model, m0);
        particleUniforms.uMorph.value = 0.0;
        routeMorph = {
          fromModel: prevVisual.model,
          toModel: m0,
          elapsedSec: 0.0,
          duration: 0.82,
          startPos: prevVisual.pos,
          startScale: prevVisual.scale,
          startRotX: prevVisual.rotX,
          startRotY: prevVisual.rotY
        };
      } else {
        routeMorph = null;
        snapStagePose(landIdx, true);
      }

      hasBootedRoute = true;
      requestAnimationFrame(() => pageRoot.classList.remove('is-route-leaving'));
    }

    function navigateTo(routeId, updateHash = true, opts = {}) {
      const safeId = ALL_ROUTES[routeId] ? routeId : 'home';
      if (routeSwapTimer) {
        clearTimeout(routeSwapTimer);
        routeSwapTimer = null;
      }
      if (!hasBootedRoute || prefersReducedMotion || opts.instant) {
        pageRoot.classList.remove('is-route-leaving');
        commitRouteMount(safeId, updateHash, opts, null);
        return;
      }

      const prevSec = currentSections[Math.min(activeStageIdx, Math.max(currentSections.length - 1, 0))];
      const prevVisual = prevSec ? {
        model: prevSec.model,
        pos: heroGroup.position.clone(),
        scale: heroGroup.scale.x,
        rotX: heroGroup.rotation.x,
        rotY: heroGroup.rotation.y
      } : null;

      pageRoot.classList.add('is-route-leaving');
      routeSwapTimer = setTimeout(() => {
        routeSwapTimer = null;
        commitRouteMount(safeId, updateHash, opts, prevVisual);
      }, 150);
    }

    // Native Studio Lightbox Controller with declarative closedby="any" + spec-compliant fallback
    const lightboxDialog = document.getElementById('product-lightbox');
    const lightboxKicker = document.getElementById('lightbox-kicker');
    const lightboxTitle = document.getElementById('lightbox-title');
    const lightboxImg = document.getElementById('lightbox-img');
    const lightboxCaption = document.getElementById('lightbox-caption');
    const lightboxRouteBtn = document.getElementById('lightbox-route-btn');
    const lightboxClose = document.getElementById('lightbox-close');
    let activeLightboxSlug = null;

    function openProductLightbox(slug) {
      const prod = OMEGA_PRODUCTS.find((p) => p.slug === slug);
      if (!prod || !lightboxDialog) return;
      activeLightboxSlug = slug;
      lightboxKicker.textContent = `${prod.category} — ${prod.installFormat}`;
      lightboxTitle.textContent = prod.title;
      lightboxImg.src = prod.image;
      lightboxImg.alt = prod.imageAlt;
      lightboxCaption.textContent = `${prod.thesis}. ${prod.specs.join(', ')}`;
      lightboxRouteBtn.style.display = currentRouteId === `equipo-${slug}` ? 'none' : 'inline-flex';
      if (!lightboxDialog.open) lightboxDialog.showModal();
    }

    if (lightboxClose && lightboxDialog) {
      lightboxClose.addEventListener('click', () => lightboxDialog.close());
      // Fallback for browsers without native <dialog closedby="any"> support
      if (!('closedBy' in HTMLDialogElement.prototype)) {
        lightboxDialog.addEventListener('click', (event) => {
          if (event.target !== lightboxDialog) return;
          const rect = lightboxDialog.getBoundingClientRect();
          const inside = (
            rect.top <= event.clientY &&
            event.clientY <= rect.top + rect.height &&
            rect.left <= event.clientX &&
            event.clientX <= rect.left + rect.width
          );
          if (!inside) lightboxDialog.close();
        });
      }
      lightboxRouteBtn.addEventListener('click', () => {
        if (activeLightboxSlug) {
          lightboxDialog.close();
          navigateTo(`equipo-${activeLightboxSlug}`);
        }
      });
    }

    // Smooth DOM cross-fade synchronized with 3D hardware morph (zero jarring instant text snaps!)
    function swapShowcaseBlocks(blocks, applyUpdate) {
      const valid = blocks.filter(Boolean);
      if (prefersReducedMotion || valid.length === 0) {
        applyUpdate();
        return;
      }
      valid.forEach((el) => {
        if (el._swapTimer) clearTimeout(el._swapTimer);
        el.classList.add('is-swapping');
      });
      const timer = setTimeout(() => {
        applyUpdate();
        requestAnimationFrame(() => valid.forEach((el) => el.classList.remove('is-swapping')));
      }, 150);
      valid.forEach((el) => { el._swapTimer = timer; });
    }

    function selectHomePhotoModel(nextSlug) {
      const prod = OMEGA_PRODUCTS.find((p) => p.slug === nextSlug);
      if (!prod) return;

      document.querySelectorAll('[data-home-photo-slug]').forEach((b) => {
        const active = b.dataset.homePhotoSlug === nextSlug;
        b.classList.toggle('active', active);
        b.setAttribute('aria-selected', String(active));
        if (active && window.innerWidth < 1024) {
          b.scrollIntoView({ behavior: prefersReducedMotion ? 'instant' : 'smooth', inline: 'center', block: 'nearest' });
        }
      });

      const metaBlock = document.querySelector('#sec-equipos .power-home-showcase-meta');
      const applyHomeDOM = () => {
        const titleEl = document.getElementById('home-photo-title');
        const thesisEl = document.getElementById('home-photo-thesis');
        const descEl = document.getElementById('home-photo-desc');
        const detailBtn = document.getElementById('home-photo-detail-btn');
        const zoomBtn = document.getElementById('home-photo-zoom-btn');
        if (titleEl) titleEl.textContent = prod.title;
        if (thesisEl) thesisEl.textContent = prod.thesis;
        if (descEl) descEl.textContent = prod.summary;
        if (detailBtn) {
          detailBtn.dataset.route = `equipo-${prod.slug}`;
          const sp = detailBtn.querySelector('span');
          if (sp) sp.textContent = `Ver ficha ${prod.title}`;
        }
        if (zoomBtn) zoomBtn.dataset.lightboxSlug = prod.slug;
      };

      if (nextSlug !== activeHomePhotoSlug) {
        swapShowcaseBlocks([metaBlock], applyHomeDOM);
        requestPhotoModel(nextSlug);
        const prevSlug = activeHomePhotoSlug;
        activeHomePhotoSlug = nextSlug;
        const eqSecIdx = currentSections.findIndex((s) => s.homePhotoShowcase);
        if (eqSecIdx >= 0) {
          currentSections[eqSecIdx].model = `photo:${nextSlug}`;
          currentSections[eqSecIdx].photoSlug = nextSlug;
          if (!prefersReducedMotion) {
            homePhotoSwap = {
              sectionIdx: eqSecIdx,
              fromSlug: prevSlug,
              toSlug: nextSlug,
              elapsedSec: 0.0,
              duration: 0.92
            };
          }
        }
        setActiveModelLabel(prod.title);
      } else {
        applyHomeDOM();
      }
    }

    function selectEquiposStageModel(nextSlug) {
      const prod = OMEGA_PRODUCTS.find((p) => p.slug === nextSlug);
      if (!prod) return;
      const idx = OMEGA_PRODUCTS.findIndex((p) => p.slug === nextSlug);
      const dockBtns = Array.from(document.querySelectorAll('#eq-stage-dock [data-eq-select]'));
      dockBtns.forEach((b) => {
        const active = b.dataset.eqSelect === nextSlug;
        b.classList.toggle('active', active);
        b.setAttribute('aria-selected', String(active));
        if (active && window.innerWidth < 1024) {
          b.scrollIntoView({ behavior: prefersReducedMotion ? 'instant' : 'smooth', inline: 'center', block: 'nearest' });
        }
      });

      const counterEl = document.getElementById('eq-stage-counter');
      if (counterEl) counterEl.textContent = `${String(idx + 1).padStart(2, '0')} / ${String(OMEGA_PRODUCTS.length).padStart(2, '0')}`;

      const infoBlock = document.querySelector('#sec-s1 .power-hw-info');
      const asideBlock = document.querySelector('#sec-s1 .power-hw-aside');
      const applyEqDOM = () => {
        const catEl = document.getElementById('eq-stage-cat');
        const titleEl = document.getElementById('eq-stage-title');
        const thesisEl = document.getElementById('eq-stage-thesis');
        const descEl = document.getElementById('eq-stage-desc');
        const specsEl = document.getElementById('eq-stage-specs');
        const detailBtn = document.getElementById('eq-stage-detail-btn');
        const zoomBtn = document.getElementById('eq-stage-zoom-btn');
        if (catEl) catEl.textContent = prod.category;
        if (titleEl) titleEl.textContent = prod.title;
        if (thesisEl) thesisEl.textContent = prod.thesis;
        if (descEl) descEl.textContent = prod.summary;
        if (specsEl) specsEl.innerHTML = renderEquiposSpecsHTML(prod);
        if (detailBtn) {
          detailBtn.dataset.route = `equipo-${prod.slug}`;
          const sp = detailBtn.querySelector('span');
          if (sp) sp.textContent = `Abrir ficha ${prod.title}`;
        }
        if (zoomBtn) zoomBtn.dataset.lightboxSlug = prod.slug;
      };

      if (nextSlug !== activeEquiposSlug) {
        swapShowcaseBlocks([infoBlock, asideBlock], applyEqDOM);
        requestPhotoModel(nextSlug);
        const prevSlug = activeEquiposSlug;
        activeEquiposSlug = nextSlug;
        const stageIdx = currentSections.findIndex((s) => s.equiposStage);
        if (stageIdx >= 0) {
          currentSections[stageIdx].model = `photo:${nextSlug}`;
          currentSections[stageIdx].photoSlug = nextSlug;
          if (!prefersReducedMotion) {
            homePhotoSwap = {
              sectionIdx: stageIdx,
              fromSlug: prevSlug,
              toSlug: nextSlug,
              elapsedSec: 0.0,
              duration: 0.92
            };
          }
        }
        setActiveModelLabel(prod.title);
      } else {
        applyEqDOM();
      }
    }

    function stepEquiposStageModel(dir) {
      const visibleBtns = Array.from(document.querySelectorAll('#eq-stage-dock [data-eq-select]'))
        .filter((b) => b.style.display !== 'none');
      if (visibleBtns.length > 0) {
        const curIdx = Math.max(0, visibleBtns.findIndex((b) => b.dataset.eqSelect === activeEquiposSlug));
        const nextIdx = (curIdx + dir + visibleBtns.length) % visibleBtns.length;
        selectEquiposStageModel(visibleBtns[nextIdx].dataset.eqSelect);
      }
    }

    function stepHomePhotoModel(dir) {
      const curIdx = Math.max(0, HOME_FEATURED_OMEGA.indexOf(activeHomePhotoSlug));
      const nextIdx = (curIdx + dir + HOME_FEATURED_OMEGA.length) % HOME_FEATURED_OMEGA.length;
      selectHomePhotoModel(HOME_FEATURED_OMEGA[nextIdx]);
    }

    // Touch horizontal swipe over mobile showcase stages (Home + /#/equipos)
    let swipeStartX = 0;
    let swipeStartY = 0;
    let swipeStageKind = null;
    document.addEventListener('touchstart', (e) => {
      const stageEl = e.target.closest('[data-swipe-stage]');
      if (!stageEl || e.touches.length !== 1) { swipeStageKind = null; return; }
      swipeStageKind = stageEl.dataset.swipeStage;
      swipeStartX = e.touches[0].clientX;
      swipeStartY = e.touches[0].clientY;
    }, { passive: true });
    document.addEventListener('touchend', (e) => {
      if (!swipeStageKind || e.changedTouches.length !== 1) return;
      const dx = e.changedTouches[0].clientX - swipeStartX;
      const dy = e.changedTouches[0].clientY - swipeStartY;
      const kind = swipeStageKind;
      swipeStageKind = null;
      if (Math.abs(dx) > 42 && Math.abs(dx) > Math.abs(dy) * 1.35) {
        const dir = dx < 0 ? 1 : -1;
        if (kind === 'equipos') stepEquiposStageModel(dir);
        else if (kind === 'home') stepHomePhotoModel(dir);
      }
    }, { passive: true });

    // Global delegated routing, Home photo-particle switcher, Equipos browser, lightbox & actions
    document.addEventListener('click', (e) => {
      // Home interactive real-photo <-> real-photo particle disintegration switcher
      const homePhotoBtn = e.target.closest('[data-home-photo-slug]');
      if (homePhotoBtn) {
        selectHomePhotoModel(homePhotoBtn.dataset.homePhotoSlug);
        return;
      }

      const homeStepBtn = e.target.closest('[data-home-photo-step]');
      if (homeStepBtn) {
        stepHomePhotoModel(Number(homeStepBtn.dataset.homePhotoStep) || 1);
        return;
      }

      // Inner /#/equipos category filter (underlined tabs)
      const eqFilterBtn = e.target.closest('[data-eq-filter]');
      if (eqFilterBtn) {
        const cat = eqFilterBtn.dataset.eqFilter;
        activeEquiposFilter = cat;
        document.querySelectorAll('[data-eq-filter]').forEach((b) => b.classList.toggle('active', b === eqFilterBtn));
        let firstVisibleSlug = null;
        let currentStillVisible = false;
        document.querySelectorAll('#eq-stage-dock [data-eq-select]').forEach((btn) => {
          const match = cat === 'all' || btn.dataset.eqCat === cat;
          btn.style.display = match ? '' : 'none';
          if (match && !firstVisibleSlug) firstVisibleSlug = btn.dataset.eqSelect;
          if (match && btn.dataset.eqSelect === activeEquiposSlug) currentStillVisible = true;
        });
        if (!currentStillVisible && firstVisibleSlug) {
          selectEquiposStageModel(firstVisibleSlug);
        }
        return;
      }

      // Inner /#/equipos bottom dock selection -> shatters & reassembles centerpiece hardware!
      const eqSelectBtn = e.target.closest('[data-eq-select]');
      if (eqSelectBtn) {
        selectEquiposStageModel(eqSelectBtn.dataset.eqSelect);
        return;
      }

      // Inner /#/equipos prev/next stepper
      const eqStepBtn = e.target.closest('[data-eq-step]');
      if (eqStepBtn) {
        stepEquiposStageModel(Number(eqStepBtn.dataset.eqStep) || 1);
        return;
      }

      const lbBtn = e.target.closest('[data-lightbox-slug]');
      if (lbBtn) {
        e.preventDefault();
        e.stopPropagation();
        openProductLightbox(lbBtn.dataset.lightboxSlug);
        return;
      }
      const scrollBtn = e.target.closest('[data-scroll-to]');
      if (scrollBtn) {
        const targetId = scrollBtn.dataset.scrollTo;
        const targetIdx = currentSections.findIndex((s) => `sec-${s.id}` === targetId);
        if (scrollMode === 'chapters' && !prefersReducedMotion && targetIdx >= 0) {
          goToChapter(targetIdx);
        } else {
          const el = document.getElementById(targetId);
          if (el) el.scrollIntoView({ behavior: prefersReducedMotion ? 'instant' : 'smooth', block: 'start' });
        }
        return;
      }
      // Interactive product subsystem callout tabs on /#/equipo-...
      const specTabBtn = e.target.closest('[data-spec-tab]');
      if (specTabBtn) {
        const root = specTabBtn.closest('[data-spec-callouts]');
        if (!root) return;
        root.querySelectorAll('[data-spec-tab]').forEach((b) => {
          const active = b === specTabBtn;
          b.classList.toggle('active', active);
          b.setAttribute('aria-selected', String(active));
        });
        const panel = root.querySelector('[data-spec-panel]');
        const val = specTabBtn.dataset.specVal || '';
        const sub = specTabBtn.dataset.specSub || '';
        swapShowcaseBlocks([panel], () => {
          if (panel) {
            panel.innerHTML = `
              <div class="power-spec-panel__val">${val}</div>
              <div class="power-spec-panel__sub">${sub}</div>
            `;
          }
        });
        return;
      }

      // Direct quote CTA: jumps straight to Contacto form with model/solution prefilled!
      const quoteBtn = e.target.closest('[data-quote-area]');
      if (quoteBtn) {
        e.preventDefault();
        pendingQuote = {
          area: quoteBtn.dataset.quoteArea || 'Equipos Omega y Cajeros',
          item: quoteBtn.dataset.quoteItem || ''
        };
        navigateTo('contacto', true, { scrollToId: 'sec-s1' });
        return;
      }

      const routeBtn = e.target.closest('[data-route]');
      if (routeBtn) {
        e.preventDefault();
        navigateTo(routeBtn.dataset.route);
        return;
      }
      const toTopBtn = e.target.closest('[data-action="to-top"]');
      if (toTopBtn) {
        if (scrollMode === 'chapters' && !prefersReducedMotion) {
          goToChapter(0);
        } else {
          window.scrollTo({ top: 0, behavior: prefersReducedMotion ? 'instant' : 'smooth' });
        }
        return;
      }
      const actionBtn = e.target.closest('[data-action="pulse"]');
      if (actionBtn) {
        particleUniforms.uPulseTime.value = clock.elapsedTime;
      }
    });

    // Resolve initial route from ?page= or #/
    function resolveInitialRoute() {
      const params = new URLSearchParams(window.location.search);
      const qPage = params.get('page');
      if (qPage && ALL_ROUTES[qPage]) return qPage;
      const hashRoute = window.location.hash.replace(/^#\/?/, '').trim();
      if (hashRoute && ALL_ROUTES[hashRoute]) return hashRoute;
      return 'home';
    }

    window.addEventListener('hashchange', () => {
      const h = window.location.hash.replace(/^#\/?/, '').trim() || 'home';
      if (h !== currentRouteId && ALL_ROUTES[h]) navigateTo(h, false);
    });

    // =========================================================================
    // 6. POINTER INTERACTION, SCROLL SYNC & 3D SETTINGS PANEL
    // =========================================================================
    const raycaster = new THREE.Raycaster();
    const pointerNDC = new THREE.Vector2(99, 99);
    const targetHoverPos = new THREE.Vector3();
    let hoverTargetActive = 0.0;

    let mouseNormX = 0, mouseNormY = 0;
    let autoRotateEnabled = true;
    let targetColorMode = 0.0, currentColorMode = 0.0;
    let resetAnimating = false;

    // Mouse rotation of 3D models and product photos is intentionally disabled;
    // pointer tracking only feeds subtle ambient hover shimmer & deep-space parallax.
    window.addEventListener('pointermove', (e) => {
      mouseNormX = (e.clientX / window.innerWidth) * 2 - 1;
      mouseNormY = -(e.clientY / window.innerHeight) * 2 + 1;

      pointerNDC.set(mouseNormX, mouseNormY);
      raycaster.setFromCamera(pointerNDC, camera);
      const hits = raycaster.intersectObject(proxyMesh, false);
      if (hits.length > 0) {
        targetHoverPos.copy(hits[0].point);
        heroGroup.worldToLocal(targetHoverPos);
        hoverTargetActive = 1.0;
      } else {
        hoverTargetActive = 0.0;
      }
    });

    window.addEventListener('pointerleave', () => { hoverTargetActive = 0.0; });

    // =========================================================================
    // 6B. FREE SCROLL DEFAULT (Option A default; ?scroll=chapters for Director mode)
    // =========================================================================
    const reducedMotionMQ = window.matchMedia('(prefers-reduced-motion: reduce)');
    let prefersReducedMotion = reducedMotionMQ.matches;
    reducedMotionMQ.addEventListener('change', (e) => {
      prefersReducedMotion = e.matches;
      if (prefersReducedMotion) chapterFlight = null;
    });

    const initialScrollParam = new URLSearchParams(window.location.search).get('scroll');
    let scrollMode = initialScrollParam === 'chapters' ? 'chapters' : 'free';
    document.body.dataset.scrollMode = scrollMode;

    let chapterFlight = null; // { fromIdx, toIdx, fromY, toY, startMs, durationMs, dir, revealed }
    let isDirectorScrolling = false;
    let wheelAccum = 0;
    let wheelLastMs = 0;
    let wheelCooldownUntil = 0;
    let wheelPeakDelta = 0;
    let lastFlightDir = 1.0;

    function getChapterStops() {
      const vh = window.innerHeight || 900;
      const stops = [];
      for (let i = 0; i < currentSections.length; i++) {
        const el = document.getElementById(`sec-${currentSections[i].id}`);
        stops.push(el ? el.offsetTop : i * vh);
      }
      if (stops.length > 0) stops[0] = 0;
      return stops;
    }

    function getVisibleChapterIndex() {
      if (chapterFlight) return chapterFlight.toIdx;
      const count = currentSections.length;
      if (count <= 1) return 0;
      const y = window.scrollY;
      const vh = window.innerHeight || 900;
      const stops = getChapterStops();
      for (let i = count - 1; i >= 0; i--) {
        if (y >= stops[i] - vh * 0.35) return i;
      }
      return 0;
    }

    function revealSectionElement(idx) {
      const sec = currentSections[idx];
      if (!sec) return;
      const el = document.getElementById(`sec-${sec.id}`);
      if (el) el.classList.add('is-visible');
    }

    function updateStageChrome(idx, pulse = true) {
      const sec = currentSections[idx];
      if (!sec) return;
      if (idx !== activeStageIdx) {
        activeStageIdx = idx;
        stageButtons.forEach((btn) => btn.classList.toggle('active', Number(btn.dataset.stage) === activeStageIdx));
        if (sec.textStage) {
          setActiveModelLabel('Clientes institucionales');
        } else if (sec.photoSlug) {
          const p = OMEGA_PRODUCTS.find((x) => x.slug === sec.photoSlug);
          setActiveModelLabel(p ? p.title : sec.label);
        } else {
          setActiveModelLabel(MODEL_LABELS[sec.model] || sec.label);
        }
        if (pulse) particleUniforms.uPulseTime.value = clock.elapsedTime;
      }
    }

    function goToChapter(targetIdx, opts = {}) {
      const maxIdx = Math.max(currentSections.length - 1, 0);
      const toIdx = THREE.MathUtils.clamp(Math.round(targetIdx), 0, maxIdx);
      const stops = getChapterStops();
      const toY = stops[toIdx] ?? 0;

      if (prefersReducedMotion || opts.instant) {
        chapterFlight = null;
        routeMorph = null;
        homePhotoSwap = null;
        isDirectorScrolling = true;
        window.scrollTo({ top: toY, behavior: 'instant' });
        isDirectorScrolling = false;
        currentScrollStage = toIdx;
        targetScrollStage = toIdx;
        revealSectionElement(toIdx);
        updateStageChrome(toIdx, false);
        snapStagePose(toIdx, false);
        return true;
      }

      const fromIdx = chapterFlight
        ? (chapterFlight.elapsedMs > chapterFlight.durationMs * 0.45 ? chapterFlight.toIdx : chapterFlight.fromIdx)
        : getVisibleChapterIndex();

      const fromY = window.scrollY;
      if (fromIdx === toIdx && Math.abs(fromY - toY) < 16) {
        return false;
      }

      const dir = toIdx === fromIdx ? (toY >= fromY ? 1 : -1) : Math.sign(toIdx - fromIdx);
      lastFlightDir = dir || 1.0;
      const jumpDist = Math.abs(toIdx - fromIdx);
      // Lush, velvety cinematic cadence (1.68s adjacent, 1.88s multi-chapter jump) — graceful breakaway & feather-soft settle
      const durationMs = opts.durationMs || (jumpDist > 1 ? 1880 : 1680);

      // Pre-warm destination photo model immediately so photo texture is ready before assembly lock
      const destSec = currentSections[toIdx];
      if (destSec && destSec.photoSlug) requestPhotoModel(destSec.photoSlug);
      homePhotoSwap = null;

      // Capture exact current transforms so flight interpolates C2-continuously startPose -> endPose with ZERO settle jump!
      chapterFlight = {
        fromIdx,
        toIdx,
        fromY,
        toY,
        elapsedMs: 0.0,
        durationMs,
        dir: dir || 1,
        revealed: false,
        startHeroPos: heroGroup.position.clone(),
        startHeroScale: heroGroup.scale.x,
        startHeroRotX: heroGroup.rotation.x,
        startHeroRotY: heroGroup.rotation.y,
        startCamPos: camera.position.clone(),
        startCamLook: camLookCurrent.clone(),
        startCamRoll: camera.rotation.z
      };
      return true;
    }

    function isScrollableSubContainer(target, deltaY) {
      let node = target;
      while (node && node !== document.body && node !== document.documentElement) {
        const tag = node.tagName;
        if (tag === 'TEXTAREA' || tag === 'SELECT') return true;
        const style = getComputedStyle(node);
        const overflowY = style.overflowY;
        if ((overflowY === 'auto' || overflowY === 'scroll') && node.scrollHeight > node.clientHeight + 6) {
          const canDown = deltaY > 0 && node.scrollTop + node.clientHeight < node.scrollHeight - 2;
          const canUp = deltaY < 0 && node.scrollTop > 2;
          if (canDown || canUp) return true;
        }
        node = node.parentElement;
      }
      return false;
    }

    // Tall-section & footer guardrail: let user read long tables/walls/footer normally,
    // and only fire a chapter flight when scrolling past the section's top or bottom boundary.
    function canNativeScrollInsideCurrent(dir) {
      const maxIdx = Math.max(currentSections.length - 1, 0);
      const curIdx = getVisibleChapterIndex();
      const sec = currentSections[curIdx];
      if (!sec) return false;
      const el = document.getElementById(`sec-${sec.id}`);
      if (!el) return false;

      const y = window.scrollY;
      const vh = window.innerHeight || 900;
      const secTop = curIdx === 0 ? 0 : el.offsetTop;
      const secBottom = secTop + el.offsetHeight;
      const maxDocY = Math.max(0, document.documentElement.scrollHeight - vh);

      if (dir > 0) {
        // On last section, let user scroll smoothly down into the footer
        if (curIdx === maxIdx) return y < maxDocY - 4;
        // On tall inner sections (tables, client walls), let user scroll internally until bottom edge
        if (el.offsetHeight > vh + 48 && y + vh < secBottom - 22) return true;
        return false;
      } else {
        // If scrolled past the top of current section (e.g. inside tall section or down in footer), scroll back to top first
        if (y > secTop + 26) return true;
        return false;
      }
    }

    window.addEventListener('wheel', (e) => {
      if (scrollMode !== 'chapters' || prefersReducedMotion) return;
      if (e.ctrlKey || e.metaKey) return;
      if (lightboxDialog && lightboxDialog.open) return;
      if (currentSections.length <= 1) return;
      if (Math.abs(e.deltaY) < Math.abs(e.deltaX) * 1.15) return;
      if (isScrollableSubContainer(e.target, e.deltaY)) return;

      const dir = e.deltaY > 0 ? 1 : -1;
      const now = performance.now();

      // If not mid-flight and inside a tall scrollable section or footer, yield cleanly to native scroll
      if (!chapterFlight && canNativeScrollInsideCurrent(dir)) {
        wheelAccum = 0;
        return;
      }

      const curIdx = getVisibleChapterIndex();
      const maxIdx = currentSections.length - 1;
      // Don't lock boundary overscroll at very top or very bottom
      if (!chapterFlight && ((dir < 0 && curIdx === 0 && window.scrollY <= 2) || (dir > 0 && curIdx === maxIdx))) {
        return;
      }

      e.preventDefault();

      // Trackpad momentum & active-flight guard
      if (chapterFlight) {
        const p = chapterFlight.elapsedMs / chapterFlight.durationMs;
        // Allow deliberate reversal if user flicks strongly in the opposite direction
        if (dir !== chapterFlight.dir && Math.abs(e.deltaY) >= 24 && p > 0.12) {
          wheelAccum = 0;
          wheelPeakDelta = Math.abs(e.deltaY);
          goToChapter(chapterFlight.fromIdx);
        }
        return;
      }

      if (now < wheelCooldownUntil) {
        const absD = Math.abs(e.deltaY);
        // Suppress decaying trackpad inertia tail; accept fresh strong intentional flick after 160ms
        if (absD <= Math.max(wheelPeakDelta * 0.85, 38) || now < wheelCooldownUntil - 80) {
          return;
        }
      }

      if (now - wheelLastMs > 150) wheelAccum = 0;
      wheelLastMs = now;
      wheelAccum += e.deltaY;
      wheelPeakDelta = Math.max(wheelPeakDelta * 0.85, Math.abs(e.deltaY));

      if (Math.abs(wheelAccum) >= 18) {
        const stepDir = wheelAccum > 0 ? 1 : -1;
        wheelAccum = 0;
        goToChapter(curIdx + stepDir);
      }
    }, { passive: false });

    window.addEventListener('keydown', (e) => {
      if (scrollMode !== 'chapters' || prefersReducedMotion) return;
      if (lightboxDialog && lightboxDialog.open) return;
      const tag = document.activeElement?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || document.activeElement?.isContentEditable) return;
      if (currentSections.length <= 1) return;

      const curIdx = getVisibleChapterIndex();
      const maxIdx = currentSections.length - 1;
      if (e.key === 'ArrowDown' || e.key === 'PageDown' || (e.key === ' ' && !e.shiftKey)) {
        if (canNativeScrollInsideCurrent(1) || curIdx >= maxIdx) return;
        e.preventDefault();
        goToChapter(curIdx + 1);
      } else if (e.key === 'ArrowUp' || e.key === 'PageUp' || (e.key === ' ' && e.shiftKey)) {
        if (canNativeScrollInsideCurrent(-1) || curIdx <= 0) return;
        e.preventDefault();
        goToChapter(curIdx - 1);
      } else if (e.key === 'Home') {
        e.preventDefault();
        goToChapter(0);
      } else if (e.key === 'End') {
        e.preventDefault();
        goToChapter(maxIdx);
      }
    });

    // Exact section-anchored scroll mapping (drives Option A ?scroll=free, scrollbar dragging & mobile touch scroll):
    let viewportInDimShowcase = false;
    function syncScrollTarget() {
      const count = currentSections.length;
      viewportInDimShowcase = false;
      if (count <= 1) { targetScrollStage = 0.0; return; }
      const y = window.scrollY;
      const vh = window.innerHeight || 900;

      // Immediately flag if any dimScene showcase section owns the active viewport center
      for (let i = 0; i < count; i++) {
        if (!currentSections[i].dimScene) continue;
        const el = document.getElementById(`sec-${currentSections[i].id}`);
        if (!el) continue;
        const r = el.getBoundingClientRect();
        if (r.top <= vh * 0.42 && r.bottom >= vh * 0.42) {
          viewportInDimShowcase = true;
          break;
        }
      }

      if (y <= 16) {
        targetScrollStage = 0.0;
        return;
      }

      const stops = getChapterStops();
      if (y >= stops[count - 1] - 20) {
        targetScrollStage = count - 1;
        return;
      }

      // Snap cleanly to integer stage when resting within ±20px of any section boundary
      for (let i = 0; i < count; i++) {
        if (Math.abs(y - stops[i]) <= 20) {
          targetScrollStage = i;
          return;
        }
      }

      for (let i = 0; i < count - 1; i++) {
        const start = stops[i];
        const end = stops[i + 1];
        if (y >= start && y < end) {
          const span = Math.max(end - start, 1);
          const sec = currentSections[i];
          const isTallShowcase = Boolean((sec.equiposStage || sec.homePhotoShowcase) && span > vh + 40);
          if (sec.dimScene || isTallShowcase) {
            const exitBand = Math.min(vh * 0.36, span * 0.24);
            const exitStart = end - exitBand;
            const t = y <= exitStart ? 0.0 : THREE.MathUtils.clamp((y - exitStart) / Math.max(exitBand, 1), 0.0, 1.0);
            targetScrollStage = i + t;
          } else {
            const raw = (y - start) / span;
            // Symmetrical reading plateau around both departure (0..0.10) and arrival (0.92..1.00) for crisp settled framing in free scroll
            const settled = raw <= 0.10 ? 0.0 : raw >= 0.92 ? 1.0 : THREE.MathUtils.clamp((raw - 0.10) / 0.82, 0.0, 1.0);
            targetScrollStage = i + settled;
          }
          return;
        }
      }
      targetScrollStage = count - 1;
    }

    window.addEventListener('scroll', () => {
      if (isDirectorScrolling) return;
      syncScrollTarget();
    }, { passive: true });

    // Mobile Menu Toggle
    if (mobileMenuBtn) {
      mobileMenuBtn.addEventListener('click', () => {
        const isHidden = mobileMenu.classList.toggle('hidden');
        mobileMenuBtn.setAttribute('aria-expanded', String(!isHidden));
      });
    }

    // 3D Settings Panel Wiring (guarded cleanly — hidden from flagship viewport)
    const panelAside = document.getElementById('particle-control-aside');
    const panelToggle = document.getElementById('panel-toggle');
    const panelBody = document.getElementById('panel-body');
    const panelChevron = document.getElementById('panel-chevron');
    let panelOpen = false;
    if (panelToggle && panelBody && panelChevron) {
      panelToggle.addEventListener('click', () => {
        panelOpen = !panelOpen;
        if (panelAside) panelAside.dataset.open = String(panelOpen);
        panelBody.classList.toggle('hidden', !panelOpen);
        panelChevron.style.transform = panelOpen ? 'rotate(0deg)' : 'rotate(-90deg)';
        panelToggle.setAttribute('aria-expanded', String(panelOpen));
      });
    }

    const shapeButtons = Array.from(document.querySelectorAll('.shape-btn'));
    shapeButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        particleUniforms.uShape.value = Number(btn.dataset.shape);
        shapeButtons.forEach((b) => b.classList.toggle('active', b === btn));
      });
    });

    const modeButtons = Array.from(document.querySelectorAll('.mode-btn'));
    modeButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        targetColorMode = Number(btn.dataset.mode);
        modeButtons.forEach((b) => b.classList.toggle('active', b === btn));
      });
    });

    const sliderDensity = document.getElementById('slider-density');
    const valDensity = document.getElementById('val-density');
    if (sliderDensity && valDensity) {
      sliderDensity.addEventListener('input', () => {
        const v = parseFloat(sliderDensity.value);
        particleUniforms.uDensity.value = v;
        valDensity.textContent = `${Math.round(v * 100)}%`;
      });
    }

    const sliderSize = document.getElementById('slider-size');
    const valSize = document.getElementById('val-size');
    if (sliderSize && valSize) {
      sliderSize.addEventListener('input', () => {
        const v = parseFloat(sliderSize.value);
        particleUniforms.uSizeScale.value = v;
        valSize.textContent = `${v.toFixed(2)}×`;
      });
    }

    const btnAutoRotate = document.getElementById('btn-autorotate');
    if (btnAutoRotate) {
      btnAutoRotate.addEventListener('click', () => {
        autoRotateEnabled = !autoRotateEnabled;
        btnAutoRotate.classList.toggle('active', autoRotateEnabled);
        btnAutoRotate.textContent = autoRotateEnabled ? 'Pausar giro' : 'Reanudar giro';
      });
    }

    const btnPulse = document.getElementById('btn-pulse');
    if (btnPulse) {
      btnPulse.addEventListener('click', () => {
        particleUniforms.uPulseTime.value = clock.elapsedTime;
      });
    }

    const btnReset = document.getElementById('btn-reset');
    if (btnReset) {
      btnReset.addEventListener('click', () => {
        resetAnimating = true;
        if (scrollMode === 'chapters' && !prefersReducedMotion) {
          goToChapter(0);
        } else {
          window.scrollTo({ top: 0, behavior: prefersReducedMotion ? 'instant' : 'smooth' });
        }
      });
    }

    window.addEventListener('resize', () => {
      const w = window.innerWidth, h = window.innerHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      updateCameraFraming();
      updateParticleBudget();
      renderer.setSize(w, h);
      composer.setSize(w, h);
      bloomPass.setSize(w, h);
      invalidateTextParticleModels();
      if (!chapterFlight) syncScrollTarget();
    });

    // =========================================================================
    // 7. SYNCHRONIZED CINEMATIC ANIMATION LOOP & CAMERA CHOREOGRAPHY
    // =========================================================================
    const clock = new THREE.Clock();
    let animStarted = false;
    let lastStarFlight = 0.0;
    let lastDomTextVis = 1.0;

    function sideToX(side, isDesktop) {
      if (!isDesktop || side === 'center') return 0.0;
      const aspect = window.innerWidth / Math.max(window.innerHeight, 1);
      const offset = aspect < 1.48 ? 1.88 : (aspect > 1.72 ? 2.52 : 2.34);
      return side === 'right' ? offset : -offset;
    }

    function getViewportFitScale(isDesktop) {
      if (!isDesktop) return 0.82;
      if (window.innerWidth < 1200) return 0.86;
      if (window.innerWidth < 1360) return 0.93;
      return 1.0;
    }

    function getRestYForSec(sec, isDesktop) {
      if (sec.equiposStage) return isDesktop ? -0.08 : 1.18;
      if (sec.side === 'center' && !sec.dimScene) return isDesktop ? 1.36 : 1.35;
      if (!isDesktop && sec.photoSlug) return 1.48;
      return 0.0;
    }

    function getRestViewForSec(sec, isDesktop) {
      if (sec.textStage) return { yaw: 0.0, pitch: 0.0, scale: 1.0 };
      if (sec.equiposStage) return { yaw: 0.0, pitch: 0.0, scale: isDesktop ? 1.05 : 0.56 };
      if (sec.photoSlug) return { yaw: 0.0, pitch: 0.0, scale: isDesktop ? 1.06 : 0.62 };
      const base = MODEL_VIEW[sec.model] || { yaw: -0.24, pitch: 0.08, scale: 1.0 };
      if (sec.side === 'center' && !sec.dimScene) {
        return { yaw: base.yaw, pitch: base.pitch, scale: base.scale * 0.64 };
      }
      return base;
    }

    function snapStagePose(stageIdx, pulse = false) {
      const maxIdx = Math.max(currentSections.length - 1, 0);
      const idx = THREE.MathUtils.clamp(stageIdx, 0, maxIdx);
      const sec = currentSections[idx];
      if (!sec) return;
      const nextSec = currentSections[Math.min(idx + 1, maxIdx)];
      const isDesk = window.innerWidth >= 1024;
      loadMorphPair(sec.model, nextSec.model);
      particleUniforms.uMorph.value = 0.0;
      particleUniforms.uScatterScale.value = 1.0;
      particleUniforms.uOpacityScale.value = sec.dimScene ? 0.0 : (isDesk ? 1.0 : (sec.textStage || sec.photoSlug ? 0.96 : 0.42));
      if (pulse) particleUniforms.uPulseTime.value = clock.elapsedTime;
      heroGroup.position.set(
        sideToX(sec.side, isDesk),
        getRestYForSec(sec, isDesk),
        sec.dimScene ? -1.4 : 0.0
      );
      const v = getRestViewForSec(sec, isDesk);
      const fit = sec.textStage ? 1.0 : getViewportFitScale(isDesk);
      heroGroup.scale.setScalar(v.scale * fit);
      heroGroup.rotation.set(v.pitch, v.yaw, 0.0);
      const cam = getCameraPreset(sec, idx, isDesk);
      camera.position.set(cam.x, cam.y, cam.z);
      camLookCurrent.set(cam.lookX, cam.lookY, 0.0);
      camera.lookAt(camLookCurrent);
      camera.rotation.z = cam.roll * (prefersReducedMotion ? 0.15 : 1.0);
    }

    const camPosTarget = new THREE.Vector3();
    const camLookTarget = new THREE.Vector3();
    const camLookCurrent = new THREE.Vector3();

    function getCameraPreset(sec, stageIdx, isDesktop) {
      const baseZ = DEFAULT_CAM_POS.z;
      if (sec.textStage) {
        // Straight-on unskewed framing so 52,000 particles align pixel-for-pixel with the live vector HTML <h2>
        return { x: 0.0, y: 0.0, z: baseZ, lookX: 0.0, lookY: 0.0, roll: 0.0 };
      }
      if (sec.equiposStage) {
        // Monumental dead-center hardware showcase framing
        return { x: 0.0, y: 0.02, z: isDesktop ? baseZ - 0.55 : baseZ + 0.6, lookX: 0.0, lookY: 0.0, roll: 0.0 };
      }
      if (!isDesktop) {
        return { x: 0.0, y: 0.45, z: baseZ + 0.9, lookX: 0.0, lookY: -0.25, roll: 0.0 };
      }
      // Bespoke shot-by-shot camera angles for Hero, alternating technical showcases, and centered network globe
      if (stageIdx === 0 && sec.side === 'right') {
        return { x: -1.12, y: 0.36, z: baseZ - 0.25, lookX: 0.32, lookY: 0.02, roll: -0.016 };
      }
      const alt = stageIdx % 2 === 0 ? 1 : -1;
      if (sec.side === 'right') {
        return { x: -1.05 + alt * 0.28, y: 0.30 + alt * 0.24, z: baseZ - 0.18, lookX: 0.28, lookY: 0.02, roll: -0.020 };
      }
      if (sec.side === 'left') {
        return { x: 1.05 - alt * 0.28, y: 0.26 - alt * 0.22, z: baseZ - 0.18, lookX: -0.28, lookY: 0.02, roll: 0.020 };
      }
      if (sec.model === 'argentina_network' && sec.side === 'center') {
        // Straight-ahead framing so Argentina's glowing silhouette and 10 cities face dead-center forward
        return { x: 0.0, y: 0.36, z: baseZ + 0.12, lookX: 0.0, lookY: -0.06, roll: 0.0 };
      }
      return { x: alt * 0.62, y: 0.78, z: baseZ + 0.30, lookX: 0.0, lookY: -0.14, roll: 0.0 };
    }

    // Pure C2 quintic smootherstep: zero derivative at departure (0) and arrival (1) — velvet liftoff, graceful mid-space glide, zero-twitch landing
    function easeChapterMorph(p) {
      const t = THREE.MathUtils.clamp(p, 0.0, 1.0);
      return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    }

    function easeInOutCubic(p) {
      const t = THREE.MathUtils.clamp(p, 0.0, 1.0);
      return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    }

    // Public Director bridge (supports switching between Option B 'chapters' and Option A 'free', plus QA verification)
    window.__powerDirector = {
      get mode() { return scrollMode; },
      setMode(next) {
        if (next !== 'chapters' && next !== 'free') return false;
        scrollMode = next;
        chapterFlight = null;
        document.body.dataset.scrollMode = scrollMode;
        syncScrollTarget();
        return true;
      },
      goTo(idx, opts) {
        return goToChapter(idx, opts);
      },
      getState() {
        return {
          route: currentRouteId,
          mode: scrollMode,
          sectionsCount: currentSections.length,
          activeStageIdx,
          currentScrollStage: Number(currentScrollStage.toFixed(4)),
          targetScrollStage: Number(targetScrollStage.toFixed(4)),
          scrollY: Math.round(window.scrollY),
          uMorph: Number(particleUniforms.uMorph.value.toFixed(4)),
          uScatterScale: Number(particleUniforms.uScatterScale.value.toFixed(4)),
          uOpacityScale: Number(particleUniforms.uOpacityScale.value.toFixed(4)),
          uShape: particleUniforms.uShape.value,
          particleCount: instGeo.instanceCount,
          photoVisible: photoPlane.visible,
          photoOpacity: Number(photoPlaneMat.opacity.toFixed(4)),
          domTextOpacity: Number(lastDomTextVis.toFixed(4)),
          starFlight: Number(lastStarFlight.toFixed(4)),
          flightActive: Boolean(chapterFlight),
          flightProgress: chapterFlight
            ? Number(THREE.MathUtils.clamp(chapterFlight.elapsedMs / chapterFlight.durationMs, 0, 1).toFixed(4))
            : 0,
          swapActive: Boolean(homePhotoSwap),
          swapProgress: homePhotoSwap
            ? Number(THREE.MathUtils.clamp(homePhotoSwap.elapsedSec / homePhotoSwap.duration, 0, 1).toFixed(4))
            : 0,
          heroPos: [Number(heroGroup.position.x.toFixed(4)), Number(heroGroup.position.y.toFixed(4)), Number(heroGroup.position.z.toFixed(4))],
          heroRot: [Number(heroGroup.rotation.x.toFixed(4)), Number(heroGroup.rotation.y.toFixed(4))],
          heroScale: Number(heroGroup.scale.x.toFixed(4)),
          camPos: [Number(camera.position.x.toFixed(4)), Number(camera.position.y.toFixed(4)), Number(camera.position.z.toFixed(4))],
          badge: currentActiveLabel
        };
      }
    };

    function animate() {
      requestAnimationFrame(animate);

      const rawDt = clock.getDelta();
      const dt = Math.min(rawDt, 0.05);
      // Clamped flight step (max 45ms/frame): exact real-time at 60-144Hz, buttery smooth on every GPU!
      const dtFlight = Math.min(rawDt, 0.045);
      const dtScroll = Math.min(rawDt, 0.12);
      const elapsed = clock.elapsedTime;
      const motionScale = prefersReducedMotion ? 0.15 : 1.0;
      const isDesktop = window.innerWidth >= 1024;
      const isMobile = window.innerWidth < 768;

      particleUniforms.uTime.value = elapsed;
      particleUniforms.uFlightStrength.value = prefersReducedMotion ? 0.0 : (isMobile ? 0.76 : 1.0);
      cinematicPass.uniforms.uTime.value = elapsed;

      const maxIdx = Math.max(currentSections.length - 1, 0);

      let idxA = 0;
      let idxB = 0;
      let localT = 0.0;
      let flightActive = false;
      let flightRef = null;
      let flightProgress = 0.0;
      let flightS = 0.0;
      let starSection = 0.0;
      let starMorph = 0.0;
      let inDimTarget = false;

      if (chapterFlight) {
        // SYNCHRONIZED CHAPTER DIRECTOR: scrollY, 3D morph, starfield warp & camera share ONE C2-continuous curve!
        flightRef = chapterFlight;
        chapterFlight.elapsedMs += dtFlight * 1000.0;
        flightProgress = THREE.MathUtils.clamp(chapterFlight.elapsedMs / chapterFlight.durationMs, 0.0, 1.0);
        const scrollEase = easeInOutCubic(flightProgress);
        const targetY = Math.round(THREE.MathUtils.lerp(chapterFlight.fromY, chapterFlight.toY, scrollEase));

        if (Math.abs(targetY - window.scrollY) >= 1) {
          isDirectorScrolling = true;
          window.scrollTo({ top: targetY, behavior: 'instant' });
          isDirectorScrolling = false;
        }

        idxA = chapterFlight.fromIdx;
        idxB = chapterFlight.toIdx;
        localT = easeChapterMorph(flightProgress);
        flightS = localT;
        currentScrollStage = THREE.MathUtils.lerp(idxA, idxB, localT);
        targetScrollStage = idxB;
        starSection = currentScrollStage;
        starMorph = localT;
        lastFlightDir = chapterFlight.dir;
        flightActive = true;

        if (!chapterFlight.revealed && flightProgress >= 0.42) {
          chapterFlight.revealed = true;
          revealSectionElement(idxB);
        }
        if (flightProgress >= 0.50) {
          updateStageChrome(idxB, false);
        }

        const destSec = currentSections[idxB];
        inDimTarget = Boolean(destSec && destSec.dimScene && flightProgress > 0.78);

        if (flightProgress >= 1.0) {
          const finalIdx = chapterFlight.toIdx;
          const finalY = chapterFlight.toY;
          isDirectorScrolling = true;
          window.scrollTo({ top: finalY, behavior: 'instant' });
          isDirectorScrolling = false;
          chapterFlight = null;
          wheelCooldownUntil = performance.now() + 260;
          flightS = 1.0;
          currentScrollStage = finalIdx;
          targetScrollStage = finalIdx;
          idxA = finalIdx;
          idxB = Math.min(finalIdx + 1, maxIdx);
          localT = 0.0;
          starSection = finalIdx;
          starMorph = 0.0;
          revealSectionElement(finalIdx);
          updateStageChrome(finalIdx, false);
          inDimTarget = Boolean(currentSections[finalIdx]?.dimScene);
        }
      } else {
        // Free-scroll / scrollbar-drag / mobile touch-scroll synchronization (Option A compatible)
        syncScrollTarget();

        const stageDiff = targetScrollStage - currentScrollStage;
        if (Math.abs(stageDiff) > 0.002) {
          lastFlightDir = stageDiff >= 0 ? 1.0 : -1.0;
        }
        if (Math.abs(stageDiff) > 1.35) {
          currentScrollStage = THREE.MathUtils.clamp(
            targetScrollStage - Math.sign(stageDiff) * 0.65,
            0,
            maxIdx
          );
        }

        const returningHome = targetScrollStage === 0.0 && currentScrollStage > 0.0;
        const paceFactor = returningHome ? 5.2 : 3.4;
        currentScrollStage += (targetScrollStage - currentScrollStage) * Math.min(1.0, dtScroll * paceFactor);
        if (Math.abs(targetScrollStage - currentScrollStage) < 0.003) currentScrollStage = targetScrollStage;

        const clamped = THREE.MathUtils.clamp(currentScrollStage, 0, maxIdx);
        idxA = Math.min(Math.floor(clamped), maxIdx);
        idxB = Math.min(idxA + 1, maxIdx);
        localT = clamped - idxA;
        starSection = clamped;
        starMorph = localT;

        const targetIdx = Math.round(THREE.MathUtils.clamp(targetScrollStage, 0, maxIdx));
        const targetSec = currentSections[targetIdx];
        inDimTarget = Boolean(targetSec && targetSec.dimScene) || viewportInDimShowcase;
      }

      const secA = currentSections[idxA];
      const secB = currentSections[idxB];
      // During active chapterFlight, localT is ALREADY C2-eased via easeChapterMorph; avoid double-steepening!
      const s = flightActive
        ? localT
        : (localT * localT * localT * (localT * (localT * 6.0 - 15.0) + 10.0));
      const transitionPeak = Math.sin(s * Math.PI);

      particleUniforms.uFlightDir.value = lastFlightDir;

      if (secA && secB) {
        // Check if interactive photo-to-photo particle swap is running on the settled showcase section
        let swapActive = false;
        let swapProgress = 0.0;
        let swapMorph = 0.0;
        if (homePhotoSwap) {
          if (flightActive || Math.abs(currentScrollStage - homePhotoSwap.sectionIdx) > 0.34) {
            homePhotoSwap = null;
          } else {
            homePhotoSwap.elapsedSec += dtFlight;
            swapProgress = THREE.MathUtils.clamp(homePhotoSwap.elapsedSec / homePhotoSwap.duration, 0.0, 1.0);
            swapMorph = easeChapterMorph(swapProgress);
            if (swapProgress >= 1.0) {
              homePhotoSwap = null;
            } else {
              swapActive = true;
            }
          }
        }

        let activePhotoSlug = null;
        let photoVisibility = 0.0;
        let routeMorphActive = false;
        let routeMorphT = 0.0;

        if (routeMorph) {
          if (flightActive || localT > 0.12) {
            routeMorph = null;
          } else {
            routeMorph.elapsedSec += dtFlight;
            const rp = THREE.MathUtils.clamp(routeMorph.elapsedSec / routeMorph.duration, 0.0, 1.0);
            routeMorphT = easeChapterMorph(rp);
            if (rp >= 1.0) {
              routeMorph = null;
            } else {
              routeMorphActive = true;
            }
          }
        }

        if (routeMorphActive && routeMorph) {
          loadMorphPair(routeMorph.fromModel, routeMorph.toModel);
          particleUniforms.uMorph.value = routeMorphT;
          particleUniforms.uScatterScale.value = 0.26;
          particleUniforms.uFlightStrength.value = 0.0;
          particleUniforms.uStageSeed.value = 4.2;
          starMorph = routeMorphT * 0.20;
          if (routeMorph.toModel.startsWith('photo:') && routeMorphT > 0.72 && !inDimTarget) {
            activePhotoSlug = routeMorph.toModel.slice(6);
            photoVisibility = THREE.MathUtils.smoothstep(routeMorphT, 0.74, 0.98);
          }
        } else if (swapActive && homePhotoSwap) {
          // Calm, tight, low-glare localized particle dissolve for showcase product switches (no eye-blinding burst)
          loadMorphPair(`photo:${homePhotoSwap.fromSlug}`, `photo:${homePhotoSwap.toSlug}`);
          particleUniforms.uMorph.value = swapMorph;
          particleUniforms.uScatterScale.value = 0.11;
          particleUniforms.uFlightStrength.value = 0.0;
          particleUniforms.uStageSeed.value = homePhotoSwap.sectionIdx + 2.7;
          particleUniforms.uTempoStyle.value = 1.45;
          starMorph = swapMorph * 0.08;
          if (!inDimTarget) {
            if (swapMorph < 0.28) {
              activePhotoSlug = homePhotoSwap.fromSlug;
              photoVisibility = 1.0 - THREE.MathUtils.smoothstep(swapMorph, 0.02, 0.26);
            } else if (swapMorph > 0.72) {
              activePhotoSlug = homePhotoSwap.toSlug;
              photoVisibility = THREE.MathUtils.smoothstep(swapMorph, 0.74, 0.98);
            }
          }
        } else {
          loadMorphPair(secA.model, secB.model);
          particleUniforms.uMorph.value = localT;
          particleUniforms.uScatterScale.value = 1.0;
          particleUniforms.uStageSeed.value = (idxA + idxB * 0.37) + 1.0;
          particleUniforms.uTempoStyle.value = (((idxA + idxB) * 1.618) % 1.0) * 3.14159;

          // Frameless WebGL Photo Plane <-> 52,000-pixel Particle Disintegration Handoff
          const photoSlugA = secA.photoSlug || null;
          const photoSlugB = secB.photoSlug || null;
          if (!inDimTarget) {
            if (photoSlugA && localT < 0.24) {
              activePhotoSlug = photoSlugA;
              photoVisibility = 1.0 - THREE.MathUtils.smoothstep(localT, 0.015, 0.22);
            } else if (photoSlugB && localT > 0.74) {
              activePhotoSlug = photoSlugB;
              photoVisibility = THREE.MathUtils.smoothstep(localT, 0.76, 0.98);
            } else if (photoSlugA && idxA === idxB) {
              activePhotoSlug = photoSlugA;
              photoVisibility = 1.0;
            }
          }
        }

        const texEntry = activePhotoSlug ? photoTextureCache.get(activePhotoSlug) : null;
        if (texEntry && photoVisibility > 0.01) {
          if (photoPlaneMat.map !== texEntry.tex) {
            photoPlaneMat.map = texEntry.tex;
            photoPlaneMat.needsUpdate = true;
          }
          photoPlane.scale.set(texEntry.worldW, texEntry.worldH, 1);
          photoPlane.visible = true;
          photoPlaneMat.opacity = photoVisibility * (isDesktop ? 1.0 : 0.94);

          // Ground the hardware physically on the subtle studio floor reflection plinth
          photoStageFloor.visible = true;
          photoStageFloor.position.y = -texEntry.worldH * 0.5 - 0.03;
          const floorW = Math.max(1.85, texEntry.worldW * 1.38);
          photoStageFloor.scale.set(floorW / 2.65, floorW / 2.65, 1);
          photoStageFloorMat.opacity = photoVisibility * 0.85;
        } else {
          photoPlane.visible = false;
          photoPlaneMat.opacity = 0.0;
          photoStageFloor.visible = false;
          photoStageFloorMat.opacity = 0.0;
        }

        // Real DOM <h2> <-> 52,000-Particle pixel-exact handoff for textStage sections (razor-sharp vector text when settled!)
        const domTextEl = document.getElementById('particle-text-target');
        let domTextVis = 1.0;
        let domTextAnchor = null;
        const nearTextStage = Boolean(secA.textStage || secB.textStage);
        if (domTextEl) {
          if (secA.textStage && secB.textStage) {
            domTextVis = 1.0;
          } else if (secA.textStage && localT < 0.24) {
            domTextVis = 1.0 - THREE.MathUtils.smoothstep(localT, 0.01, 0.16);
          } else if (secB.textStage && localT > 0.76) {
            domTextVis = THREE.MathUtils.smoothstep(localT, 0.82, 0.98);
          } else if (nearTextStage) {
            domTextVis = 0.0;
          } else {
            domTextVis = 1.0;
          }
          domTextEl.style.opacity = String(domTextVis);
          lastDomTextVis = domTextVis;
          if (nearTextStage && domTextEl.getBoundingClientRect().width > 20) {
            domTextAnchor = getDomHeadingWorldMetrics(domTextEl);
          }
        }

        // Completely hide 3D particles whenever a dimScene gallery, settled photoPlane, OR settled DOM vector text is displayed
        const dimA = secA.dimScene ? 0.0 : (isDesktop ? 1.0 : (secA.textStage || secA.photoSlug ? 0.96 : 0.42));
        const dimB = secB.dimScene ? 0.0 : (isDesktop ? 1.0 : (secB.textStage || secB.photoSlug ? 0.96 : 0.42));
        const baseOpacity = inDimTarget ? 0.0 : THREE.MathUtils.lerp(dimA, dimB, s);
        const photoParticleFactor = texEntry ? (1.0 - THREE.MathUtils.smoothstep(photoVisibility, 0.22, 0.92)) : 1.0;
        const textParticleFactor = nearTextStage ? (1.0 - THREE.MathUtils.smoothstep(domTextVis, 0.16, 0.90)) : 1.0;
        const targetOpacity = baseOpacity * photoParticleFactor * textParticleFactor;

        if (flightActive || targetOpacity === 0.0 || (nearTextStage && domTextVis > 0.92)) {
          particleUniforms.uOpacityScale.value += (targetOpacity - particleUniforms.uOpacityScale.value) * Math.min(1.0, dtScroll * 20.0);
        } else {
          particleUniforms.uOpacityScale.value += (targetOpacity - particleUniforms.uOpacityScale.value) * Math.min(1.0, dtScroll * 10.0);
        }
        if (targetOpacity < 0.01 && particleUniforms.uOpacityScale.value < 0.02) {
          particleUniforms.uOpacityScale.value = 0.0;
        }
        if (!flightActive && localT === 0.0 && Math.abs(targetOpacity - particleUniforms.uOpacityScale.value) < 0.04) {
          particleUniforms.uOpacityScale.value = targetOpacity;
        }

        // Update right-side indicator & badge when free-scrolling
        if (!flightActive) {
          const nearest = Math.round(THREE.MathUtils.clamp(currentScrollStage, 0, maxIdx));
          updateStageChrome(nearest, false);
        }
        if (scrollProgressBar && maxIdx > 0) {
          const pct = (THREE.MathUtils.clamp(currentScrollStage, 0, maxIdx) / maxIdx) * 100;
          scrollProgressBar.style.height = `${pct.toFixed(1)}%`;
        }

        // Continuous spatial framing — ZERO settle jump!
        const xForSec = (sec) => {
          if (sec.textStage && domTextAnchor) return domTextAnchor.worldX;
          return sideToX(sec.side, isDesktop);
        };
        const yForSec = (sec) => {
          if (sec.textStage && domTextAnchor) return domTextAnchor.worldY;
          return getRestYForSec(sec, isDesktop);
        };
        const viewForSec = (sec) => getRestViewForSec(sec, isDesktop);

        // Continuous photo bob & sway amplitudes (ramped smoothly by photoVisibility — NEVER binary jump!)
        const lockTextPlane = Boolean((secA.textStage && localT < 0.26) || (secB.textStage && localT > 0.74));
        const isArgGlobe = Boolean((secA.model === 'argentina_network' && localT < 0.5) || (secB.model === 'argentina_network' && localT >= 0.5));
        const photoBob = Math.sin(elapsed * 0.72) * 0.036 * photoVisibility * motionScale;
        const baseYawAmp = isArgGlobe ? 0.14 : 0.24;
        const basePitchAmp = isArgGlobe ? 0.030 : 0.052;
        const yawAmp = lockTextPlane ? 0.0 : THREE.MathUtils.lerp(baseYawAmp, 0.11, photoVisibility);
        const pitchAmp = lockTextPlane ? 0.0 : THREE.MathUtils.lerp(basePitchAmp, 0.03, photoVisibility);
        const autoYaw = autoRotateEnabled ? Math.sin(elapsed * 0.30) * yawAmp * motionScale : 0.0;
        const autoPitch = autoRotateEnabled ? Math.sin(elapsed * 0.22 + 1.1) * pitchAmp * motionScale : 0.0;
        const mouseParallax = lockTextPlane ? 0.0 : 1.0;

        if (flightActive && flightRef) {
          // DIRECT C2-CONTINUOUS INTERPOLATION startPose -> endPose (guarantees exact 0.0000 settle jump at flightProgress=1.0!)
          const destIdx = flightRef.toIdx;
          const destSec = currentSections[destIdx];
          const destView = viewForSec(destSec);
          const destFitScale = destSec.textStage ? 1.0 : getViewportFitScale(isDesktop);

          const endX = xForSec(destSec);
          const endY = yForSec(destSec) + photoBob;
          const endZ = destSec.dimScene ? -1.4 : 0.0;
          const endScale = destView.scale * destFitScale;
          const endRotY = THREE.MathUtils.clamp(destView.yaw + autoYaw, -0.68, 0.68);
          const endRotX = THREE.MathUtils.clamp(destView.pitch + autoPitch, -0.28, 0.38);

          const fs = flightS;
          const smoothArc = Math.sin(fs * Math.PI);
          heroGroup.position.set(
            THREE.MathUtils.lerp(flightRef.startHeroPos.x, endX, fs),
            THREE.MathUtils.lerp(flightRef.startHeroPos.y, endY, fs),
            THREE.MathUtils.lerp(flightRef.startHeroPos.z, endZ, fs) - smoothArc * 0.90
          );
          heroGroup.scale.setScalar(THREE.MathUtils.lerp(flightRef.startHeroScale, endScale, fs));
          heroGroup.rotation.y = THREE.MathUtils.lerp(flightRef.startHeroRotY, endRotY, fs);
          heroGroup.rotation.x = THREE.MathUtils.lerp(flightRef.startHeroRotX, endRotX, fs);

          const cEnd = getCameraPreset(destSec, destIdx, isDesktop);
          const bankSign = (flightRef.fromIdx % 2 === 0 ? 1 : -1) * lastFlightDir;
          const dollyOut = smoothArc * 1.95 * motionScale;
          const flightArcX = bankSign * smoothArc * 0.78 * motionScale;
          const flightArcY = smoothArc * 0.30 * motionScale;

          const endCamX = cEnd.x + mouseNormX * 0.30 * motionScale * mouseParallax;
          const endCamY = cEnd.y + mouseNormY * 0.20 * motionScale * mouseParallax + Math.sin(elapsed * 0.38) * 0.05 * motionScale * mouseParallax;
          const endCamZ = cEnd.z;
          const endRoll = cEnd.roll * motionScale;

          camera.position.set(
            THREE.MathUtils.lerp(flightRef.startCamPos.x, endCamX, fs) + flightArcX,
            THREE.MathUtils.lerp(flightRef.startCamPos.y, endCamY, fs) + flightArcY,
            THREE.MathUtils.lerp(flightRef.startCamPos.z, endCamZ, fs) + dollyOut
          );
          camLookCurrent.set(
            THREE.MathUtils.lerp(flightRef.startCamLook.x, cEnd.lookX, fs),
            THREE.MathUtils.lerp(flightRef.startCamLook.y, cEnd.lookY, fs),
            0.0
          );
          camera.lookAt(camLookCurrent);
          const flightBank = (lockTextPlane ? 0.0 : bankSign * smoothArc * 0.048) * motionScale;
          camera.rotation.z = THREE.MathUtils.lerp(flightRef.startCamRoll, endRoll, fs) + flightBank;
        } else {
          // Settled & free-scroll smooth continuous tracking (exact match with flightRef endPose -> zero handoff seam!)
          const targetX = THREE.MathUtils.lerp(xForSec(secA), xForSec(secB), s);
          const targetY = THREE.MathUtils.lerp(yForSec(secA), yForSec(secB), s) + photoBob;
          const targetZ = THREE.MathUtils.lerp(secA.dimScene ? -1.4 : 0.0, secB.dimScene ? -1.4 : 0.0, s) - transitionPeak * 0.85;

          const posAlpha = Math.min(1.0, dtScroll * (nearTextStage ? 14.0 : 8.5));
          heroGroup.position.x = THREE.MathUtils.lerp(heroGroup.position.x, targetX, posAlpha);
          heroGroup.position.y = THREE.MathUtils.lerp(heroGroup.position.y, targetY, posAlpha);
          heroGroup.position.z = THREE.MathUtils.lerp(heroGroup.position.z, targetZ, posAlpha);

          const vA = viewForSec(secA);
          const vB = viewForSec(secB);
          const baseYaw = THREE.MathUtils.clamp(THREE.MathUtils.lerp(vA.yaw, vB.yaw, s), -0.48, 0.48);
          const basePitch = THREE.MathUtils.clamp(THREE.MathUtils.lerp(vA.pitch, vB.pitch, s), -0.22, 0.34);
          const viewportFitScale = (secA.textStage && localT < 0.25) || (secB.textStage && localT > 0.75)
            ? 1.0
            : getViewportFitScale(isDesktop);
          const targetScale = THREE.MathUtils.lerp(vA.scale, vB.scale, s) * viewportFitScale;
          heroGroup.scale.setScalar(THREE.MathUtils.lerp(heroGroup.scale.x, targetScale, posAlpha));

          const targetRotY = THREE.MathUtils.clamp(baseYaw + autoYaw, -0.68, 0.68);
          const targetRotX = THREE.MathUtils.clamp(basePitch + autoPitch, -0.28, 0.38);
          const rotAlpha = Math.min(1.0, dtScroll * (lockTextPlane ? 12.0 : 6.0));
          heroGroup.rotation.y = THREE.MathUtils.lerp(heroGroup.rotation.y, targetRotY, rotAlpha);
          heroGroup.rotation.x = THREE.MathUtils.lerp(heroGroup.rotation.x, targetRotX, rotAlpha);

          const cA = getCameraPreset(secA, idxA, isDesktop);
          const cB = getCameraPreset(secB, idxB, isDesktop);
          const activePeak = swapActive ? Math.sin(swapMorph * Math.PI) : transitionPeak;
          const bankSign = (idxA % 2 === 0 ? 1 : -1) * lastFlightDir;
          const dollyOut = activePeak * (swapActive ? 0.14 : 1.75) * motionScale;
          const flightArcX = (swapActive ? 0.0 : bankSign * activePeak * 0.65) * motionScale;
          const flightArcY = (swapActive ? 0.0 : activePeak * 0.28) * motionScale;

          camPosTarget.set(
            THREE.MathUtils.lerp(cA.x, cB.x, s) + flightArcX + mouseNormX * 0.30 * motionScale * mouseParallax,
            THREE.MathUtils.lerp(cA.y, cB.y, s) + flightArcY + mouseNormY * 0.20 * motionScale * mouseParallax + Math.sin(elapsed * 0.38) * 0.05 * motionScale * mouseParallax,
            THREE.MathUtils.lerp(cA.z, cB.z, s) + dollyOut
          );
          camLookTarget.set(
            THREE.MathUtils.lerp(cA.lookX, cB.lookX, s),
            THREE.MathUtils.lerp(cA.lookY, cB.lookY, s),
            0.0
          );
          const camAlpha = Math.min(1.0, dtScroll * 6.5);
          camera.position.lerp(camPosTarget, camAlpha);
          camLookCurrent.lerp(camLookTarget, camAlpha);
          camera.lookAt(camLookCurrent);
          const flightBank = (swapActive || lockTextPlane ? 0.0 : bankSign * activePeak * 0.045) * motionScale;
          const targetRoll = (THREE.MathUtils.lerp(cA.roll, cB.roll, s) + flightBank) * motionScale;
          camera.rotation.z = THREE.MathUtils.lerp(camera.rotation.z, targetRoll, camAlpha);
        }
      }

      // Orbital Warp-Streak Deep Space Starfield synced to the exact chapter timeline
      lastStarFlight = orbitalStarfield.update(
        starSection,
        elapsed,
        starMorph,
        mouseNormX,
        mouseNormY,
        prefersReducedMotion,
        lastFlightDir
      );

      currentColorMode += (targetColorMode - currentColorMode) * Math.min(1.0, dt * 6.0);
      particleUniforms.uColorMode.value = currentColorMode;

      particleUniforms.uHoverPos.value.lerp(targetHoverPos, Math.min(1.0, dt * 10.0));
      particleUniforms.uHoverActive.value += (hoverTargetActive - particleUniforms.uHoverActive.value) * Math.min(1.0, dt * 8.0);

      if (resetAnimating) {
        resetAnimating = false;
      }

      composer.render();

      // Dismiss showroom entrance curtain cleanly right after WebGL Frame 1 paints
      if (!window._powerIntroDismissed) {
        window._powerIntroDismissed = true;
        const introEl = document.getElementById('power-intro');
        if (introEl) {
          setTimeout(() => introEl.classList.add('is-done'), prefersReducedMotion ? 0 : 480);
        }
      }
    }

    function boot() {
      if (animStarted) return;
      animStarted = true;
      navigateTo(resolveInitialRoute(), false);
      // Warm cache for all 10 compact Omega studio cutouts (~350 KB total) so Vitrina switching is instant
      setTimeout(() => {
        for (const prod of OMEGA_PRODUCTS) {
          const im = new Image();
          im.decoding = 'async';
          im.src = prod.image;
        }
      }, 250);
      animate();
    }

    window.onload = boot;
    if (document.readyState === 'complete') boot();
