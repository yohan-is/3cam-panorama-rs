//! 자동 보정: 세 장의 사진에서 좌·중·우 순서와 양옆 카메라의 각도(좌우, 상하, 회전)를 찾는다.
//! server.py의 계산을 OpenCV·SciPy 없이 그대로 옮긴 것. 두 카메라가 같이 찍은 구간에서
//! 윤곽(밝기 변화)이 가장 잘 포개지는 각도를 고른다. 각도 규칙은 셰이더 toCam과 같다.

pub struct Img { pub w: usize, pub h: usize, pub rgb: Vec<u8> }
pub struct Result3 { pub order: [usize; 3], pub score: [f32; 2], pub left: [f32; 3], pub right: [f32; 3] }

struct Grad { w: usize, h: usize, gx: Vec<f32>, gy: Vec<f32> }

/// 가장자리 밖은 거울처럼 접어서 읽음 (OpenCV 기본값 BORDER_REFLECT_101)
fn refl(i: isize, n: usize) -> usize {
    let n = n as isize;
    let i = if i < 0 { -i } else if i >= n { 2 * n - 2 - i } else { i };
    i.clamp(0, n - 1) as usize
}

/// 흑백 -> (절반 축소) -> 흐리게 -> 가로·세로 윤곽
fn grad(im: &Img, half: bool, sigma: f32) -> Grad {
    let mut g: Vec<f32> = im.rgb.chunks_exact(3).map(|p| 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32).collect();
    let (mut w, mut h) = (im.w, im.h);
    if half {
        let (w2, h2) = (w / 2, h / 2);
        let mut o = vec![0.0; w2 * h2];
        for y in 0..h2 { for x in 0..w2 {
            o[y * w2 + x] = (g[2 * y * w + 2 * x] + g[2 * y * w + 2 * x + 1] + g[(2 * y + 1) * w + 2 * x] + g[(2 * y + 1) * w + 2 * x + 1]) / 4.0;
        } }
        (g, w, h) = (o, w2, h2);
    }
    // 가우시안 흐림 (가로, 세로 따로). 커널 크기는 OpenCV와 같게 6σ+1
    let r = (((sigma * 6.0 + 1.0).round() as usize | 1) / 2) as isize;
    let k: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let ks: f32 = k.iter().sum();
    let mut t = vec![0.0; w * h];
    for y in 0..h { for x in 0..w {
        t[y * w + x] = (-r..=r).map(|d| k[(d + r) as usize] * g[y * w + refl(x as isize + d, w)]).sum::<f32>() / ks;
    } }
    for y in 0..h { for x in 0..w {
        g[y * w + x] = (-r..=r).map(|d| k[(d + r) as usize] * t[refl(y as isize + d, h) * w + x]).sum::<f32>() / ks;
    } }
    // 소벨 3x3
    let p = |x: isize, y: isize| g[refl(y, h) * w + refl(x, w)];
    let (mut gx, mut gy) = (vec![0.0; w * h], vec![0.0; w * h]);
    for y in 0..h as isize { for x in 0..w as isize {
        let i = y as usize * w + x as usize;
        gx[i] = p(x + 1, y - 1) + 2.0 * p(x + 1, y) + p(x + 1, y + 1) - p(x - 1, y - 1) - 2.0 * p(x - 1, y) - p(x - 1, y + 1);
        gy[i] = p(x - 1, y + 1) + 2.0 * p(x, y + 1) + p(x + 1, y + 1) - p(x - 1, y - 1) - 2.0 * p(x, y - 1) - p(x + 1, y - 1);
    } }
    Grad { w, h, gx, gy }
}

/// score(yaw, pitch, roll): 옆 카메라가 그 각도라고 할 때, 가운데 화면의 윤곽과 옆 화면의 윤곽이 얼마나 일치하는가 (-1~1)
struct Scorer<'a> { gs: &'a Grad, tx: f32, rays: Vec<[f32; 3]>, tgt: Vec<[f32; 2]>, need: usize }

impl<'a> Scorer<'a> {
    fn new(gs: &'a Grad, gm: &Grad, tx: f32, step: usize) -> Self {
        let (w, h) = (gm.w as f32, gm.h as f32);
        let a = w / h;
        let (mut rays, mut tgt) = (Vec::new(), Vec::new());
        // ponytail: 아래 30%는 제외 - 장치가 놓인 책상은 너무 가까워서 카메라마다 위치가 크게 달라 보임(시차).
        // 중간 거리 가구는 일부러 남김: 먼 벽만 맞추면 이음새에서 의자가 두 겹으로 보였음. 장치를 옮기면 이 범위를 조정.
        let mut y = 0.04 * h;
        while y < 0.7 * h {
            let mut x = 2.0;
            while x < w - 2.0 {
                rays.push([(2.0 * x / w - 1.0) * tx, (1.0 - 2.0 * y / h) * tx / a, 1.0]);
                let i = y as usize * gm.w + x as usize;
                tgt.push([gm.gx[i], gm.gy[i]]);
                x += step as f32;
            }
            y += step as f32;
        }
        let need = (0.04 * rays.len() as f32) as usize; // 화면 폭의 4% 이상은 겹쳐야 함
        Scorer { gs, tx, rays, tgt, need }
    }

    fn score(&self, yaw: f32, pitch: f32, roll: f32) -> f32 {
        const D: f32 = std::f32::consts::PI / 180.0;
        let (cy, sy, cp, sp, cr, sr) = ((yaw * D).cos(), (yaw * D).sin(), (pitch * D).cos(), (pitch * D).sin(), (roll * D).cos(), (roll * D).sin());
        let (w, h) = (self.gs.w as f32, self.gs.h as f32);
        let ty = self.tx / (w / h);
        let (mut ab, mut aa, mut bb, mut n) = (0.0f64, 0.0f64, 0.0f64, 0usize);
        for (r, t) in self.rays.iter().zip(&self.tgt) {
            // toCam: 좌우 -> 상하 -> 회전
            let (x, y, z) = (cy * r[0] - sy * r[2], r[1], sy * r[0] + cy * r[2]);
            let (y, z) = (cp * y - sp * z, sp * y + cp * z);
            let (x, y) = (cr * x + sr * y, -sr * x + cr * y);
            if z <= 0.0 { continue; }
            let (px, py) = ((x / z / self.tx + 1.0) * w / 2.0, (1.0 - y / z / ty) * h / 2.0);
            if !(px > 2.0 && px < w - 3.0 && py > 2.0 && py < h - 3.0) { continue; }
            // 주변 4화소를 섞어 읽음
            let (x0, y0) = (px as usize, py as usize);
            let (fx, fy) = (px - x0 as f32, py - y0 as f32);
            let i = y0 * self.gs.w + x0;
            let bl = |v: &[f32]| (v[i] * (1.0 - fx) + v[i + 1] * fx) * (1.0 - fy) + (v[i + self.gs.w] * (1.0 - fx) + v[i + self.gs.w + 1] * fx) * fy;
            let (a0, a1) = (bl(&self.gs.gx) as f64, bl(&self.gs.gy) as f64);
            ab += a0 * t[0] as f64 + a1 * t[1] as f64;
            aa += a0 * a0 + a1 * a1;
            bb += (t[0] * t[0] + t[1] * t[1]) as f64;
            n += 1;
        }
        if n < self.need { -1.0 } else { (ab / (aa.sqrt() * bb.sqrt() + 1e-9)) as f32 }
    }
}

/// 넓게 훑기. side=-1: gs가 gm의 왼쪽 카메라, +1: 오른쪽. (점수, 좌우, 상하)
fn coarse(gs: &Grad, gm: &Grad, side: f32, fov: f32, tx: f32) -> (f32, f32, f32) {
    let sc = Scorer::new(gs, gm, tx, 3);
    let mut best = (-1.0, 0.0, 0.0);
    let mut yaw = 0.45 * fov;
    while yaw < 0.97 * fov {
        for k in 0..=20 {
            let pitch = -5.0 + 0.5 * k as f32;
            let s = sc.score(side * yaw, pitch, 0.0);
            if s > best.0 { best = (s, side * yaw, pitch); }
        }
        yaw += 0.25;
    }
    best
}

/// Nelder-Mead 최소화 (SciPy와 같은 계수와 종료 조건). 반환: (최소점, 최솟값)
fn nelder_mead(f: impl Fn([f32; 3]) -> f32, mut s: [[f32; 3]; 4], xatol: f32, fatol: f32, maxiter: usize) -> ([f32; 3], f32) {
    let mut v: [f32; 4] = std::array::from_fn(|i| f(s[i]));
    let mix = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] { std::array::from_fn(|k| a[k] + t * (b[k] - a[k])) };
    for _ in 0..maxiter {
        let mut idx = [0, 1, 2, 3];
        idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
        (s, v) = (idx.map(|i| s[i]), idx.map(|i| v[i]));
        let dx = (1..4).flat_map(|i| (0..3).map(move |k| (i, k))).map(|(i, k)| (s[i][k] - s[0][k]).abs()).fold(0.0, f32::max);
        if dx <= xatol && (v[3] - v[0]).abs() <= fatol { break; }
        let c: [f32; 3] = std::array::from_fn(|k| (s[0][k] + s[1][k] + s[2][k]) / 3.0);
        let xr = mix(c, s[3], -1.0);
        let fr = f(xr);
        if fr < v[0] {
            let xe = mix(c, s[3], -2.0);
            let fe = f(xe);
            if fe < fr { (s[3], v[3]) = (xe, fe); } else { (s[3], v[3]) = (xr, fr); }
        } else if fr < v[2] {
            (s[3], v[3]) = (xr, fr);
        } else {
            let xc = mix(c, s[3], if fr < v[3] { -0.5 } else { 0.5 }); // 바깥쪽 / 안쪽 수축
            let fc = f(xc);
            if (fr < v[3] && fc <= fr) || (fr >= v[3] && fc < v[3]) { (s[3], v[3]) = (xc, fc); }
            else { for i in 1..4 { s[i] = mix(s[0], s[i], 0.5); v[i] = f(s[i]); } }
        }
    }
    let b = (0..4).min_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
    (s[b], v[b])
}

pub fn calibrate(frames: &[Img; 3], fov: f32) -> Result3 {
    let tx = (fov.to_radians() / 2.0).tan();
    let gc: Vec<Grad> = frames.iter().map(|f| grad(f, true, 3.0)).collect();
    // 1) 순서: left[a][b] = "a가 b의 왼쪽에 있다"가 얼마나 잘 맞는가
    let mut left = [[(-1.0f32, 0.0f32, 0.0f32); 3]; 3];
    for a in 0..3 { for b in 0..3 { if a != b { left[a][b] = coarse(&gc[a], &gc[b], -1.0, fov, tx); } } }
    let perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    let order = *perms.iter().max_by(|p, q| (left[p[0]][p[1]].0 + left[p[1]][p[2]].0).total_cmp(&(left[q[0]][q[1]].0 + left[q[1]][q[2]].0))).unwrap();
    let [l, m, r] = order;
    // 2) 양옆 카메라를 원본 해상도에서 가운데 카메라에 정밀하게 맞춤
    let gm = grad(&frames[m], false, 2.0);
    let fit = |s: usize, start: (f32, f32, f32)| {
        let gs = grad(&frames[s], false, 2.0);
        let sc = Scorer::new(&gs, &gm, tx, 2);
        let (_, y0, p0) = start;
        let (x, v) = nelder_mead(|p| -sc.score(p[0], p[1], p[2]), [[y0, p0, 0.0], [y0 + 0.3, p0, 0.0], [y0, p0 + 0.3, 0.0], [y0, p0, 1.0]], 0.01, 1e-4, 300);
        (x.map(|a| (a * 100.0).round() / 100.0), -v)
    };
    let (left_a, ls) = fit(l, left[l][m]);
    let (right_a, rs) = fit(r, coarse(&gc[r], &gc[m], 1.0, fov, tx));
    Result3 { order, score: [ls, rs], left: left_a, right: right_a }
}
