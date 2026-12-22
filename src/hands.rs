//! 손 인식: MediaPipe 손 모델 2개(손바닥 찾기 -> 관절 21개)를 tract(순수 Rust 실행기)로 돌린다.
//! 모델 파일은 exe 안에 들어가므로 인터넷도 별도 파일도 필요 없다.
use tract_tflite::prelude::*;

pub type Frame = (u32, u32, Vec<u8>); // 너비, 높이, RGB

pub struct Hand {
    pub pts: [[f32; 2]; 21], // 관절 위치, 프레임 안에서 0..1
    pub name: &'static str,
}

type Net = Box<dyn Fn(Vec<f32>, usize) -> Vec<Vec<f32>> + Send>;
fn load(bytes: &[u8]) -> Net {
    let m = tract_tflite::tflite().model_for_read(&mut std::io::Cursor::new(bytes)).unwrap().into_optimized().unwrap().into_runnable().unwrap();
    Box::new(move |v, s| {
        let t = Tensor::from_shape(&[1, s, s, 3], &v).unwrap();
        m.run(tvec!(t.into())).unwrap().iter().map(|o| o.to_plain_array_view::<f32>().unwrap().iter().copied().collect()).collect()
    })
}

/// 프레임의 (x, y) 화소 위치 색을 0..1로 (두 점 사이는 보간, 화면 밖은 검정)
fn samp(f: &Frame, x: f32, y: f32, out: &mut Vec<f32>) {
    let (w, h) = (f.0 as i32, f.1 as i32);
    let (x, y) = (x - 0.5, y - 0.5);
    let (x0, y0) = (x.floor() as i32, y.floor() as i32);
    if x0 < 0 || y0 < 0 || x0 + 1 >= w || y0 + 1 >= h { return out.extend([0.0; 3]); }
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let p = |xx: i32, yy: i32, c: usize| f.2[((yy * w + xx) * 3) as usize + c] as f32;
    for c in 0..3 {
        let top = p(x0, y0, c) * (1.0 - fx) + p(x0 + 1, y0, c) * fx;
        let bot = p(x0, y0 + 1, c) * (1.0 - fx) + p(x0 + 1, y0 + 1, c) * fx;
        out.push((top * (1.0 - fy) + bot * fy) / 255.0);
    }
}

pub struct Detector { palm: Net, mark: Net, anchors: Vec<[f32; 2]> }

impl Detector {
    pub fn new() -> Self {
        // 손바닥 모델의 기준점 2016개: 24x24 격자에 2개씩, 12x12 격자에 6개씩 (모델 설계에 정해진 값)
        let mut anchors = Vec::new();
        for (n, per) in [(24, 2), (12, 6)] {
            for y in 0..n { for x in 0..n { for _ in 0..per { anchors.push([(x as f32 + 0.5) / n as f32, (y as f32 + 0.5) / n as f32]); } } }
        }
        Detector { palm: load(include_bytes!("../models/hand_detector.tflite")), mark: load(include_bytes!("../models/hand_landmarks_detector.tflite")), anchors }
    }

    /// 프레임에서 손을 최대 2개 찾음
    pub fn run(&self, f: &Frame) -> Vec<Hand> {
        // 1) 손바닥 찾기: 프레임을 정사각형(위아래 여백)으로 만들어 192x192로 줄여 넣음
        let (w, h) = (f.0 as f32, f.1 as f32);
        let side = w.max(h);
        let (ox, oy) = ((w - side) / 2.0, (h - side) / 2.0);
        let mut inp = Vec::with_capacity(192 * 192 * 3);
        for v in 0..192 { for u in 0..192 { samp(f, ox + (u as f32 + 0.5) / 192.0 * side, oy + (v as f32 + 0.5) / 192.0 * side, &mut inp); } }
        let out = (self.palm)(inp, 192);
        let (boxes, scores) = if out[0].len() > out[1].len() { (&out[0], &out[1]) } else { (&out[1], &out[0]) };

        // 후보: [점수, 중심x, 중심y, 크기, 손목x, 손목y, 중지뿌리x, 중지뿌리y] (프레임 화소 단위)
        let mut cand: Vec<[f32; 8]> = Vec::new();
        for (i, a) in self.anchors.iter().enumerate() {
            if scores[i] < 0.0 { continue; } // 확률 50% 미만
            let r = &boxes[i * 18..i * 18 + 18];
            let (px, py) = (|v: f32| ox + (v / 192.0 + a[0]) * side, |v: f32| oy + (v / 192.0 + a[1]) * side);
            cand.push([scores[i], px(r[0]), py(r[1]), r[2].max(r[3]) / 192.0 * side, px(r[4]), py(r[5]), px(r[8]), py(r[9])]);
        }
        cand.sort_by(|a, b| b[0].total_cmp(&a[0]));
        let mut keep: Vec<[f32; 8]> = Vec::new();
        for c in cand { // 같은 손을 가리키는 후보는 점수가 가장 높은 것만 남김
            let near = |k: &[f32; 8]| (k[1] - c[1]).abs().max((k[2] - c[2]).abs()) < (k[3] + c[3]) * 0.3;
            if keep.len() < 2 && !keep.iter().any(near) { keep.push(c); }
        }

        // 2) 관절 찾기: 손목->중지 방향이 위로 가게 돌려서, 손 전체가 들어가게 넓혀 224x224로 잘라 넣음
        let mut hands = Vec::new();
        for [_, cx, cy, size, x0, y0, x2, y2] in keep {
            let rot = std::f32::consts::FRAC_PI_2 - (-(y2 - y0)).atan2(x2 - x0);
            let (s, c) = rot.sin_cos();
            let (cx, cy, size) = (cx + 0.5 * size * s, cy - 0.5 * size * c, size * 2.6);
            let mut inp = Vec::with_capacity(224 * 224 * 3);
            for v in 0..224 { for u in 0..224 {
                let (a, b) = (((u as f32 + 0.5) / 224.0 - 0.5) * size, ((v as f32 + 0.5) / 224.0 - 0.5) * size);
                samp(f, cx + a * c - b * s, cy + a * s + b * c, &mut inp);
            } }
            let out = (self.mark)(inp, 224);
            // 출력 4개: 관절(화소 단위, 63개 값) / 손일 확률 / 왼손·오른손 / 관절(미터 단위). 화소 단위 쪽이 값이 큼
            let Some(lm) = out.iter().filter(|o| o.len() == 63).max_by(|a, b| a[0].abs().total_cmp(&b[0].abs())) else { continue };
            let present = out.iter().find(|o| o.len() == 1).map_or(0.0, |o| o[0]);
            if present < 0.5 { continue; }
            let pts: [[f32; 2]; 21] = std::array::from_fn(|i| {
                let (a, b) = ((lm[i * 3] / 224.0 - 0.5) * size, (lm[i * 3 + 1] / 224.0 - 0.5) * size);
                [(cx + a * c - b * s) / w, (cy + a * s + b * c) / h]
            });
            hands.push(Hand { name: gesture(&pts, w / h), pts });
        }
        hands
    }
}

/// 제스처 이름: 손가락이 펴졌는지를 관절 위치로 판단.
// ponytail: MediaPipe 제스처 분류 모델 대신 규칙으로 판별. 손가락이 카메라 쪽을 향하면 틀릴 수 있음.
// 더 정확해야 하면 gesture_embedder / canned_gesture_classifier 모델을 붙일 것
fn gesture(p: &[[f32; 2]; 21], aspect: f32) -> &'static str {
    let d = |a: usize, b: usize| ((p[a][0] - p[b][0]) * aspect).hypot(p[a][1] - p[b][1]);
    let ext = |tip: usize, pip: usize| d(tip, 0) > d(pip, 0) * 1.2; // 끝이 손목에서 충분히 멀면 편 것
    let (thumb, i, m, r, k) = (d(4, 17) > d(2, 17) * 1.15 && d(4, 5) > d(3, 5), ext(8, 6), ext(12, 10), ext(16, 14), ext(20, 18));
    match (thumb, i, m, r, k) {
        (_, true, true, true, true) => "손바닥",
        (true, false, false, false, false) => {
            let (dx, dy) = ((p[4][0] - p[2][0]) * aspect, p[4][1] - p[2][1]);
            if dy.abs() < dx.abs() { "손" } else if dy < 0.0 { "엄지 위" } else { "엄지 아래" }
        }
        (false, false, false, false, false) => "주먹",
        (_, true, false, false, false) => "검지",
        (_, true, true, false, false) => "브이",
        (true, true, false, false, true) => "아이 러브 유",
        _ => "손",
    }
}

/// --hands a.jpg ... : 사진에서 손을 찾아 결과를 출력하고, 관절을 찍은 그림을 out/hands_N.png로 저장 (점검용)
pub fn check(paths: &[String]) {
    let det = Detector::new();
    for (n, path) in paths.iter().enumerate() {
        let mut im = image::open(path).expect("사진을 열 수 없습니다").to_rgb8();
        let f: Frame = (im.width(), im.height(), im.as_raw().clone());
        let t = std::time::Instant::now();
        let hands = det.run(&f);
        println!("{path}: 손 {}개 ({:.0} ms)", hands.len(), t.elapsed().as_secs_f32() * 1000.0);
        for hd in &hands {
            let (xs, ys) = (hd.pts.map(|p| p[0] * f.0 as f32), hd.pts.map(|p| p[1] * f.1 as f32));
            println!("  {}  x {:.0}~{:.0}  y {:.0}~{:.0}", hd.name, xs.iter().fold(1e9, |a: f32, &b| a.min(b)), xs.iter().fold(0f32, |a, &b| a.max(b)),
                ys.iter().fold(1e9, |a: f32, &b| a.min(b)), ys.iter().fold(0f32, |a, &b| a.max(b)));
            for i in 0..21 { for dy in -4..=4 { for dx in -4..=4 {
                let (x, y) = (xs[i] as i32 + dx, ys[i] as i32 + dy);
                if x >= 0 && y >= 0 && (x as u32) < f.0 && (y as u32) < f.1 { im.put_pixel(x as u32, y as u32, image::Rgb(if i % 4 == 0 && i > 0 { [255, 255, 0] } else { [255, 0, 0] })); }
            } } }
        }
        im.save(format!("out/hands_{n}.png")).unwrap();
    }
}
