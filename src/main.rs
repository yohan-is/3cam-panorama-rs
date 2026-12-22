//! 3-카메라 파노라마 (Rust 독립 실행판)
//!
//!   pano                      USB 카메라 3대를 열어 이어 붙인 화면을 띄움
//!   pano --test               카메라 없이 격자 무늬로 렌더링만 확인 (설정 파일을 읽거나 쓰지 않음)
//!   pano --shot out.png       몇 초 뒤 창을 PNG로 저장하고 종료 (동작 점검용). --panel 설정 창 열기, --autocal 자동 보정 실행
//!   pano --calib a b c        사진 3장으로 자동 보정 계산만 해서 출력 (점검용)
//!   pano --probe              카메라 목록을 출력하고 한 대씩 열어 봄 (문제 진단용)
//!
//! 각도 규칙은 index.html / server.py와 같다: x 오른쪽, y 위, z 정면, 좌우 각도가 양수면 오른쪽을 본다.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod calib;
mod hands;

use eframe::{egui, egui_glow, glow};
use glow::HasContext as _;
use serde::{Deserialize, Serialize};
use std::sync::{atomic::{AtomicBool, Ordering}, mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

const D: f32 = std::f32::consts::PI / 180.0;
const NAMES: [&str; 3] = ["왼쪽", "가운데", "오른쪽"];
const BG: egui::Color32 = egui::Color32::from_rgb(11, 13, 16);
const OK: egui::Color32 = egui::Color32::from_rgb(62, 207, 142);
const ERR: egui::Color32 = egui::Color32::from_rgb(255, 107, 107);
const MUTED: egui::Color32 = egui::Color32::from_rgb(141, 150, 163);

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
struct Cam { yaw: f32, pitch: f32, roll: f32, fov: f32, k1: f32, on: bool }

/// 저장되는 설정 (실행 파일 옆 pano-config.json)
#[derive(Clone, PartialEq, Serialize, Deserialize)]
struct Cfg {
    order: [usize; 3], // 자리(좌·중·우)마다 몇 번째 장치를 쓰는가
    cams: [Cam; 3],    // 자리별 각도. 순서를 바꿔도 각도는 자리에 남음
    yaw: f32, pitch: f32, fov: f32, // 지금 보는 방향 (°)
    blend: f32,
    tone: bool,
    #[serde(default = "yes")] // 예전 설정 파일에는 없는 항목
    hands: bool,
}
fn yes() -> bool { true }
impl Default for Cfg {
    fn default() -> Self {
        // 2026-12-22 측정값 [좌우, 상하, 회전]°, 가운데 카메라 기준 (index.html과 같은 값). 카메라를 다시 움직이면 재보정 필요
        let cams = [[-34.34, -0.52, 0.22], [0.0, 0.0, 0.0], [31.93, 1.54, -0.08]]
            .map(|[yaw, pitch, roll]| Cam { yaw, pitch, roll, fov: 40.05, k1: 0.0, on: true });
        Cfg { order: [0, 1, 2], cams, yaw: 0.0, pitch: 0.0, fov: 60.0, blend: 0.15, tone: true, hands: true }
    }
}
fn cfg_path() -> std::path::PathBuf { std::env::current_exe().unwrap_or_default().with_file_name("pano-config.json") }

type Frame = Arc<(u32, u32, Vec<u8>)>; // 너비, 높이, RGB
/// 카메라 스레드가 최신 프레임을 넣어 두는 곳
#[derive(Default)]
struct Slot { fresh: Option<Frame>, last: Option<Frame>, status: String, hands: Vec<hands::Hand> }
type Shared = Arc<Mutex<Slot>>;

// ---------- 카메라 ----------
fn spawn_cam(index: nokhwa::utils::CameraIndex, slot: Shared, ctx: egui::Context) {
    use nokhwa::pixel_format::RgbFormat;
    std::thread::spawn(move || {
        let set = |s: String| slot.lock().unwrap().status = s;
        set("여는 중".into());
        let mut cam = match open_cam(index) {
            Ok(c) => c,
            Err(e) => return set(format!("오류: {e}")),
        };
        let (mut t0, mut n, mut fps) = (Instant::now(), 0, 0);
        loop {
            match cam.frame().and_then(|f| f.decode_image::<RgbFormat>()) {
                Ok(img) => {
                    n += 1;
                    if t0.elapsed() >= Duration::from_secs(1) { (fps, n, t0) = (n, 0, Instant::now()); }
                    let f: Frame = Arc::new((img.width(), img.height(), img.into_raw()));
                    let mut s = slot.lock().unwrap();
                    s.status = format!("{}×{} {}fps", f.0, f.1, fps);
                    s.last = Some(f.clone());
                    s.fresh = Some(f);
                    drop(s);
                    ctx.request_repaint();
                }
                Err(e) => { set(format!("오류: {e}")); std::thread::sleep(Duration::from_millis(500)); }
            }
        }
    });
}

/// 카메라를 열고 스트림을 시작. 형식은 직접 고름: MJPEG(3대가 USB를 나눠 써도 대역폭이 남음) 중
/// 1280x720에 가장 가까운 해상도, 그 안에서 30fps 이하 최고 속도. (nokhwa의 'Closest'는 1fps를 골랐음)
fn open_cam(index: nokhwa::utils::CameraIndex) -> Result<nokhwa::Camera, nokhwa::NokhwaError> {
    use nokhwa::{pixel_format::RgbFormat, utils::*, Camera};
    let mut cam = Camera::new(index, RequestedFormat::new::<RgbFormat>(RequestedFormatType::None))?;
    let best = cam.compatible_camera_formats()?.into_iter()
        .filter(|f| f.format() == FrameFormat::MJPEG && f.frame_rate() <= 30)
        .min_by_key(|f| ((f.resolution().width() as i32 - 1280).abs() + (f.resolution().height() as i32 - 720).abs(), -(f.frame_rate() as i32)));
    if let Some(f) = best { cam.set_camera_requset(RequestedFormat::new::<RgbFormat>(RequestedFormatType::Exact(f)))?; }
    cam.open_stream()?;
    Ok(cam)
}

fn test_frame(i: usize) -> Frame {
    let (w, h, base) = (1280u32, 720u32, [[120u8, 30, 30], [30, 110, 30], [30, 30, 120]][i]);
    let mut v = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h { for x in 0..w { v.extend(if x % 80 < 2 || y % 80 < 2 { [255; 3] } else { base }); } }
    Arc::new((w, h, v))
}

/// 세상 방향 -> 카메라 좌표 (셰이더 toCam과 같은 규칙)
fn to_cam(c: &Cam, [x, y, z]: [f32; 3]) -> [f32; 3] {
    let (s, co) = (c.yaw * D).sin_cos();
    let (x, z) = (co * x - s * z, s * x + co * z);
    let (s, co) = (c.pitch * D).sin_cos();
    let (y, z) = (co * y - s * z, s * y + co * z);
    let (s, co) = (c.roll * D).sin_cos();
    [co * x + s * y, -s * x + co * y, z]
}

/// 카메라 좌표 -> 세상 방향 (to_cam의 반대)
fn from_cam(c: &Cam, [x, y, z]: [f32; 3]) -> [f32; 3] {
    let (s, co) = (c.roll * D).sin_cos();
    let (x, y) = (co * x - s * y, s * x + co * y);
    let (s, co) = (c.pitch * D).sin_cos();
    let (y, z) = (co * y + s * z, -s * y + co * z);
    let (s, co) = (c.yaw * D).sin_cos();
    [co * x + s * z, y, -s * x + co * z]
}

/// 세상 방향(좌우, 상하 °) -> 그 카메라 프레임 속 화소의 위치 (화면 밖이면 None)
fn pix(c: &Cam, f: &Frame, yaw: f32, pit: f32) -> Option<usize> {
    let [x, y, z] = to_cam(c, [(yaw * D).sin() * (pit * D).cos(), (pit * D).sin(), (yaw * D).cos() * (pit * D).cos()]);
    let (w, h, tx) = (f.0 as f32, f.1 as f32, (c.fov * D / 2.0).tan());
    let (qx, qy) = (x / z / tx, y / z / (tx / (w / h))); // ponytail: 왜곡(k1)은 무시, 평균색에는 영향이 작음
    if z <= 0.0 || qx.abs() > 0.96 || qy.abs() > 0.96 { return None; }
    Some((((0.5 - qy * 0.5) * (h - 1.0)).round() as usize * f.0 as usize + ((qx * 0.5 + 0.5) * (w - 1.0)).round() as usize) * 3)
}

// ---------- 셰이더 (index.html의 WebGL 셰이더를 그대로 옮김) ----------
const VS: &str = "void main(){ vec2 v[3] = vec2[3](vec2(-1.,-1.), vec2(3.,-1.), vec2(-1.,3.)); gl_Position = vec4(v[gl_VertexID], 0., 1.); }";
const FS: &str = r#"
#ifdef GL_ES
precision highp float;
#endif
uniform sampler2D uT0,uT1,uT2;
uniform vec3 uYPR[3];   // 카메라 yaw,pitch,roll (rad)
uniform vec3 uLens[3];  // tan(hfov/2), 종횡비, k1(방사 왜곡)
uniform float uOn[3];
uniform vec3 uGain[3];  // 카메라별 밝기·색 배율
uniform vec4 uRect;     // 그릴 영역 (px, 창 왼쪽 아래 기준)
uniform int uMode;      // 0 파노라마(등장방형), 1 시야(원근)
uniform float uSpan,uPanoC,uBlend,uViewAspect;
uniform vec3 uView;     // yaw, pitch, tan(hfov/2)
uniform vec2 uEdge;     // 시야 테두리 두께
out vec4 o;
const vec3 BG=vec3(.043,.051,.063);

// 세상 방향 -> 카메라 좌표
vec3 toCam(vec3 d,vec3 r){
  float c=cos(r.x),s=sin(r.x); d=vec3(c*d.x-s*d.z,d.y,s*d.x+c*d.z);
  c=cos(r.y);s=sin(r.y);       d=vec3(d.x,c*d.y-s*d.z,s*d.y+c*d.z);
  c=cos(r.z);s=sin(r.z);       return vec3(c*d.x+s*d.y,-s*d.x+c*d.y,d.z);
}
vec4 cam(sampler2D t,vec3 d,vec3 ypr,vec3 lens,float on,vec3 g){
  vec3 c=toCam(d,ypr);
  if(on<.5||c.z<=0.)return vec4(0.);
  vec2 q=c.xy/c.z/vec2(lens.x,lens.x/lens.y);
  q*=1.+lens.z*(q.x*q.x+q.y*q.y/(lens.y*lens.y));
  float e=min(1.-abs(q.x),1.-abs(q.y));
  if(e<=0.)return vec4(0.);
  float w=smoothstep(0.,uBlend,e)+1e-4;   // 가장자리로 갈수록 가중치 감소 -> 겹침 구간을 섞음
  return vec4(texture(t,vec2(q.x*.5+.5,.5-q.y*.5)).rgb*g*w,w); // 영상은 위에서 아래로 저장돼 있어 세로를 뒤집어 읽음
}
void main(){
  vec2 uv=(gl_FragCoord.xy-uRect.xy)/uRect.zw;
  vec3 d;
  if(uMode==0){
    float yaw=uPanoC+(uv.x-.5)*uSpan, pit=(uv.y-.5)*uSpan*uRect.w/uRect.z;
    d=vec3(sin(yaw)*cos(pit),sin(pit),cos(yaw)*cos(pit));
  }else{
    vec3 v=normalize(vec3((uv.x*2.-1.)*uView.z,(uv.y*2.-1.)*uView.z/uViewAspect,1.));
    float c=cos(uView.y),s=sin(uView.y); v=vec3(v.x,c*v.y+s*v.z,-s*v.y+c*v.z);
    c=cos(uView.x);s=sin(uView.x);       d=vec3(c*v.x+s*v.z,v.y,-s*v.x+c*v.z);
  }
  vec4 a=cam(uT0,d,uYPR[0],uLens[0],uOn[0],uGain[0])+cam(uT1,d,uYPR[1],uLens[1],uOn[1],uGain[1])+cam(uT2,d,uYPR[2],uLens[2],uOn[2],uGain[2]);
  vec3 col=a.w>0.?a.rgb/a.w:BG;
  if(uMode==0){ // 현재 시야 범위 표시
    vec3 v=toCam(d,vec3(uView.xy,0.));
    float m=9.;vec2 q=vec2(0.);
    if(v.z>0.){q=v.xy/v.z/vec2(uView.z,uView.z/uViewAspect);m=max(abs(q.x),abs(q.y));}
    if(m>1.)col*=.4;else if(abs(q.x)>1.-uEdge.x||abs(q.y)>1.-uEdge.y)col=vec3(.96,.72,.24);
  }
  o=vec4(col,1.);
}"#;

struct Gl { prog: glow::Program, vao: glow::VertexArray, tex: [glow::Texture; 3] }

fn init_gl(gl: &glow::Context) -> Gl {
    unsafe {
        let ver = egui_glow::ShaderVersion::get(gl);
        assert!(ver.is_new_shader_interface(), "OpenGL 3 이상이 필요합니다");
        let prog = gl.create_program().unwrap();
        for (ty, src) in [(glow::VERTEX_SHADER, VS), (glow::FRAGMENT_SHADER, FS)] {
            let sh = gl.create_shader(ty).unwrap();
            gl.shader_source(sh, &format!("{}\n{}", ver.version_declaration(), src));
            gl.compile_shader(sh);
            assert!(gl.get_shader_compile_status(sh), "셰이더 오류: {}", gl.get_shader_info_log(sh));
            gl.attach_shader(prog, sh);
        }
        gl.link_program(prog);
        assert!(gl.get_program_link_status(prog), "{}", gl.get_program_info_log(prog));
        let tex = [0, 1, 2].map(|_| {
            let t = gl.create_texture().unwrap();
            gl.bind_texture(glow::TEXTURE_2D, Some(t));
            for (k, v) in [(glow::TEXTURE_MIN_FILTER, glow::LINEAR), (glow::TEXTURE_MAG_FILTER, glow::LINEAR),
                           (glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE), (glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE)] {
                gl.tex_parameter_i32(glow::TEXTURE_2D, k, v as i32);
            }
            t
        });
        Gl { prog, vao: gl.create_vertex_array().unwrap(), tex }
    }
}

/// 한 프레임에 셰이더로 넘기는 값
#[derive(Clone)]
struct Uni { tex: [usize; 3], ypr: [f32; 9], lens: [f32; 9], on: [f32; 3], gain: [f32; 9], span: f32, pano_c: f32, blend: f32, view: [f32; 3], view_aspect: f32, edge: [f32; 2] }

fn paint(gl: &glow::Context, g: &Gl, u: &Uni, mode: i32, vp: egui::epaint::ViewportInPixels) {
    unsafe {
        gl.use_program(Some(g.prog));
        let loc = |n: &str| gl.get_uniform_location(g.prog, n);
        for i in 0..3 {
            gl.active_texture(glow::TEXTURE0 + i as u32);
            gl.bind_texture(glow::TEXTURE_2D, Some(g.tex[u.tex[i]])); // 자리 i에 배정된 장치의 영상
            gl.uniform_1_i32(loc(&format!("uT{i}")).as_ref(), i as i32);
        }
        gl.uniform_3_f32_slice(loc("uYPR").as_ref(), &u.ypr);
        gl.uniform_3_f32_slice(loc("uLens").as_ref(), &u.lens);
        gl.uniform_1_f32_slice(loc("uOn").as_ref(), &u.on);
        gl.uniform_3_f32_slice(loc("uGain").as_ref(), &u.gain);
        gl.uniform_4_f32(loc("uRect").as_ref(), vp.left_px as f32, vp.from_bottom_px as f32, vp.width_px as f32, vp.height_px as f32);
        gl.uniform_1_i32(loc("uMode").as_ref(), mode);
        gl.uniform_1_f32(loc("uSpan").as_ref(), u.span);
        gl.uniform_1_f32(loc("uPanoC").as_ref(), u.pano_c);
        gl.uniform_1_f32(loc("uBlend").as_ref(), u.blend);
        gl.uniform_1_f32(loc("uViewAspect").as_ref(), u.view_aspect);
        gl.uniform_3_f32_slice(loc("uView").as_ref(), &u.view);
        gl.uniform_2_f32_slice(loc("uEdge").as_ref(), &u.edge);
        gl.bind_vertex_array(Some(g.vao));
        gl.draw_arrays(glow::TRIANGLES, 0, 3);
        gl.active_texture(glow::TEXTURE0);
    }
}

// ---------- 앱 ----------
enum Cal { Idle, Countdown(Instant), Running(mpsc::Receiver<calib::Result3>) }

struct App {
    cfg: Cfg,
    saved: String, // 마지막으로 파일에 쓴 내용
    save_at: Instant,
    persist: bool,
    devs: [Shared; 3], // 장치별 (자리 순서가 아님)
    aspect: [f32; 3],  // 장치별 가로/세로
    ready: [bool; 3],
    gain: [[f32; 3]; 3], // 자리별 밝기·색 배율
    last_ratio: [[f32; 3]; 2],
    tone_at: Instant,
    cal: Cal,
    cal_msg: String,
    undo: Option<([usize; 3], [Cam; 3])>,
    panel: bool,
    gl: Arc<Gl>,
    start: Instant,
    shot: Option<(String, f32)>,
    autocal: bool,
    hands_on: Arc<AtomicBool>,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, args: &[String]) -> Self {
        let has = |f: &str| args.iter().any(|a| a == f);
        let (test, autocal) = (has("--test"), has("--autocal"));
        let shot = args.iter().position(|a| a == "--shot").and_then(|i| args.get(i + 1).cloned());

        // 한글 글꼴: Windows 기본 '맑은 고딕'을 읽어서 씀
        if let Ok(bytes) = std::fs::read("C:/Windows/Fonts/malgun.ttf") {
            let mut f = egui::FontDefinitions::default();
            f.font_data.insert("kr".into(), Arc::new(egui::FontData::from_owned(bytes)));
            for fam in f.families.values_mut() { fam.push("kr".into()); }
            cc.egui_ctx.set_fonts(f);
        }
        cc.egui_ctx.set_theme(egui::Theme::Dark);

        let devs: [Shared; 3] = Default::default();
        if test {
            for i in 0..3 { *devs[i].lock().unwrap() = Slot { fresh: Some(test_frame(i)), last: Some(test_frame(i)), status: "테스트".into(), ..Default::default() }; }
            // 자체 점검용 가짜 손: 왼쪽 카메라 영상의 x 896~1024, y 216~288 화소(격자 11.2~12.8번째, 2.7~3.6번째 칸)에 박스가 그려져야 함
            devs[0].lock().unwrap().hands.push(hands::Hand { pts: std::array::from_fn(|i| [0.7 + 0.1 * (i % 2) as f32, 0.3 + 0.1 * (i / 20) as f32]), name: "손바닥" });
        } else {
            let mut found = nokhwa::query(nokhwa::utils::ApiBackend::Auto).unwrap_or_default();
            // 같은 이름의 카메라가 3대 이상 있으면 그것만 씀 (노트북 내장 웹캠이 끼어드는 것을 막음). 없으면 찾은 순서대로 3대
            let same = |n: &str| found.iter().filter(|d| d.human_name() == n).count();
            if let Some(name) = found.iter().map(|d| d.human_name()).find(|n| same(n) >= 3) { found.retain(|d| d.human_name() == name); }
            for i in 0..3 {
                match found.get(i) {
                    Some(d) => spawn_cam(d.index().clone(), devs[i].clone(), cc.egui_ctx.clone()),
                    None => devs[i].lock().unwrap().status = "없음".into(),
                }
            }
        }
        let saved = if test { String::new() } else { std::fs::read_to_string(cfg_path()).unwrap_or_default() };
        let cfg: Cfg = serde_json::from_str::<Cfg>(&saved).ok().filter(|c| { let mut o = c.order; o.sort(); o == [0, 1, 2] }).unwrap_or_default();
        // 손 인식 스레드: 카메라를 한 대씩 돌아가며 최신 프레임에서 손을 찾아 둠 (한 번에 60~100ms)
        let hands_on = Arc::new(AtomicBool::new(cfg.hands));
        if !test {
            let (devs, on) = (devs.clone(), hands_on.clone());
            std::thread::spawn(move || {
                let det = hands::Detector::new();
                loop { for d in &devs {
                    let f = d.lock().unwrap().last.clone().filter(|_| on.load(Ordering::Relaxed));
                    let Some(f) = f else { d.lock().unwrap().hands.clear(); std::thread::sleep(Duration::from_millis(50)); continue };
                    let h = det.run(&f);
                    d.lock().unwrap().hands = h;
                } }
            });
        }
        App {
            hands_on, cfg, saved, save_at: Instant::now(), persist: !test, devs, aspect: [16.0 / 9.0; 3], ready: [false; 3],
            gain: [[1.0; 3]; 3], last_ratio: [[1.0; 3]; 2], tone_at: Instant::now(),
            cal: Cal::Idle, cal_msg: String::new(), undo: None, panel: has("--panel"),
            gl: Arc::new(init_gl(cc.gl.as_ref().expect("OpenGL 사용 불가"))),
            start: Instant::now(), shot: shot.map(|p| (p, if autocal { 22.0 } else if test { 1.5 } else { 7.0 })), autocal,
        }
    }

    fn dev(&self, slot: usize) -> &Shared { &self.devs[self.cfg.order[slot]] }
    fn is_on(&self, slot: usize) -> bool { self.cfg.cams[slot].on && self.ready[self.cfg.order[slot]] }

    /// 켜진 카메라들이 덮는 좌우 범위 (°)
    fn extent(&self) -> (f32, f32) {
        let on = self.cfg.cams.iter().filter(|c| c.on);
        let lo = on.clone().map(|c| c.yaw - c.fov / 2.0).fold(f32::INFINITY, f32::min);
        let hi = on.map(|c| c.yaw + c.fov / 2.0).fold(f32::NEG_INFINITY, f32::max);
        if lo < hi { (lo, hi) } else { (-60.0, 60.0) }
    }

    /// 켜진 카메라가 모두 덮는 상하 범위 (°)
    fn cov_v(&self) -> f32 {
        let vfov = 2.0 * ((self.cfg.cams[1].fov * D / 2.0).tan() / self.aspect[self.cfg.order[1]]).atan() / D;
        let tilt = self.cfg.cams.iter().filter(|c| c.on).map(|c| c.pitch.abs()).fold(0.0, f32::max);
        (vfov - 2.0 * tilt - 1.5).max(8.0)
    }

    /// 화면 가장자리가 촬영 범위를 벗어나지 않게 제한
    fn clamp_view(&mut self, view: egui::Rect) {
        let (lo, hi) = self.extent();
        let c = &mut self.cfg;
        c.fov = c.fov.clamp(20.0, (hi - lo).floor().clamp(20.0, 120.0));
        let half = c.fov / 2.0;
        c.yaw = if half * 2.0 >= hi - lo { (lo + hi) / 2.0 } else { c.yaw.clamp(lo + half, hi - half) };
        let vh = ((half * D).tan() * view.height() / view.width().max(1.0)).atan() / D;
        let room = (self.cov_v() / 2.0 - vh).max(0.0);
        self.cfg.pitch = self.cfg.pitch.clamp(-room, room);
    }

    fn reset_view(&mut self) { (self.cfg.yaw, self.cfg.pitch, self.cfg.fov) = (0.0, 0.0, 60.0); }
    fn reset_tone(&mut self) { (self.gain, self.last_ratio) = ([[1.0; 3]; 3], [[1.0; 3]; 2]); }

    /// 밝기 맞춤: 카메라마다 자동 노출이 달라 이음새에서 밝기가 계단지는 것을 줄임.
    /// 두 카메라가 같이 찍는 구간의 평균색 비율을 재서 자리별 배율(gain)로 셰이더에서 곱함
    fn match_tone(&mut self) {
        let f: Vec<Frame> = (0..3).filter_map(|i| self.dev(i).lock().unwrap().last.clone()).collect();
        if !self.cfg.tone || f.len() < 3 { return self.reset_tone(); }
        let ((lo, hi), cams) = (self.extent(), &self.cfg.cams);
        for (k, side) in [0usize, 2].into_iter().enumerate() {
            if !(cams[side].on && cams[1].on) { continue; }
            let (mut a, mut b, mut n) = ([0f64; 3], [0f64; 3], 0);
            let mut yaw = lo;
            while yaw <= hi {
                for pk in 0..=40 {
                    let pit = -10.0 + 0.5 * pk as f32;
                    let (Some(p), Some(q)) = (pix(&cams[side], &f[side], yaw, pit), pix(&cams[1], &f[1], yaw, pit)) else { continue };
                    let (pa, pb) = (&f[side].2[p..p + 3], &f[1].2[q..q + 3]);
                    if pa.iter().chain(pb).any(|&v| v > 245) { continue; } // 하얗게 날아간 곳은 비교 불가
                    let sum = |v: &[u8]| v.iter().map(|&x| x as f64).sum::<f64>();
                    let ratio = (sum(pb) + 3.0) / (sum(pa) + 3.0);
                    if !(0.6..=1.6).contains(&ratio) { continue; } // 두 카메라가 서로 다른 것을 보는 점(가까운 물체, 가려짐)은 제외
                    for j in 0..3 { a[j] += pa[j] as f64; b[j] += pb[j] as f64; }
                    n += 1;
                }
                yaw += 0.5;
            }
            if n < 150 { continue; } // 비교할 곳이 부족하면(가려짐) 직전 값을 유지
            let lum = (b[0] + b[1] + b[2]) / (a[0] + a[1] + a[2]).max(1.0); // 색 틀어짐은 밝기 비율의 ±8%까지만 허용
            self.last_ratio[k] = std::array::from_fn(|j| (b[j] / a[j].max(1.0)).clamp(lum * 0.92, lum * 1.08) as f32);
        }
        for j in 0..3 { // 세 배율의 평균이 1이 되게 나눠서 전체 밝기는 유지
            let (rl, rr) = (self.last_ratio[0][j], self.last_ratio[1][j]);
            let gm = (1.0 / (rl * rr)).cbrt();
            for (i, t) in [gm * rl, gm, gm * rr].into_iter().enumerate() { self.gain[i][j] += (t - self.gain[i][j]) * 0.3; } // 천천히 따라가 깜빡임 방지
        }
    }

    /// 자동 보정 진행: 3초 세기 -> 사진 3장으로 계산(별도 스레드) -> 결과 적용
    fn step_cal(&mut self) {
        match &self.cal {
            Cal::Countdown(t0) if t0.elapsed() >= Duration::from_secs(3) => {
                let f: Vec<Frame> = (0..3).filter_map(|i| self.dev(i).lock().unwrap().last.clone()).collect();
                if f.len() < 3 || f.iter().any(|x| (x.0, x.1) != (f[0].0, f[0].1)) {
                    self.cal_msg = "자동 보정 실패: 카메라 3대가 같은 해상도로 켜져 있어야 합니다.".into();
                    return self.cal = Cal::Idle;
                }
                let (tx, rx) = mpsc::channel();
                let fov = self.cfg.cams[1].fov;
                std::thread::spawn(move || {
                    let imgs: [calib::Img; 3] = std::array::from_fn(|i| calib::Img { w: f[i].0 as usize, h: f[i].1 as usize, rgb: f[i].2.clone() });
                    let _ = tx.send(calib::calibrate(&imgs, fov));
                });
                self.cal = Cal::Running(rx);
            }
            Cal::Running(rx) => match rx.try_recv() {
                Ok(r) => {
                    self.undo = Some((self.cfg.order, self.cfg.cams));
                    let moved = r.order != [0, 1, 2];
                    self.cfg.order = r.order.map(|k| self.cfg.order[k]); // 사진은 자리 순서로 넘겼음
                    for (k, a) in [r.left, [0.0; 3], r.right].into_iter().enumerate() {
                        let c = &mut self.cfg.cams[k];
                        (c.yaw, c.pitch, c.roll) = (a[0], a[1], a[2]);
                    }
                    let q = r.score[0].min(r.score[1]);
                    self.cal_msg = format!("보정 완료 · 이음새 정확도 {}{}\n왼쪽 {:.2}° (일치도 {:.2})\n오른쪽 {:.2}° (일치도 {:.2})",
                        if q >= 0.8 { "좋음" } else if q >= 0.5 { "보통" } else { "낮음 (겹치는 부분이 가려졌거나 무늬가 없을 수 있음)" },
                        if moved { " · 카메라 순서를 바로잡았습니다" } else { "" }, r.left[0], r.score[0], r.right[0], r.score[1]);
                    self.reset_tone();
                    self.cal = Cal::Idle;
                }
                Err(mpsc::TryRecvError::Disconnected) => { self.cal_msg = "자동 보정 실패: 계산 중 오류가 났습니다.".into(); self.cal = Cal::Idle; }
                Err(mpsc::TryRecvError::Empty) => {}
            },
            _ => {}
        }
    }

    fn settings(&mut self, ui: &mut egui::Ui) {
        let idle = matches!(self.cal, Cal::Idle);
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.heading("설정");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| if ui.button("닫기").clicked() { self.panel = false; });
        });

        ui.add_space(10.0);
        ui.strong("카메라 배치");
        ui.label(egui::RichText::new("실제로 놓인 순서와 같아야 합니다. 자동 보정이 알아서 맞추지만 ◀ ▶ 로 직접 옮길 수도 있습니다.").color(MUTED).small());
        let mut swap = None;
        ui.add_enabled_ui(idle, |ui| ui.columns(3, |col| for i in 0..3 {
            col[i].group(|ui| {
                ui.strong(NAMES[i]);
                ui.label(egui::RichText::new(format!("장치 {}", self.cfg.order[i] + 1)).color(MUTED).small());
                ui.horizontal(|ui| {
                    if ui.add_enabled(i > 0, egui::Button::new("◀")).on_hover_text("왼쪽 자리와 맞바꾸기").clicked() { swap = Some((i, i - 1)); }
                    if ui.add_enabled(i < 2, egui::Button::new("▶")).on_hover_text("오른쪽 자리와 맞바꾸기").clicked() { swap = Some((i, i + 1)); }
                });
                ui.checkbox(&mut self.cfg.cams[i].on, "사용");
            });
        }));
        if let Some((i, j)) = swap { self.cfg.order.swap(i, j); self.undo = None; self.reset_tone(); }

        ui.add_space(14.0);
        ui.strong("자동 보정");
        ui.label(egui::RichText::new("지금 화면으로 카메라 순서와 이음새 각도를 계산합니다. 누르면 3초 뒤에 촬영하니 카메라 앞 1~2m를 비워 주세요.").color(MUTED).small());
        if ui.add_enabled(idle, egui::Button::new("자동 보정 실행")).clicked() { self.cal = Cal::Countdown(Instant::now()); self.cal_msg.clear(); }
        if !self.cal_msg.is_empty() { ui.label(egui::RichText::new(&self.cal_msg).small()); }
        if let Some((order, cams)) = self.undo.filter(|_| idle) {
            if ui.button("되돌리기").clicked() { (self.cfg.order, self.cfg.cams, self.undo) = (order, cams, None); self.cal_msg = "보정 전 상태로 되돌렸습니다.".into(); self.reset_tone(); }
        }

        ui.add_space(14.0);
        ui.strong("화면");
        ui.add(egui::Slider::new(&mut self.cfg.fov, 20.0..=120.0).fixed_decimals(0).suffix("°").text("시야 화각"));
        ui.add(egui::Slider::new(&mut self.cfg.blend, 0.01..=0.5).fixed_decimals(2).text("경계 부드럽게"));
        ui.checkbox(&mut self.cfg.hands, "손 인식").on_hover_text("손에 박스를 치고 제스처 이름을 표시합니다");
        ui.checkbox(&mut self.cfg.tone, "카메라 밝기 맞춤").on_hover_text("겹치는 구간을 비교해 카메라별 밝기·색 차이를 자동으로 줄입니다");

        ui.add_space(14.0);
        ui.collapsing("수동 미세 조정", |ui| {
            ui.label(egui::RichText::new("자동 보정으로 부족할 때만 씁니다.").color(MUTED).small());
            for i in 0..3 {
                ui.add_space(6.0);
                ui.strong(format!("{} 카메라{}", NAMES[i], if i == 1 { " (기준)" } else { "" }));
                let c = &mut self.cfg.cams[i];
                for (v, r, unit, name) in [(&mut c.fov, 20.0..=120.0, "°", "화각"), (&mut c.yaw, -90.0..=90.0, "°", "좌우"), (&mut c.pitch, -15.0..=15.0, "°", "상하"),
                                           (&mut c.roll, -15.0..=15.0, "°", "회전"), (&mut c.k1, -0.5..=0.5, "", "왜곡")] {
                    ui.add(egui::Slider::new(v, r).step_by(0.01).fixed_decimals(2).suffix(unit).text(name));
                }
            }
            ui.add_space(8.0);
            if ui.button("보정값 초기화").on_hover_text("각도와 카메라 배치를 기본값으로 되돌립니다").clicked() { self.cfg = Cfg::default(); self.undo = None; self.reset_tone(); }
        });
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        ctx.request_repaint();

        // 새 프레임을 GPU 텍스처로 올림 (텍스처는 장치별)
        if let Some(gl) = frame.gl() {
            for d in 0..3 {
                let Some(f) = self.devs[d].lock().unwrap().fresh.take() else { continue };
                unsafe {
                    gl.bind_texture(glow::TEXTURE_2D, Some(self.gl.tex[d]));
                    gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
                    gl.tex_image_2d(glow::TEXTURE_2D, 0, glow::RGB8 as i32, f.0 as i32, f.1 as i32, 0, glow::RGB, glow::UNSIGNED_BYTE,
                        glow::PixelUnpackData::Slice(Some(&f.2)));
                }
                self.aspect[d] = f.0 as f32 / f.1 as f32;
                self.ready[d] = true;
            }
        }
        if self.tone_at.elapsed() >= Duration::from_millis(1500) { self.tone_at = Instant::now(); self.match_tone(); }
        if self.autocal && self.start.elapsed().as_secs_f32() > 5.0 { self.autocal = false; self.cal = Cal::Countdown(Instant::now()); }
        self.step_cal();
        self.hands_on.store(self.cfg.hands, Ordering::Relaxed);

        // 키보드: 방향키/WASD 둘러보기, +/- 확대, Home 정면, C 설정, F 전체화면 (슬라이더 등을 조작 중일 때는 제외)
        use egui::Key;
        if ctx.memory(|m| m.focused().is_none()) {
            let (dt, kx, ky, zoom, home, c, f, full) = ctx.input(|i| {
                let k = |a, b| (i.key_down(a) || i.key_down(b)) as i32 as f32;
                (i.stable_dt.min(0.1), k(Key::ArrowRight, Key::D) - k(Key::ArrowLeft, Key::A), k(Key::ArrowUp, Key::W) - k(Key::ArrowDown, Key::S),
                 i.key_pressed(Key::Minus) as i32 as f32 - (i.key_pressed(Key::Plus) || i.key_pressed(Key::Equals)) as i32 as f32,
                 i.key_pressed(Key::Home), i.key_pressed(Key::C), i.key_pressed(Key::F), i.viewport().fullscreen.unwrap_or(false))
            });
            let sp = 60.0 * dt * self.cfg.fov / 120.0;
            self.cfg.yaw += kx * sp;
            self.cfg.pitch += ky * sp;
            self.cfg.fov += zoom * 5.0;
            if home { self.reset_view(); }
            if c { self.panel = !self.panel; }
            if f { ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(!full)); }
        }

        if self.panel {
            egui::Panel::right("settings").resizable(false).exact_size(330.0).show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.settings(ui));
            });
        }

        egui::CentralPanel::default().frame(egui::Frame::new().fill(BG)).show(ui, |ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::ZERO;

            // 상단 바: 카메라 상태, 설정 버튼
            ui.allocate_ui(egui::vec2(ui.available_width(), 36.0), |ui| {
                ui.horizontal_centered(|ui| {
                    ui.add_space(12.0);
                    ui.label(egui::RichText::new("PANORAMA").strong().color(egui::Color32::from_rgb(230, 233, 238)));
                    for i in 0..3 {
                        let st = self.dev(i).lock().unwrap().status.clone();
                        let col = if st.starts_with("오류") || st == "없음" { ERR } else if self.ready[self.cfg.order[i]] { OK } else { MUTED };
                        ui.add_space(14.0);
                        ui.label(egui::RichText::new("●").color(col).size(10.0));
                        ui.add_space(5.0);
                        ui.label(format!("{} {}", NAMES[i], st));
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add_space(10.0);
                        if ui.selectable_label(self.panel, "설정 (C)").clicked() { self.panel = !self.panel; }
                    });
                });
            });

            let avail = ui.available_size();
            let (lo, hi) = self.extent();
            let span = hi - lo;
            // 파노라마 높이: 세 카메라가 모두 덮는 상하 범위만 보이게 해서 가장자리 계단을 잘라냄. 시야 화면이 주인공
            let (info_h, pano_h) = (24.0, (avail.x * self.cov_v() / span).clamp(60.0, avail.y * 0.28).round());

            // 시야 화면: 드래그로 둘러보기, 휠로 확대/축소, 더블클릭으로 정면
            let (vrect, vresp) = ui.allocate_exact_size(egui::vec2(avail.x, avail.y - pano_h - info_h), egui::Sense::click_and_drag());
            if vresp.dragged() {
                let k = self.cfg.fov / vrect.width();
                self.cfg.yaw -= vresp.drag_delta().x * k;
                self.cfg.pitch += vresp.drag_delta().y * k;
            }
            if vresp.double_clicked() { self.reset_view(); }
            if vresp.hovered() { self.cfg.fov *= (-ctx.input(|i| i.smooth_scroll_delta.y) * 0.002).exp(); }

            let (irect, _) = ui.allocate_exact_size(egui::vec2(avail.x, info_h), egui::Sense::hover());

            // 파노라마: 클릭하거나 끌면 그 방향을 봄
            let (prect, presp) = ui.allocate_exact_size(egui::vec2(avail.x, pano_h), egui::Sense::click_and_drag());
            if let Some(p) = presp.interact_pointer_pos().filter(|_| presp.dragged() || presp.clicked()) {
                self.cfg.yaw = lo + (p.x - prect.left()) / prect.width() * span;
                self.cfg.pitch = -((p.y - prect.top()) / prect.height() - 0.5) * span * prect.height() / prect.width();
            }
            self.clamp_view(vrect);

            let (tv, va, ppp) = ((self.cfg.fov * D / 2.0).tan(), vrect.width() / vrect.height().max(1.0), ctx.pixels_per_point());
            let edge = 2.0 * span * D / prect.width().max(1.0) / tv; // 테두리 2pt
            let (c, o) = (&self.cfg.cams, self.cfg.order);
            let uni = Uni {
                tex: o,
                ypr: std::array::from_fn(|k| [c[k / 3].yaw, c[k / 3].pitch, c[k / 3].roll][k % 3] * D),
                lens: std::array::from_fn(|k| [(c[k / 3].fov * D / 2.0).tan(), self.aspect[o[k / 3]], c[k / 3].k1][k % 3]),
                on: std::array::from_fn(|i| self.is_on(i) as i32 as f32),
                gain: std::array::from_fn(|k| self.gain[k / 3][k % 3]),
                span: span * D, pano_c: (lo + hi) / 2.0 * D, blend: self.cfg.blend,
                view: [self.cfg.yaw * D, self.cfg.pitch * D, tv], view_aspect: va, edge: [edge, edge * va],
            };
            let _ = ppp;
            for (rect, mode) in [(prect, 0), (vrect, 1)] {
                let (g, u) = (self.gl.clone(), uni.clone());
                ui.painter().add(egui::PaintCallback { rect, callback: Arc::new(egui_glow::CallbackFn::new(
                    move |info, painter| paint(painter.gl(), &g, &u, mode, info.viewport_in_pixels()))) });
            }

            // 글자 표시
            let p = ui.painter();
            let font = egui::FontId::proportional(13.0);
            let pill = |pos: egui::Pos2, anchor: egui::Align2, text: String, size: f32| {
                let g = p.layout_no_wrap(text, egui::FontId::proportional(size), egui::Color32::WHITE);
                let r = anchor.anchor_size(pos, g.size());
                p.rect_filled(r.expand2(egui::vec2(10.0, 6.0)), 6.0, egui::Color32::from_rgba_unmultiplied(11, 13, 16, 235));
                p.galley(r.min, g, egui::Color32::WHITE);
            };
            // 손 박스: 관절 위치를 세상 방향으로 바꿔 파노라마와 시야 화면 양쪽에 그림
            let mut found: Vec<(usize, f32, [f32; 4], Vec<[f32; 3]>, &str)> = Vec::new(); // 자리, 카메라 중심에서 벗어난 각, [좌,우,아래,위]°, 방향들, 이름
            for i in (0..3).filter(|&i| self.is_on(i)) {
                let (tx, asp) = ((c[i].fov * D / 2.0).tan(), self.aspect[o[i]]);
                for h in &self.dev(i).lock().unwrap().hands {
                    let dirs: Vec<[f32; 3]> = h.pts.iter().map(|q| from_cam(&c[i], [(q[0] * 2.0 - 1.0) * tx, (1.0 - q[1] * 2.0) * tx / asp, 1.0])).collect();
                    let mut b = [f32::MAX, f32::MIN, f32::MAX, f32::MIN];
                    for d in &dirs {
                        let (ya, pi) = (d[0].atan2(d[2]) / D, d[1].atan2(d[0].hypot(d[2])) / D);
                        b = [b[0].min(ya), b[1].max(ya), b[2].min(pi), b[3].max(pi)];
                    }
                    found.push((i, ((b[0] + b[1]) / 2.0 - c[i].yaw).hypot((b[2] + b[3]) / 2.0 - c[i].pitch), b, dirs, h.name));
                }
            }
            let view_cam = Cam { yaw: self.cfg.yaw, pitch: self.cfg.pitch, roll: 0.0, fov: 0.0, k1: 0.0, on: true };
            for a in &found {
                // 겹치는 구간에서 두 카메라가 같은 손을 잡으면, 자기 카메라 중심에 더 가까운 쪽만 남김
                let (ay, ap) = ((a.2[0] + a.2[1]) / 2.0, (a.2[2] + a.2[3]) / 2.0);
                if found.iter().any(|b| b.0 != a.0 && b.1 < a.1 && ay > b.2[0] - 3.0 && ay < b.2[1] + 3.0 && ap > b.2[2] - 3.0 && ap < b.2[3] + 3.0) { continue; }
                let k = prect.width() / span;
                let pr = egui::Rect::from_min_max(egui::pos2(prect.left() + (a.2[0] - lo) * k, prect.center().y - a.2[3] * k),
                    egui::pos2(prect.left() + (a.2[1] - lo) * k, prect.center().y - a.2[2] * k)).expand(3.0);
                p.with_clip_rect(prect).rect_stroke(pr, 2.0, egui::Stroke::new(1.5, OK), egui::StrokeKind::Outside);
                let v: Vec<[f32; 3]> = a.3.iter().map(|d| to_cam(&view_cam, *d)).collect();
                if v.iter().any(|q| q[2] < 0.05) { continue; }
                let mut r = egui::Rect::NOTHING;
                for q in &v { r.extend_with(vrect.center() + egui::vec2(q[0], -q[1]) / q[2] / tv * vrect.width() / 2.0); }
                let (r, pv) = (r.expand(r.width() * 0.12 + 4.0), p.with_clip_rect(vrect));
                pv.rect_stroke(r, 4.0, egui::Stroke::new(2.0, OK), egui::StrokeKind::Outside);
                let g = pv.layout_no_wrap(a.4.to_string(), egui::FontId::proportional(14.0), egui::Color32::BLACK);
                let lr = egui::Rect::from_min_size(egui::pos2((r.left() - 2.0).max(vrect.left()), (r.top() - g.size().y - 8.0).max(vrect.top())), g.size() + egui::vec2(12.0, 6.0)); // 박스가 화면 밖으로 나가도 이름은 보이게
                pv.rect_filled(lr, 3.0, OK);
                pv.galley(lr.min + egui::vec2(6.0, 3.0), g, egui::Color32::BLACK);
            }
            let sgn = |v: f32| format!("{}{:.1}°", if v >= 0.0 { '+' } else { '−' }, v.abs());
            pill(vrect.left_bottom() + egui::vec2(22.0, -18.0), egui::Align2::LEFT_BOTTOM,
                format!("좌우 {}   상하 {}   화각 {:.0}°", sgn(self.cfg.yaw), sgn(self.cfg.pitch), self.cfg.fov), 13.0);
            match &self.cal {
                Cal::Countdown(t0) => pill(vrect.center(), egui::Align2::CENTER_CENTER, format!("{}초 뒤 촬영합니다. 카메라 앞을 비워 주세요.", 3 - t0.elapsed().as_secs().min(2)), 16.0),
                Cal::Running(_) => pill(vrect.center(), egui::Align2::CENTER_CENTER, "계산 중입니다. 이제 움직여도 됩니다.".into(), 16.0),
                Cal::Idle => {}
            }
            p.rect_filled(irect, 0.0, egui::Color32::from_rgb(20, 23, 28));
            p.text(irect.left_center() + egui::vec2(12.0, 0.0), egui::Align2::LEFT_CENTER,
                format!("파노라마  {span:.0}° ({lo:.0}° ~ +{hi:.0}°)   ·   노란 테두리 = 지금 보는 범위, 클릭하면 그 방향을 봅니다"), font, MUTED);
        });

        // 설정이 바뀌었으면 저장 (1초에 한 번까지, 마우스를 누르고 있는 동안은 미룸)
        if self.persist && self.save_at.elapsed() >= Duration::from_secs(1) && !ctx.input(|i| i.pointer.any_down()) {
            self.save_at = Instant::now();
            let j = serde_json::to_string_pretty(&self.cfg).unwrap_or_default();
            if j != self.saved && std::fs::write(cfg_path(), &j).is_ok() { self.saved = j; }
        }

        // --shot: 창을 PNG로 저장하고 종료
        if let Some((path, after)) = self.shot.clone() {
            if self.start.elapsed().as_secs_f32() > after {
                self.shot = None;
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::ScreenshotCallback::new(move |img| {
                    image::save_buffer(&path, img.as_raw(), img.resolution()[0] as u32, img.resolution()[1] as u32, image::ColorType::Rgba8).unwrap();
                    std::process::exit(0);
                })));
            }
        }
    }
}

/// --probe: 카메라 목록을 출력하고 한 대씩 열어 봄 (문제 진단용)
fn probe() {
    use nokhwa::utils::*;
    let devs = nokhwa::query(ApiBackend::Auto).unwrap_or_default();
    let mut open = Vec::new();
    for d in &devs {
        println!("[{}] {} | {}", d.index(), d.human_name(), d.description());
        match open_cam(d.index().clone()) {
            Err(e) => println!("  open: {e}"),
            Ok(mut c) => {
                println!("  chosen: {:?}", c.camera_format());
                match c.frame() { Ok(b) => println!("  frame ok: {} bytes {:?}", b.buffer().len(), b.source_frame_format()), Err(e) => println!("  frame: {e}") }
                open.push(c); // 열어 둔 채로 다음 카메라를 열어 동시 사용이 되는지 확인
            }
        }
    }
}

fn main() -> eframe::Result {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--probe") { probe(); return Ok(()); }
    if let Some(i) = args.iter().position(|a| a == "--hands") { hands::check(&args[i + 1..]); return Ok(()); }
    if let Some(i) = args.iter().position(|a| a == "--calib") {
        let f: [calib::Img; 3] = std::array::from_fn(|k| {
            let im = image::open(&args[i + 1 + k]).expect("사진을 열 수 없습니다").to_rgb8();
            calib::Img { w: im.width() as usize, h: im.height() as usize, rgb: im.into_raw() }
        });
        let t = Instant::now();
        let r = calib::calibrate(&f, 40.05);
        println!("order {:?}  score {:.3?}  left {:?}  right {:?}  ({:.1}s)", r.order, r.score, r.left, r.right, t.elapsed().as_secs_f32());
        return Ok(());
    }
    let opt = eframe::NativeOptions { viewport: egui::ViewportBuilder::default().with_inner_size([1280.0, 720.0]), ..Default::default() };
    eframe::run_native("3-Cam Panorama", opt, Box::new(move |cc| Ok(Box::new(App::new(cc, &args)))))
}
