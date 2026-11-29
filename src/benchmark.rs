use crate::rng::Rng;
use std::collections::HashSet;

pub const VOCAB_SIZE: usize = 128;
pub const PAD_ID: usize = 0;
pub const BOS_ID: usize = 1;
pub const EOS_ID: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkillKind {
    Arith,
    Algo,
    Lm,
    Retention,
}

#[derive(Clone, Debug)]
pub struct Example {
    pub kind: SkillKind,
    pub prompt: String,
    pub answer: String,
    pub full_text: String,
    pub tokens: Vec<usize>,
    pub prompt_len: usize,
}

pub fn encode(s: &str) -> Vec<usize> {
    let mut out = Vec::with_capacity(s.len() + 2);
    out.push(BOS_ID);
    for b in s.bytes() {
        let id = if (b as usize) < VOCAB_SIZE && (b as usize) >= 3 {
            b as usize
        } else {
            b'?' as usize
        };
        out.push(id);
    }
    out.push(EOS_ID);
    out
}

pub fn encode_prompt(s: &str) -> Vec<usize> {
    let mut out = Vec::with_capacity(s.len() + 1);
    out.push(BOS_ID);
    for b in s.bytes() {
        let id = if (b as usize) < VOCAB_SIZE && (b as usize) >= 3 {
            b as usize
        } else {
            b'?' as usize
        };
        out.push(id);
    }
    out
}

pub fn decode(tokens: &[usize]) -> String {
    let mut s = String::new();
    for &t in tokens {
        if t == BOS_ID || t == PAD_ID {
            continue;
        }
        if t == EOS_ID {
            break;
        }
        if t < 128 {
            s.push(t as u8 as char);
        }
    }
    s
}

pub fn split_checksum(examples: &[Example]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for ex in examples {
        for b in ex.full_text.bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn make_example(kind: SkillKind, prompt: String, answer: String) -> Example {
    let full_text = format!("{}{}", prompt, answer);
    let prompt_tokens = encode_prompt(&prompt);
    let tokens = encode(&full_text);
    Example {
        kind,
        prompt,
        answer,
        full_text,
        tokens,
        prompt_len: prompt_tokens.len(),
    }
}

fn gen_arith(rng: &mut Rng, difficulty: usize) -> (String, String) {
    let mode = rng.range_usize(0, 3);
    match mode {
        0 => {
            let hi = if difficulty == 0 { 15 } else if difficulty == 1 { 25 } else { 40 };
            let a = rng.range_i32(2, hi);
            let b = rng.range_i32(2, hi);
            let c = rng.range_i32(2, 6);
            let d = rng.range_i32(1, hi);
            let s1 = a + b;
            let s2 = s1 * c;
            let ans = s2 - d;
            let prompt = format!("CALC ({}+{})*{}-{} => ", a, b, c, d);
            let answer = format!("{}*{}-{}={}-{}= {};", s1, c, d, s2, d, ans);
            (prompt, answer)
        }
        1 => {
            let hi = if difficulty == 0 { 12 } else if difficulty == 1 { 20 } else { 32 };
            let x = rng.range_i32(1, hi);
            let y = rng.range_i32(1, hi);
            let k1 = rng.range_i32(2, 5);
            let k2 = rng.range_i32(2, 5);
            let c = rng.range_i32(1, 15);
            let t1 = k1 * x;
            let t2 = k2 * y;
            let ans = t1 + t2 - c;
            let prompt = format!("EVAL x={} y={} : {}*x+{}*y-{} => ", x, y, k1, k2, c);
            let answer = format!("{}+{}-{}={};", t1, t2, c, ans);
            (prompt, answer)
        }
        _ => {
            let hi = if difficulty == 0 { 15 } else if difficulty == 1 { 25 } else { 40 };
            let v0 = rng.range_i32(5, hi);
            let a = rng.range_i32(2, 15);
            let b = rng.range_i32(1, 10);
            let c = rng.range_i32(2, 5);
            let v1 = v0 + a;
            let v2 = v1 - b;
            let v3 = v2 * c;
            let prompt = format!("CHAIN {} +{} -{} *{} => ", v0, a, b, c);
            let answer = format!("{}->{}->{};", v1, v2, v3);
            (prompt, answer)
        }
    }
}

fn gen_algo(rng: &mut Rng, difficulty: usize) -> (String, String) {
    let mode = rng.range_usize(0, 3);
    match mode {
        0 => {
            let start = rng.range_i32(1, if difficulty == 0 { 15 } else { 30 });
            let step = rng.range_i32(2, if difficulty == 0 { 9 } else { 14 });
            let a0 = start;
            let a1 = start + step;
            let a2 = start + 2 * step;
            let a3 = start + 3 * step;
            let next = start + 4 * step;
            let prompt = format!("SEQ {},{},{},{} NEXT => ", a0, a1, a2, a3);
            let answer = format!("+{}= {};", step, next);
            (prompt, answer)
        }
        1 => {
            let hi = if difficulty == 0 { 10 } else if difficulty == 1 { 16 } else { 25 };
            let a = rng.range_i32(1, hi);
            let b = rng.range_i32(1, hi);
            let c = rng.range_i32(2, 6);
            let add_first = rng.range_usize(0, 2) == 0;
            if add_first {
                let s = a + b;
                let m = s * c;
                let prompt = format!("STACK P{} P{} ADD P{} MUL => ", a, b, c);
                let answer = format!("{}*{}={};", s, c, m);
                (prompt, answer)
            } else {
                let m = a * c;
                let s = m + b;
                let prompt = format!("STACK P{} P{} MUL P{} ADD => ", a, c, b);
                let answer = format!("{}+{}={};", m, b, s);
                (prompt, answer)
            }
        }
        _ => {
            let hi = if difficulty == 0 { 12 } else if difficulty == 1 { 20 } else { 30 };
            let a = rng.range_i32(1, hi);
            let b = rng.range_i32(1, hi);
            let res = if a > b { a * 2 + b } else { b * 2 + a };
            let branch = if a > b { "T" } else { "F" };
            let prompt = format!("FN a={} b={} if a>b {{2a+b}} else {{2b+a}} => ", a, b);
            let answer = format!("{}:{};", branch, res);
            (prompt, answer)
        }
    }
}

fn gen_lm(rng: &mut Rng) -> (String, String) {
    const SUBJECTS: &[&str] = &[
        "ternary net", "bitnet core", "looped block", "rust kernel", "simd engine",
        "sparse expert", "ste layer", "rmsnorm unit", "rope head", "weight editor",
        "cpu runner", "gate router", "cache line", "matrix tile", "sign lock",
    ];
    const VERBS: &[&str] = &[
        "packs", "scales", "stabilizes", "routes", "prunes",
        "verifies", "compiles", "streams", "anchors", "revives",
    ];
    const OBJECTS: &[&str] = &[
        "ternary weights", "residual norms", "latent loops", "avx2 lanes",
        "dead neurons", "gradient flow", "token caches", "sparse paths",
        "memory bandwidth", "sign matrices",
    ];
    const CLAUSES: &[&str] = &[
        "with zero float multiplies",
        "under strict cpu budgets",
        "for bounded loop energy",
        "without retention drift",
        "via absmean quantization",
        "using deterministic checks",
        "across recurrent depth steps",
        "to prevent weight collapse",
    ];
    let s = SUBJECTS[rng.range_usize(0, SUBJECTS.len())];
    let v = VERBS[rng.range_usize(0, VERBS.len())];
    let o = OBJECTS[rng.range_usize(0, OBJECTS.len())];
    let c = CLAUSES[rng.range_usize(0, CLAUSES.len())];
    let prompt = format!("LM {} {} ", s, v);
    let answer = format!("{} {}.", o, c);
    (prompt, answer)
}

fn gen_retention(rng: &mut Rng) -> (String, String) {
    let mode = rng.range_usize(0, 3);
    match mode {
        0 => {
            let a = rng.range_i32(2, 35);
            let b = rng.range_i32(2, 35);
            let prompt = format!("RET ADD {}+{} => ", a, b);
            let answer = format!("{};", a + b);
            (prompt, answer)
        }
        1 => {
            let a = rng.range_i32(2, 16);
            let b = rng.range_i32(2, 14);
            let prompt = format!("RET MUL {}*{} => ", a, b);
            let answer = format!("{};", a * b);
            (prompt, answer)
        }
        _ => {
            let start = rng.range_i32(1, 30);
            let step = rng.range_i32(1, 10);
            let prompt = format!("RET SEQ {},{},{} => ", start, start + step, start + 2 * step);
            let answer = format!("{};", start + 3 * step);
            (prompt, answer)
        }
    }
}


/// B7 Curriculum Helper: Dense 1-digit carry table (explicit units + carry bit, carry-biased).
fn gen_carry_table_1d(rng: &mut Rng) -> (String, String) {
    let a = if rng.range_usize(0, 3) == 0 { rng.range_i32(1, 10) } else { rng.range_i32(4, 10) };
    let b = if rng.range_usize(0, 3) == 0 { rng.range_i32(1, 10) } else { rng.range_i32(4, 10) };
    let s = a + b;
    let u = s % 10;
    let c = s / 10;
    let prompt = format!("CARRY {}+{} => ", a, b);
    let answer = format!("u={} c={} ={};", u, c, s);
    (prompt, answer)
}

/// B7 Curriculum Helper: Digit-aligned 2-digit addition with explicit carry bit.
fn gen_digit_add_carry(rng: &mut Rng, hi: i32) -> (String, String) {
    let a = rng.range_i32(10, hi.max(11));
    let b = rng.range_i32(2, hi.max(11));
    let a1 = a / 10;
    let a0 = a % 10;
    let b1 = b / 10;
    let b0 = b % 10;
    let u_sum = a0 + b0;
    let c = u_sum / 10;
    let u = u_sum % 10;
    let t = a1 + b1 + c;
    let ans = a + b;
    let prompt = format!("CADD {}+{} => ", a, b);
    let answer = format!("{}c{},{}={};", u, c, t, ans);
    (prompt, answer)
}

/// B7 Curriculum Helper: Reverse-digit addition scratchpad (LSD-first carry propagation).
fn gen_reverse_digit_add(rng: &mut Rng, hi: i32) -> (String, String) {
    let a = rng.range_i32(10, hi.max(11));
    let b = rng.range_i32(10, hi.max(11));
    let s = a + b;
    let rev_s: String = s.to_string().chars().rev().collect();
    let prompt = format!("RADD {}+{} => ", a, b);
    let answer = format!("rev {} ={};", rev_s, s);
    (prompt, answer)
}

/// B7 Curriculum Helper: 2-digit subtraction with explicit borrow bit.
fn gen_digit_sub_borrow(rng: &mut Rng, hi: i32) -> (String, String) {
    let a = rng.range_i32(15, hi.max(16));
    let b = rng.range_i32(2, (a - 1).max(3));
    let a1 = a / 10;
    let a0 = a % 10;
    let b1 = b / 10;
    let b0 = b % 10;
    let borrow = if a0 < b0 { 1 } else { 0 };
    let u = a0 + borrow * 10 - b0;
    let t = a1 - b1 - borrow;
    let ans = a - b;
    let prompt = format!("CSUB {}-{} => ", a, b);
    let answer = format!("{}b{},{}={};", u, borrow, t, ans);
    (prompt, answer)
}

/// B7 Curriculum Helper: Place-value 2-digit x 1-digit multiplication decomposition.
fn gen_digit_mul_decomp(rng: &mut Rng, hi_a: i32, hi_b: i32) -> (String, String) {
    let a = rng.range_i32(10, hi_a.max(11));
    let b = rng.range_i32(2, hi_b.max(3));
    let tens = (a / 10) * 10;
    let ones = a % 10;
    let p1 = tens * b;
    let p2 = ones * b;
    let ans = a * b;
    let prompt = format!("CMUL {}*{} => ", a, b);
    let answer = format!("{}+{}={};", p1, p2, ans);
    (prompt, answer)
}

/// B7 Curriculum Helper: Arith with explicit intermediate decomposition for CALC, EVAL, CHAIN.
/// Keeps prompts identical to `gen_arith` and final answer 100% compatible with `extract_final_answer`
/// within the 28-token eval decode cap.
fn gen_arith_decomposed(rng: &mut Rng, difficulty: usize) -> (String, String) {
    let mode = rng.range_usize(0, 3);
    match mode {
        0 => {
            let hi = if difficulty == 0 { 15 } else if difficulty == 1 { 25 } else { 40 };
            let a = rng.range_i32(2, hi);
            let b = rng.range_i32(2, hi);
            let c = rng.range_i32(2, 6);
            let d = rng.range_i32(1, hi);
            let s1 = a + b;
            let s2 = s1 * c;
            let ans = s2 - d;
            let prompt = format!("CALC ({}+{})*{}-{} => ", a, b, c, d);
            let answer = format!("{}*{}-{}={}-{}= {};", s1, c, d, s2, d, ans);
            (prompt, answer)
        }
        1 => {
            let hi = if difficulty == 0 { 12 } else if difficulty == 1 { 20 } else { 32 };
            let x = rng.range_i32(1, hi);
            let y = rng.range_i32(1, hi);
            let k1 = rng.range_i32(2, 5);
            let k2 = rng.range_i32(2, 5);
            let c = rng.range_i32(1, 15);
            let t1 = k1 * x;
            let t2 = k2 * y;
            let s12 = t1 + t2;
            let ans = s12 - c;
            let prompt = format!("EVAL x={} y={} : {}*x+{}*y-{} => ", x, y, k1, k2, c);
            // Explicit intermediate sum before subtraction (<=22 chars, rfind('=') -> ans)
            let answer = format!("{}+{}-{}={}-{}={};", t1, t2, c, s12, c, ans);
            (prompt, answer)
        }
        _ => {
            let hi = if difficulty == 0 { 15 } else if difficulty == 1 { 25 } else { 40 };
            let v0 = rng.range_i32(5, hi);
            let a = rng.range_i32(2, 15);
            let b = rng.range_i32(1, 10);
            let c = rng.range_i32(2, 5);
            let v1 = v0 + a;
            let v2 = v1 - b;
            let v3 = v2 * c;
            let prompt = format!("CHAIN {} +{} -{} *{} => ", v0, a, b, c);
            let answer = format!("{}->{}->{};", v1, v2, v3);
            (prompt, answer)
        }
    }
}

/// B7 Curriculum Helper: Algo with explicit intermediate decomposition for SEQ, STACK, FN.
/// Keeps prompts identical to `gen_algo` and final answer 100% compatible with `extract_final_answer`
/// within the 28-token eval decode cap.
fn gen_algo_decomposed(rng: &mut Rng, difficulty: usize) -> (String, String) {
    let mode = rng.range_usize(0, 3);
    match mode {
        0 => {
            let start = rng.range_i32(1, if difficulty == 0 { 15 } else { 30 });
            let step = rng.range_i32(2, if difficulty == 0 { 9 } else { 14 });
            let a0 = start;
            let a1 = start + step;
            let a2 = start + 2 * step;
            let a3 = start + 3 * step;
            let next = start + 4 * step;
            let prompt = format!("SEQ {},{},{},{} NEXT => ", a0, a1, a2, a3);
            // Explicit local copy of a3 + step (<=13 chars, rfind('=') -> next)
            let answer = format!("+{}:{}+{}= {};", step, a3, step, next);
            (prompt, answer)
        }
        1 => {
            let hi = if difficulty == 0 { 10 } else if difficulty == 1 { 16 } else { 25 };
            let a = rng.range_i32(1, hi);
            let b = rng.range_i32(1, hi);
            let c = rng.range_i32(2, 6);
            let add_first = rng.range_usize(0, 2) == 0;
            if add_first {
                let s = a + b;
                let m = s * c;
                let prompt = format!("STACK P{} P{} ADD P{} MUL => ", a, b, c);
                let answer = format!("{}*{}={};", s, c, m);
                (prompt, answer)
            } else {
                let m = a * c;
                let s = m + b;
                let prompt = format!("STACK P{} P{} MUL P{} ADD => ", a, c, b);
                let answer = format!("{}+{}={};", m, b, s);
                (prompt, answer)
            }
        }
        _ => {
            let hi = if difficulty == 0 { 12 } else if difficulty == 1 { 20 } else { 30 };
            let a = rng.range_i32(1, hi);
            let b = rng.range_i32(1, hi);
            let (branch, dbl, addend, res) = if a > b {
                ("T", a * 2, b, a * 2 + b)
            } else {
                ("F", b * 2, a, b * 2 + a)
            };
            let prompt = format!("FN a={} b={} if a>b {{2a+b}} else {{2b+a}} => ", a, b);
            // Explicit 2*max + min intermediate step (<=12 chars, rfind('=') -> res)
            let answer = format!("{}:{}+{}={};", branch, dbl, addend, res);
            (prompt, answer)
        }
    }
}

pub fn extract_final_answer(text: &str) -> String {
    let before_semi = text.split(';').next().unwrap_or(text).trim();
    if let Some(pos) = before_semi.rfind('=') {
        return before_semi[pos + 1..].trim().to_string();
    }
    if let Some(pos) = before_semi.rfind("->") {
        return before_semi[pos + 2..].trim().to_string();
    }
    if let Some(pos) = before_semi.rfind(':') {
        return before_semi[pos + 1..].trim().to_string();
    }
    before_semi.to_string()
}

pub fn grade_answer(kind: SkillKind, expected_answer: &str, generated_tail: &str) -> bool {
    match kind {
        SkillKind::Lm => {
            let e = expected_answer.trim();
            let g = generated_tail.trim();
            g.starts_with(e) || (e.starts_with(g) && g.len() >= e.len() / 2)
        }
        _ => {
            let exp = extract_final_answer(expected_answer);
            let got = extract_final_answer(generated_tail);
            !exp.is_empty() && exp == got
        }
    }
}

pub struct BenchmarkSuite {
    pub train: Vec<Example>,
    pub dev: Vec<Example>,
    pub heldout: Vec<Example>,
    pub retention: Vec<Example>,
    pub retention_cal: Vec<Example>,
}

impl BenchmarkSuite {
    pub fn build_locked() -> Self {
        let mut rng = Rng::from_seed(0xB17_1580_2026_1128);
        let mut seen = HashSet::<String>::new();

        let mut draw_unique = |kind: SkillKind, n: usize, diff: usize, rng: &mut Rng| -> Vec<Example> {
            let mut out = Vec::with_capacity(n);
            let mut attempts = 0;
            while out.len() < n && attempts < n * 40 {
                attempts += 1;
                let (p, a) = match kind {
                    SkillKind::Arith => gen_arith(rng, diff),
                    SkillKind::Algo => gen_algo(rng, diff),
                    SkillKind::Lm => gen_lm(rng),
                    SkillKind::Retention => gen_retention(rng),
                };
                if seen.insert(p.clone()) {
                    out.push(make_example(kind, p, a));
                }
            }
            out
        };

        let mut heldout = Vec::new();
        heldout.extend(draw_unique(SkillKind::Arith, 48, 1, &mut rng));
        heldout.extend(draw_unique(SkillKind::Algo, 48, 1, &mut rng));
        heldout.extend(draw_unique(SkillKind::Lm, 32, 0, &mut rng));

        let retention = draw_unique(SkillKind::Retention, 300, 0, &mut rng);

        let mut dev = Vec::new();
        dev.extend(draw_unique(SkillKind::Arith, 36, 1, &mut rng));
        dev.extend(draw_unique(SkillKind::Algo, 36, 1, &mut rng));
        dev.extend(draw_unique(SkillKind::Lm, 24, 0, &mut rng));

        let retention_cal = draw_unique(SkillKind::Retention, 48, 0, &mut rng);

        let mut train = Vec::new();
        train.extend(draw_unique(SkillKind::Arith, 420, 1, &mut rng));
        train.extend(draw_unique(SkillKind::Algo, 420, 1, &mut rng));
        train.extend(draw_unique(SkillKind::Lm, 240, 0, &mut rng));
        train.extend(draw_unique(SkillKind::Retention, 260, 0, &mut rng));
        rng.shuffle(&mut train);

        Self {
            train,
            dev,
            heldout,
            retention,
            retention_cal,
        }
    }

    pub fn build_teacher_curriculum(&self, extra_per_skill: usize, seed: u64) -> Vec<Example> {
        let mut forbidden = HashSet::<String>::new();
        for ex in self.heldout.iter().chain(self.retention.iter()).chain(self.dev.iter()) {
            forbidden.insert(ex.prompt.clone());
        }
        let mut rng = Rng::from_seed(seed);
        let mut out = Vec::new();

        for diff in [0usize, 1usize, 1usize, 2usize] {
            for kind in [SkillKind::Arith, SkillKind::Algo, SkillKind::Lm, SkillKind::Retention] {
                let target = if kind == SkillKind::Lm || kind == SkillKind::Retention {
                    extra_per_skill / 2
                } else {
                    extra_per_skill
                };
                let mut count = 0;
                let mut tries = 0;
                while count < target && tries < target * 30 {
                    tries += 1;
                    let (p, a) = match kind {
                        SkillKind::Arith => gen_arith(&mut rng, diff),
                        SkillKind::Algo => gen_algo(&mut rng, diff),
                        SkillKind::Lm => gen_lm(&mut rng),
                        SkillKind::Retention => gen_retention(&mut rng),
                    };
                    if !forbidden.contains(&p) {
                        out.push(make_example(kind, p, a));
                        count += 1;
                    }
                }
            }
        }
        out
    }

    /// Phase 2 (B7 Enhanced): 3-Stage Curriculum combining real public datasets
    /// (data/gsm8k_train.tsv, data/tinystories_train.txt) with dense digit-aligned & explicit
    /// carry-bit / reverse-digit tables and explicit intermediate-step decompositions for
    /// CALC, EVAL, CHAIN, SEQ, STACK, FN. Strictly verifies zero overlap with locked heldout,
    /// retention, and dev splits.
    pub fn build_three_stage_curriculum(&self, seed: u64) -> (Vec<Example>, Vec<Example>, Vec<Example>, usize, usize) {
        let mut forbidden = HashSet::<String>::new();
        for ex in self.heldout.iter().chain(self.retention.iter()).chain(self.dev.iter()) {
            forbidden.insert(ex.prompt.clone());
        }
        let mut rng = Rng::from_seed(seed);
        let mut stage1 = Vec::new();
        let mut stage2 = Vec::new();
        let mut stage3 = Vec::new();

        // Load real public TinyStories shard (data/tinystories_train.txt)
        let mut public_ts = 0usize;
        if let Ok(content) = std::fs::read_to_string("data/tinystories_train.txt") {
            for line in content.lines().take(150) {
                let clean: String = line.chars().filter(|c| c.is_ascii() && !c.is_control()).take(72).collect();
                if clean.len() >= 30 {
                    let split_at = clean.len() / 2;
                    let p = format!("TXT {}", &clean[..split_at]);
                    let a = clean[split_at..].to_string();
                    if !forbidden.contains(&p) {
                        let ex = make_example(SkillKind::Lm, p, a);
                        stage1.push(ex.clone());
                        if public_ts < 80 {
                            stage2.push(ex);
                        }
                        public_ts += 1;
                    }
                }
            }
        }

        // Load real public GSM8K shard (data/gsm8k_train.tsv)
        let mut public_gsm = 0usize;
        if let Ok(content) = std::fs::read_to_string("data/gsm8k_train.tsv") {
            for line in content.lines().take(150) {
                let mut parts = line.split('\t');
                if let (Some(q), Some(a)) = (parts.next(), parts.next()) {
                    let q_c: String = q.chars().filter(|c| c.is_ascii() && !c.is_control()).take(52).collect();
                    let a_final = a.split("####").nth(1).unwrap_or("").trim();
                    if !q_c.is_empty() && !a_final.is_empty() && a_final.len() <= 12 {
                        let p = format!("GSM {} => ", q_c);
                        let ans = format!("{};", a_final);
                        if !forbidden.contains(&p) {
                            stage2.push(make_example(SkillKind::Arith, p, ans));
                            public_gsm += 1;
                        }
                    }
                }
            }
        }

        // Stage 1: Dense 1-digit/2-digit carry tables, reverse-digit & place-value primitives,
        // foundational 1-op Retention, easy decomposed Arith/Algo, and core LM
        for _ in 0..260 {
            let (p, a) = gen_carry_table_1d(&mut rng);
            if !forbidden.contains(&p) { stage1.push(make_example(SkillKind::Arith, p, a)); }
        }
        for _ in 0..220 {
            let (p, a) = gen_digit_add_carry(&mut rng, 35);
            if !forbidden.contains(&p) { stage1.push(make_example(SkillKind::Arith, p, a)); }
        }
        for _ in 0..160 {
            let (p, a) = gen_reverse_digit_add(&mut rng, 45);
            if !forbidden.contains(&p) { stage1.push(make_example(SkillKind::Arith, p, a)); }
        }
        for _ in 0..160 {
            let (p, a) = gen_digit_sub_borrow(&mut rng, 45);
            if !forbidden.contains(&p) { stage1.push(make_example(SkillKind::Arith, p, a)); }
        }
        for _ in 0..220 {
            let (p, a) = gen_digit_mul_decomp(&mut rng, 25, 7);
            if !forbidden.contains(&p) { stage1.push(make_example(SkillKind::Arith, p, a)); }
        }
        for _ in 0..950 {
            let (p, a) = gen_retention(&mut rng);
            if !forbidden.contains(&p) { stage1.push(make_example(SkillKind::Retention, p, a)); }
        }
        for _ in 0..600 {
            let (p, a) = gen_arith_decomposed(&mut rng, 0);
            if !forbidden.contains(&p) { stage1.push(make_example(SkillKind::Arith, p, a)); }
        }
        for _ in 0..600 {
            let (p, a) = gen_algo_decomposed(&mut rng, 0);
            if !forbidden.contains(&p) { stage1.push(make_example(SkillKind::Algo, p, a)); }
        }
        for _ in 0..600 {
            let (p, a) = gen_lm(&mut rng);
            if !forbidden.contains(&p) { stage1.push(make_example(SkillKind::Lm, p, a)); }
        }

        // Stage 2: Carry/place-value bridge drills + medium (diff=1) decomposed Arith/Algo + LM + Retention
        for _ in 0..160 {
            let (p, a) = gen_digit_add_carry(&mut rng, 50);
            if !forbidden.contains(&p) { stage2.push(make_example(SkillKind::Arith, p, a)); }
        }
        for _ in 0..120 {
            let (p, a) = gen_digit_sub_borrow(&mut rng, 60);
            if !forbidden.contains(&p) { stage2.push(make_example(SkillKind::Arith, p, a)); }
        }
        for _ in 0..160 {
            let (p, a) = gen_digit_mul_decomp(&mut rng, 35, 10);
            if !forbidden.contains(&p) { stage2.push(make_example(SkillKind::Arith, p, a)); }
        }
        for _ in 0..1500 {
            let (p, a) = gen_arith_decomposed(&mut rng, 1);
            if !forbidden.contains(&p) { stage2.push(make_example(SkillKind::Arith, p, a)); }
        }
        for _ in 0..1500 {
            let (p, a) = gen_algo_decomposed(&mut rng, 1);
            if !forbidden.contains(&p) { stage2.push(make_example(SkillKind::Algo, p, a)); }
        }
        for _ in 0..950 {
            let (p, a) = gen_lm(&mut rng);
            if !forbidden.contains(&p) { stage2.push(make_example(SkillKind::Lm, p, a)); }
        }
        for _ in 0..950 {
            let (p, a) = gen_retention(&mut rng);
            if !forbidden.contains(&p) { stage2.push(make_example(SkillKind::Retention, p, a)); }
        }

        // Stage 3: High-density explicit-intermediate Arith/Algo consolidation + Retention + LM + carry anchor
        for _ in 0..100 {
            let (p, a) = gen_digit_add_carry(&mut rng, 60);
            if !forbidden.contains(&p) { stage3.push(make_example(SkillKind::Arith, p, a)); }
        }
        for _ in 0..100 {
            let (p, a) = gen_digit_mul_decomp(&mut rng, 40, 12);
            if !forbidden.contains(&p) { stage3.push(make_example(SkillKind::Arith, p, a)); }
        }
        for _ in 0..2000 {
            let d = if rng.range_usize(0, 10) == 0 { 2 } else { 1 };
            let (p, a) = gen_arith_decomposed(&mut rng, d);
            if !forbidden.contains(&p) { stage3.push(make_example(SkillKind::Arith, p, a)); }
        }
        for _ in 0..2000 {
            let d = if rng.range_usize(0, 10) == 0 { 2 } else { 1 };
            let (p, a) = gen_algo_decomposed(&mut rng, d);
            if !forbidden.contains(&p) { stage3.push(make_example(SkillKind::Algo, p, a)); }
        }
        for _ in 0..1150 {
            let (p, a) = gen_lm(&mut rng);
            if !forbidden.contains(&p) { stage3.push(make_example(SkillKind::Lm, p, a)); }
        }
        for _ in 0..1450 {
            let (p, a) = gen_retention(&mut rng);
            if !forbidden.contains(&p) { stage3.push(make_example(SkillKind::Retention, p, a)); }
        }

        rng.shuffle(&mut stage1);
        rng.shuffle(&mut stage2);
        rng.shuffle(&mut stage3);
        (stage1, stage2, stage3, public_ts, public_gsm)
    }

    pub fn build_rsi_pool(&self, generation: usize, n_tasks: usize) -> Vec<Example> {
        let mut forbidden = HashSet::<String>::new();
        for ex in self.heldout.iter().chain(self.retention.iter()).chain(self.dev.iter()) {
            forbidden.insert(ex.prompt.clone());
        }
        let mut rng = Rng::from_seed(0x5253_4900_u64.wrapping_add((generation as u64) * 9973));
        let diff = if generation <= 1 { 1 } else { 2 };
        let mut out = Vec::new();
        let mut tries = 0;
        while out.len() < n_tasks && tries < n_tasks * 30 {
            tries += 1;
            let kind = if tries % 2 == 0 { SkillKind::Arith } else { SkillKind::Algo };
            let (p, a) = match kind {
                SkillKind::Arith => gen_arith(&mut rng, diff),
                SkillKind::Algo => gen_algo(&mut rng, diff),
                _ => unreachable!(),
            };
            if !forbidden.contains(&p) {
                forbidden.insert(p.clone());
                out.push(make_example(kind, p, a));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_benchmark_splits_strictly_disjoint() {
        let suite = BenchmarkSuite::build_locked();
        let held: HashSet<&str> = suite.heldout.iter().map(|e| e.prompt.as_str()).collect();
        let ret: HashSet<&str> = suite.retention.iter().map(|e| e.prompt.as_str()).collect();
        let dev: HashSet<&str> = suite.dev.iter().map(|e| e.prompt.as_str()).collect();
        for ex in &suite.train {
            assert!(!held.contains(ex.prompt.as_str()), "train leaked into heldout");
            assert!(!ret.contains(ex.prompt.as_str()), "train leaked into retention");
            assert!(!dev.contains(ex.prompt.as_str()), "train leaked into dev");
        }
        for ex in &suite.retention_cal {
            assert!(!ret.contains(ex.prompt.as_str()), "cal leaked into locked retention");
        }
        assert_eq!(suite.heldout.len(), 128);
        assert_eq!(suite.retention.len(), 300);
    }

    #[test]
    fn test_answer_grader() {
        assert!(grade_answer(SkillKind::Arith, "41*3-19=123-19= 104;", "41*3-19=123-19= 104;"));
        assert!(!grade_answer(SkillKind::Arith, "41*3-19=123-19= 104;", "41*3-19=123-19= 105;"));
        assert!(grade_answer(SkillKind::Algo, "T:13;", "T:13; extra"));
        assert!(grade_answer(SkillKind::Retention, "42;", "42;"));
    }

    #[test]
    fn test_b7_curriculum_zero_overlap_and_locked_checksums() {
        let suite = BenchmarkSuite::build_locked();
        assert_eq!(suite.heldout.len(), 128);
        assert_eq!(suite.retention.len(), 300);
        assert_eq!(split_checksum(&suite.heldout), 0x1760f1b01332f672);
        assert_eq!(split_checksum(&suite.retention), 0x376b4bffa12852d3);

        let forbidden: HashSet<&str> = suite
            .heldout
            .iter()
            .chain(suite.retention.iter())
            .chain(suite.dev.iter())
            .map(|e| e.prompt.as_str())
            .collect();

        let (s1, s2, s3, n_ts, n_gsm) = suite.build_three_stage_curriculum(0x5CA1_E001);
        assert!(!s1.is_empty() && !s2.is_empty() && !s3.is_empty());
        assert!(n_ts > 0 && n_gsm > 0, "public TinyStories and GSM8K shards must remain mixed in");

        for ex in s1.iter().chain(s2.iter()).chain(s3.iter()) {
            assert!(
                !forbidden.contains(ex.prompt.as_str()),
                "curriculum leaked forbidden prompt: {}",
                ex.prompt
            );
        }

        // Verify decomposed EVAL, SEQ, FN answers grade identically to original extract_final_answer
        assert!(grade_answer(SkillKind::Arith, "76+72-14=134;", "76+72-14=148-14=134;"));
        assert!(grade_answer(SkillKind::Algo, "+7= 40;", "+7:33+7= 40;"));
        assert!(grade_answer(SkillKind::Algo, "T:56;", "T:38+18=56;"));
        assert!(grade_answer(SkillKind::Algo, "F:55;", "F:36+19=55;"));
    }
}
